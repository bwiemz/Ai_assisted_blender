# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Garment details built as meshes of their own: pleated skirts (``pleated_skirt``), frills along a
path (``frill``), ruffles sewn to a garment's open edge (``ruffle_on_edge``), ribbon bows
(``bow``), belts with buckles (``belt``), buttons inserted on a surface (``buttons``) and lace
trim with an alpha-cut texture (``lace``).

Each returns a mesh object in the active collection, named as Blender names new data (``Frill``,
then ``Frill.001``), with UVs in ``UVMap``. Every argument is checked before anything is built,
and a refused call leaves the file as it was.

Typical use::

    skirt = agent.garment.details.pleated_skirt(waist=0.66, hip=0.9, pleats=20, kind="BOX")
    ruffle = agent.garment.details.ruffle_on_edge(skirt, boundary="HEM", width=0.05)
    agent.garment.details.belt(body, height=1.02, buckle="ROUND")
    agent.garment.details.bow((0.0, -0.12, 1.35), width=0.1)
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix

from .._images import keep
from .._numbers import number, shown, whole
from ..checkpoint import RolledBack, transaction
from ..hardsurface import chamfer
from ..insert import MODES as INSERT_MODES
from ..insert import place
from ..parts import assign, check_name, stamp
from ..shapes import lathe
from ..shapes.core import Grid, Layout, add_grid, sweep_rows
from ..texture._png import write_png
from ..texture.mesh_maps import evaluated_mesh, world_positions

__all__ = ("BOUNDARIES", "BUCKLES", "LACE_PATTERNS", "PLEAT_KINDS", "belt", "bow", "buttons", "frill", "lace",
           "pleated_skirt", "ruffle_on_edge")

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]

#: The pleats ``pleated_skirt`` folds: a sawtooth (``KNIFE``) or a square wave (``BOX``).
PLEAT_KINDS = ("KNIFE", "BOX")
#: The open edges ``ruffle_on_edge`` sews to: the lowest loop (``HEM``) or the highest (``TOP``).
BOUNDARIES = ("HEM", "TOP")
#: The buckles ``belt`` puts on: a rectangular frame or a round (elliptical) one.
BUCKLES = ("RECT", "ROUND")
#: The lace ``lace`` draws: a net with flowers above a scalloped edge, or cotton cut with eyelets
#: (broderie anglaise).
LACE_PATTERNS = ("SCALLOP", "EYELET")

_HIP_DEPTH = 0.18  # metres from the waist down to the hip line
_KNIFE_SLOPE = 0.85  # the share of a knife pleat's width its long, sloping face takes
_SAMPLES_PER_WAVE = 8
_RUFFLE_LIFT = 0.001  # metres a ruffle sits off the garment, along its normals
_UV_MARGIN = 0.02  # the gap between a skirt's pleat strips, as a share of a strip's longer side
_MOST_PLEATS = 512
_MOST_SEGMENTS = 64
_MOST_ROWS = 1024
_MOST_WAVES = 100_000
_FRILL_ARGS = ("waves", "amplitude", "gather", "rows", "name", "part")
_SMOOTH = 30.0  # degrees: a ribbon's profile corners turn more, so they are sharp
_KNOT = 0.1  # a bow's knot half-width, as a share of its width
_MITRE_LIMIT = 2.0  # a belt's hull corner moves out at most this many times its gap
_TEARDROP = 4.0 / (3.0 * math.sqrt(3.0))  # the largest value of sin(t) sin(t / 2)
_TAIL_ANGLES = (18.0,), (10.0, 26.0)  # degrees from straight down: one tail a side, two
_BUTTON_LIFT = 0.001  # metres a button's base sits off the surface
_MOST_TAILS = 4
_MOST_HOLES = 8
_MOST_POINTS = 10_000
_MOST_VERTICES = 1_000_000  # a frill's, lace's or belt's strap: past this, a call would hang, not build


@dataclass(frozen=True)
class _Frill:
    """A frill's checked settings."""

    width: float
    waves: int | None
    amplitude: float
    gather: float
    rows: int
    name: str
    part: str | None = None


def pleated_skirt(waist: float = 0.68, hip: float = 0.92, length: float = 0.45, *, pleats: int = 16,
                  depth: float = 0.025, kind: str = "KNIFE", flare: float = 0.2, segments_per_pleat: int = 4,
                  rows: int = 12, name: str = "PleatedSkirt", part: str | None = None) -> bpy.types.Object:
    """
    A pleated skirt: a loft of zig-zag rings from the waist (z = 0) down to the hem
    (z = ``-length``), round the Z axis, its front toward -Y.

    The outer folds lie on a circle of circumference ``waist`` at the waist and ``hip`` at the
    hip line 0.18 m down, eased between, then widen evenly to ``(1 + flare) * hip`` at the hem. A
    skirt of 0.18 m or shorter ends on the eased curve, above the hip line, and does not flare.
    The inner folds lie ``depth`` inside the outer ones.

    :param waist: The waist's circumference in metres.
    :param hip: The circumference at the hip line in metres.
    :param length: From waist to hem in metres.
    :param pleats: How many pleats go round, at least 2.
    :param depth: How far each pleat folds in, in metres: under half the skirt's narrowest radius.
    :param kind: ``KNIFE``: each pleat a sawtooth, a long face sloping in by ``depth`` and a short
        one back out (2 vertices a pleat, whatever ``segments_per_pleat`` says). ``BOX``: a square
        wave of ``segments_per_pleat`` vertices a pleat, the first half (rounded up) on the outer
        circle and the rest on the inner; pleat 0's outer face is centred on the front.
    :param flare: How much wider than the hip the hem is, as a share of the hip (0 is straight).
    :param segments_per_pleat: Vertices a ``BOX`` pleat, at least 3.
    :param rows: Rings below the waist, evenly spaced (the mesh has ``rows + 1``).
    :param name: The object's and mesh's name; Blender adds ``.001`` and so on when it is taken.
    :param part: The part (``agent.parts``) its faces are in; None is ``pleats``.
    :return: A new mesh object of quads in the active collection, smooth shaded with its folds
        marked sharp, with the face int attribute ``pleat_index`` (0 to ``pleats - 1``,
        counter-clockwise from the front, seen from above), the vertex group ``waist`` (the top
        ring, weight 1) and the UV map ``UVMap``: one straight strip a pleat, true to the surface's
        area, waist up, packed in rows within the unit square.
    :raises TypeError: If an argument has the wrong type.
    :raises ValueError: If ``waist``, ``hip``, ``length`` or ``depth`` is not a finite number over 0,
        ``flare`` is under 0, ``depth`` is half the skirt's narrowest radius or more, ``pleats`` is
        under 2, ``kind`` is not in ``PLEAT_KINDS``, a ``BOX`` pleat has under 3 segments, ``rows``
        is under 1, or ``name`` is empty.
    """
    round_waist = number(waist, "waist", low=0.0, above=True)
    round_hip = number(hip, "hip", low=0.0, above=True)
    drop = number(length, "length", low=0.0, above=True)
    count = whole(pleats, "pleats", low=2, high=_MOST_PLEATS)
    fold = _choice(kind, "kind", PLEAT_KINDS)
    fold_in = number(depth, "depth", low=0.0, above=True)
    widen = number(flare, "flare", low=0.0)
    segments = whole(segments_per_pleat, "segments_per_pleat", low=3 if fold == "BOX" else 2, high=_MOST_SEGMENTS)
    rings = whole(rows, "rows", low=1, high=_MOST_ROWS)
    label = _name(name)
    own_part = _part(part, "pleats")
    down = np.linspace(0.0, drop, rings + 1)
    outer = _outer_radius(down, round_waist, round_hip, drop, widen)
    narrowest = float(outer.min())
    if fold_in >= 0.5 * narrowest:
        raise ValueError(f"depth must be under half the skirt's narrowest radius ({0.5 * narrowest:g} m), "
                         f"not {shown(depth)}")

    step = 2.0 * math.pi / count
    if fold == "KNIFE":
        segments = 2
        offsets = np.array([0.0, _KNIFE_SLOPE * step])
        inside = np.array([False, True])
    else:
        out = (segments + 1) // 2
        offsets = np.arange(segments) * step / segments
        offsets -= 0.5 * offsets[out - 1]  # pleat 0's outer face centred on the front
        inside = np.arange(segments) >= out
    columns = count * segments
    theta = -0.5 * math.pi + (np.arange(count)[:, None] * step + offsets[None, :]).ravel()
    folded_in = np.tile(inside, count)
    radius = outer[:, None] - fold_in * folded_in[None, :]
    co = np.stack([radius * np.cos(theta), radius * np.sin(theta),
                   np.broadcast_to((0.0 - down)[:, None], radius.shape)], axis=-1)

    ring, column = np.meshgrid(np.arange(rings), np.arange(columns), indexing="ij")
    following = (column + 1) % columns
    quads = np.stack([ring * columns + column, (ring + 1) * columns + column,
                      (ring + 1) * columns + following, ring * columns + following], axis=-1).reshape(-1, 4)
    uv = _pleat_uvs(co, count, segments, ring.ravel(), column.ravel())
    fold_line = (folded_in != np.roll(folded_in, 1)) | (folded_in != np.roll(folded_in, -1))

    def dress(obj: bpy.types.Object, mesh: bpy.types.Mesh) -> None:
        pleat = mesh.attributes.new("pleat_index", 'INT', 'FACE')
        assert isinstance(pleat, bpy.types.IntAttribute)
        pleat.data.foreach_set("value", (column.ravel() // segments).astype(np.int32))
        edges = np.zeros(len(mesh.edges) * 2, dtype=np.int32)
        mesh.edges.foreach_get("vertices", edges)
        ends = edges.reshape(-1, 2) % columns
        sharp = mesh.attributes.new("sharp_edge", 'BOOLEAN', 'EDGE')
        assert isinstance(sharp, bpy.types.BoolAttribute)
        sharp.data.foreach_set("value", (ends[:, 0] == ends[:, 1]) & fold_line[ends[:, 0]])
        obj.vertex_groups.new(name="waist").add(range(columns), 1.0, 'REPLACE')
        _ = stamp(obj, own_part)

    return _quads_object(label, co.reshape(-1, 3), quads, uv, dress)


def frill(path: Sequence[Sequence[float]] | bpy.types.Object, *, width: float = 0.04, waves: int | None = None,
          amplitude: float = 0.012, gather: float = 1.6, rows: int = 3, name: str = "Frill",
          part: str | None = None) -> bpy.types.Object:
    """
    A frill: a strip sewn straight along ``path`` and hanging ``width`` down from it (straight
    down, square to the path), its free edge waving ``waves`` times from side to side.

    :param path: Points in world space (closed when the last repeats the first), or a mesh or
        curve object whose edges (modifiers applied, in world space) make one chain, open or closed.
    :param width: From the sewn edge to the free edge in metres.
    :param waves: How many times the free edge waves; ``round(path length * gather / width)``
        (at least 1) when not given.
    :param amplitude: How far the free edge sways to either side in metres, growing from 0 at
        the sewn edge.
    :param gather: How much fuller than its path the frill is, at least 1; it sets the default
        ``waves``.
    :param rows: Bands of quads from the sewn edge to the free edge.
    :param name: The object's and mesh's name; Blender adds ``.001`` and so on when it is taken.
    :param part: The part (``agent.parts``) its faces are in; None is ``frill``.
    :return: A new mesh object of quads in the active collection: ``rows + 1`` lines of vertices
        from the sewn edge out, each following the path (8 vertices a wave, and one on each of the
        path's corners). Its faces face the right of the path seen from above (outward round a
        loop drawn counter-clockwise). It holds the vertex group ``sewn`` (the sewn edge, weight 1)
        and the straight UV map ``UVMap``: u along the path, true to its length, v across, the sewn
        edge at the top, scaled so the longer side spans the unit square.
    :raises TypeError: If an argument has the wrong type, or ``path`` is an object that is not a
        mesh or curve.
    :raises ValueError: If a size is not finite or out of range (``width`` over 0, ``amplitude`` at
        least 0, ``gather`` at least 1, ``waves`` and ``rows`` at least 1), ``path`` has fewer than 2
        distinct points or its object's edges do not make one chain, the frill would have over
        1,000,000 vertices (too many waves or rows for the path), or ``name`` is empty.
    """
    settings = _settings(width=width, waves=waves, amplitude=amplitude, gather=gather, rows=rows, name=name,
                         part=part)
    points, closed = _path(path)
    drop = np.broadcast_to(np.array([0.0, 0.0, -1.0]), points.shape)
    return _strip(settings, points, closed, drop, None)


def ruffle_on_edge(garment_obj: bpy.types.Object, *, boundary: str = "HEM", width: float = 0.04,
                   **frill_args: object) -> bpy.types.Object:
    """
    A ruffle sewn to one of a garment's open edge loops: a ``frill`` whose sewn edge follows the
    loop 1 mm off the garment (along its vertex normals), hanging on past the edge along the
    surface, its faces facing the way the garment's do.

    :param garment_obj: A mesh object; its evaluated mesh (modifiers applied, in world space) is
        read. The ruffle is built where the garment is now and is not parented to it.
    :param boundary: ``HEM``: the open edge loop lowest on average (a hem, a cuff); ``TOP``: the
        highest (a waist, a neckline).
    :param width: From the sewn edge to the free edge in metres.
    :param frill_args: ``waves``, ``amplitude``, ``gather``, ``rows``, ``name`` and ``part`` as
        ``frill`` takes them; ``name`` is ``"Ruffle"`` and ``part`` ``ruffle`` when not given.
    :return: The ruffle, a new mesh object as ``frill`` makes it.
    :raises TypeError: If ``garment_obj`` is not a mesh object, ``frill_args`` holds a name
        ``frill`` does not take, or an argument has the wrong type.
    :raises ValueError: If ``boundary`` is not in ``BOUNDARIES``, the garment has no open edge
        loop, or a frill argument is out of range (as ``frill`` says).
    """
    unknown = sorted(set(frill_args) - set(_FRILL_ARGS))
    if unknown:
        raise TypeError(f"ruffle_on_edge takes no argument {unknown[0]!r} (frill_args: {', '.join(_FRILL_ARGS)})")
    settings = _settings(width=width, **{"name": "Ruffle", **frill_args}, default_part="ruffle")  # pyright: ignore[reportArgumentType]
    edge = _choice(boundary, "boundary", BOUNDARIES)
    garment = _mesh_object(garment_obj, "garment_obj")
    with ExitStack() as cleanup:
        mesh, matrix = evaluated_mesh(garment, bpy.context.evaluated_depsgraph_get(), cleanup)
        loop, normal, drop = _sewn_loop(mesh, matrix, edge, garment.name)
    return _strip(settings, loop, True, drop, normal)


def _settings(*, width: float = 0.04, waves: int | None = None, amplitude: float = 0.012, gather: float = 1.6,
              rows: int = 3, name: str = "Frill", part: str | None = None, default_part: str = "frill") -> _Frill:
    """A frill's settings, checked: the keywords ``frill`` takes after its path."""
    return _Frill(width=number(width, "width", low=0.0, above=True),
                  waves=None if waves is None else whole(waves, "waves", low=1, high=_MOST_WAVES),
                  amplitude=number(amplitude, "amplitude", low=0.0), gather=number(gather, "gather", low=1.0),
                  rows=whole(rows, "rows", low=1, high=_MOST_ROWS), name=_name(name),
                  part=_part(part, default_part))


def _part(value: str | None, default: str) -> str:
    """The part (``agent.parts``) a detail's faces go in: ``value``, checked, or ``default``."""
    return default if value is None else check_name(value)


def _name(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"name must be a string, not {shown(value)}")
    if not value.strip():
        raise ValueError("name must not be empty")
    return value


def _filepath(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"filepath must be a string, not {shown(value)}")
    if not value.strip():
        raise ValueError("filepath must not be empty")
    return value


def _choice(value: object, arg: str, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{arg} must be a string, not {shown(value)}")
    if value not in choices:
        raise ValueError(f"{arg} must be one of {', '.join(map(repr, choices))}, not {value!r}")
    return value


def _mesh_object(value: object, arg: str) -> bpy.types.Object:
    if not isinstance(value, bpy.types.Object) or not isinstance(value.data, bpy.types.Mesh):
        raise TypeError(f"{arg} must be a mesh object, not {_described(value)}")
    return value


def _described(value: object) -> str:
    if isinstance(value, bpy.types.Object):
        return f"the {value.type} object {value.name!r}"
    return shown(value)


def _unit(vectors: Floats) -> Floats:
    """Each row scaled to length 1 (rows of length 0 stay 0)."""
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(vectors, length, out=np.zeros_like(vectors), where=length > 0.0)


def _outer_radius(down: Floats, waist: float, hip: float, length: float, flare: float) -> Floats:
    """The outer folds' radius ``down`` metres below the waist."""
    at_waist, at_hip = waist / (2.0 * math.pi), hip / (2.0 * math.pi)
    radius = at_waist + (at_hip - at_waist) * np.sin(0.5 * math.pi * np.minimum(down, _HIP_DEPTH) / _HIP_DEPTH)
    if length > _HIP_DEPTH:
        radius += at_hip * flare * np.clip((down - _HIP_DEPTH) / (length - _HIP_DEPTH), 0.0, 1.0)
    return radius


def _pleat_uvs(co: Floats, pleats: int, segments: int, ring: Ints, column: Ints) -> Floats:
    """
    Each face corner's UV, the faces given by their ``ring`` and ``column``: one strip a pleat,
    unrolled row by row (u the distance round the ring from the pleat's middle, v the distance
    down its column of vertices), the strips packed on shelves, scaled to fit the unit square.
    """
    columns = pleats * segments
    rows = len(co) - 1
    edge = co[:, np.arange(segments + 1) % columns]  # pleat 0's vertices; every pleat has its shape
    across = np.concatenate([np.zeros((rows + 1, 1)),
                             np.cumsum(np.linalg.norm(np.diff(edge, axis=1), axis=-1), axis=1)], axis=1)
    u = across - 0.5 * across[:, -1:]
    v = -np.concatenate([np.zeros((1, segments + 1)),
                         np.cumsum(np.linalg.norm(np.diff(edge, axis=0), axis=-1), axis=0)], axis=0)
    wide, tall = float(u.max() - u.min()), float(-v.min())
    gap = _UV_MARGIN * max(wide, tall)
    shelves = max(range(1, pleats + 1), key=lambda n: 1.0 / max(math.ceil(pleats / n) * (wide + gap), n * (tall + gap)))
    per_shelf = math.ceil(pleats / shelves)
    scale = 1.0 / max(per_shelf * (wide + gap), shelves * (tall + gap))
    pleat, local = column // segments, column % segments
    left = (pleat % per_shelf) * (wide + gap) + 0.5 * gap - float(u.min())
    bottom = (pleat // per_shelf) * (tall + gap) + 0.5 * gap + tall
    corners = [(ring, local), (ring + 1, local), (ring + 1, local + 1), (ring, local + 1)]
    uv = np.stack([np.stack([u[r, j] + left, v[r, j] + bottom], axis=-1) for r, j in corners], axis=1)
    return uv.reshape(-1, 2) * scale


def _path(path: object) -> tuple[Floats, bool]:
    """``path``'s points in order, without a repeated closing point, and whether it closes."""
    if isinstance(path, bpy.types.Object):
        if path.type not in {'MESH', 'CURVE'}:
            raise TypeError(f"path must be points or a mesh or curve object, not {_described(path)}")
        with ExitStack() as cleanup:
            mesh, matrix = evaluated_mesh(path, bpy.context.evaluated_depsgraph_get(), cleanup)
            co = world_positions(mesh, matrix)
            edges = np.zeros(len(mesh.edges) * 2, dtype=np.int64)
            mesh.edges.foreach_get("vertices", edges)
        runs, tangled = _runs(edges.reshape(-1, 2))
        if tangled or len(runs) != 1:
            raise ValueError(f"path: the edges of {path.name!r} must make one chain, open or closed, not "
                             f"{len(runs) + tangled} pieces{' (some branching)' if tangled else ''}")
        order, closed = runs[0]
        co = _distinct(co[order])
        if closed and len(co) > 1 and float(np.linalg.norm(co[-1] - co[0])) <= 1e-9:
            co = co[:-1]
    else:
        if isinstance(path, (str, bytes)) or not isinstance(path, Iterable):
            raise TypeError(f"path must be points or a mesh or curve object, not {shown(path)}")
        co = _distinct(_points(path, "path"))
        closed = len(co) > 3 and float(np.linalg.norm(co[-1] - co[0])) <= 1e-9
        if closed:
            co = co[:-1]
    if len(co) < 2:
        raise ValueError(f"path must have at least 2 distinct points, not {len(co)}")
    return co, closed


def _distinct(co: Floats) -> Floats:
    """``co`` without a point that repeats the one before it (within 1 nm)."""
    if not len(co):
        return co
    return co[np.concatenate([[True], np.linalg.norm(np.diff(co, axis=0), axis=1) > 1e-9])]


def _points(value: object, arg: str) -> Floats:
    """``value`` as rows of three finite numbers, each wrong point named as ``arg[i]``."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise TypeError(f"{arg} must be points of three numbers, not {shown(value)}")
    rows: list[list[float]] = []
    for index, point in enumerate(value):
        if index >= _MOST_POINTS:
            raise ValueError(f"{arg} must hold at most {_MOST_POINTS} points")
        if isinstance(point, (str, bytes)) or not isinstance(point, Iterable):
            raise TypeError(f"{arg}[{index}] must be three numbers, not {shown(point)}")
        values = list(point)
        if len(values) != 3:
            raise ValueError(f"{arg}[{index}] must be three numbers, not {len(values)}")
        rows.append([number(item, f"{arg}[{index}]") for item in values])
    return np.array(rows, dtype=np.float64).reshape(-1, 3)


def _vector(value: object, arg: str, *, nonzero: bool = True) -> Floats:
    """Three finite numbers (not all zero, with nonzero)."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise TypeError(f"{arg} must be three numbers, not {shown(value)}")
    values = list(value)
    if len(values) != 3:
        raise ValueError(f"{arg} must be three numbers, not {len(values)}")
    vector = np.array([number(item, arg) for item in values], dtype=np.float64)
    if nonzero and not vector.any():
        raise ValueError(f"{arg} must not be the zero vector")
    return vector


def _runs(edges: Ints) -> tuple[list[tuple[list[int], bool]], int]:
    """
    The simple runs ``edges`` make, each as its vertices in order and whether it closes, and how
    many connected pieces were left out for branching (a vertex on more than two edges).
    """
    neighbours: defaultdict[int, list[int]] = defaultdict(list)
    for a, b in edges.tolist():
        if a != b:
            neighbours[a].append(b)
            neighbours[b].append(a)
    seen: set[int] = set()
    runs: list[tuple[list[int], bool]] = []
    tangled = 0
    for start in sorted(neighbours):
        if start in seen:
            continue
        piece, stack = [start], [start]
        seen.add(start)
        while stack:
            for other in neighbours[stack.pop()]:
                if other not in seen:
                    seen.add(other)
                    piece.append(other)
                    stack.append(other)
        if any(len(neighbours[vertex]) > 2 for vertex in piece):
            tangled += 1
            continue
        ends = [vertex for vertex in piece if len(neighbours[vertex]) == 1]
        first = ends[0] if ends else min(piece)
        order, previous, current = [first], -1, first
        while True:
            ahead = [other for other in neighbours[current] if other != previous]
            if not ahead or ahead[0] == first:
                break
            previous, current = current, ahead[0]
            order.append(current)
        runs.append((order, not ends))
    return runs, tangled


def _sewn_loop(mesh: bpy.types.Mesh, matrix: Matrix, boundary: str, name: str) -> tuple[Floats, Floats, Floats]:
    """
    The open edge loop of the (evaluated) garment ``mesh`` a ruffle is sewn to, in world space and
    in order: its points, their unit normals, and the way down the surface past the edge (square to
    the loop, away from the faces), the loop turned so the frill faces the way the garment does.
    """
    co = world_positions(mesh, matrix)
    m = np.array(matrix)[:3, :3]
    edges = np.zeros(len(mesh.edges) * 2, dtype=np.int64)
    mesh.edges.foreach_get("vertices", edges)
    corner_edge = np.zeros(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("edge_index", corner_edge)
    faces_on = np.bincount(corner_edge, minlength=len(mesh.edges))
    runs, _ = _runs(edges.reshape(-1, 2)[faces_on == 1])
    loops = [order for order, closed in runs if closed]
    if not loops:
        raise ValueError(f"boundary: {name!r} has no open edge loop to sew a ruffle to")
    pick = min if boundary == "HEM" else max
    order = np.array(pick(loops, key=lambda run: float(co[run, 2].mean())))

    normals = np.zeros(len(mesh.vertices) * 3)
    mesh.vertex_normals.foreach_get("vector", normals)
    normals = _unit(normals.reshape(-1, 3) @ np.linalg.inv(m))
    corner_vertex = np.zeros(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", corner_vertex)
    sizes = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_total", sizes)
    centres = np.zeros(len(mesh.polygons) * 3)
    mesh.polygons.foreach_get("center", centres)
    centres = centres.reshape(-1, 3) @ m.T + np.array(matrix)[:3, 3]
    toward = np.zeros_like(co)
    np.add.at(toward, corner_vertex, centres[np.repeat(np.arange(len(sizes)), sizes)] - co[corner_vertex])

    points, normal, inward = co[order], normals[order], toward[order]
    tangent = _tangents(points, True)
    drop = _unit(np.cross(normal, tangent))
    drop[np.einsum("ij,ij->i", drop, inward) > 0.0] *= -1.0
    if float(np.einsum("ij,ij->i", np.cross(drop, tangent), normal).sum()) < 0.0:
        points, normal, drop = points[::-1], normal[::-1], drop[::-1]
    return points, normal, drop


def _tangents(points: Floats, closed: bool) -> Floats:
    """Each point's unit tangent: the bisector of its two edges' directions (its one, at an end)."""
    ahead = _unit(np.roll(points, -1, axis=0) - points)
    behind = np.roll(ahead, 1, axis=0)
    tangent = ahead + behind
    if not closed:
        tangent[0], tangent[-1] = ahead[0], behind[-1]
    hairpin = np.linalg.norm(tangent, axis=1) < 1e-9
    tangent[hairpin] = ahead[hairpin]
    return _unit(tangent)


def _strip(settings: _Frill, points: Floats, closed: bool, drop: Floats, lift: Floats | None, *,
           repeat: float | None = None) -> bpy.types.Object:
    """
    The frill along ``points``: sampled 8 times a wave and at every point, hanging along ``drop``
    (each point's, made square to the path), lifted 1 mm along ``lift`` (unit normals) when given.
    UVs are true to length and fit the unit square, or with ``repeat``, u counts repeats of that
    length along the path and v runs from 1 at the sewn edge to 0 at the free edge.
    """
    count = len(points)
    length = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    if not closed:
        length = length[:-1]
    at = np.concatenate([[0.0], np.cumsum(length)])
    total = float(at[-1])
    wanted = float(settings.waves) if settings.waves is not None else total * settings.gather / settings.width
    if (_SAMPLES_PER_WAVE * (max(1.0, wanted) + 1.0) + count + 1) * (settings.rows + 1) > _MOST_VERTICES:
        if repeat is not None:
            raise ValueError(f"width: lace {settings.width:g} m wide along a path {total:g} m long would have over "
                             f"{_MOST_VERTICES} vertices: give a larger width or a shorter path")
        raise ValueError(f"waves: a frill along a path {total:g} m long, with {max(1.0, wanted):.0f} waves and "
                         f"{settings.rows} rows, would have over {_MOST_VERTICES} vertices: give fewer waves or "
                         f"rows, a larger width or a shorter path")
    waves = settings.waves if settings.waves is not None else max(1, round(wanted))
    uniform = np.linspace(0.0, total, _SAMPLES_PER_WAVE * waves + (0 if closed else 1), endpoint=not closed)
    s = np.union1d(uniform, at[:-1] if closed else at)
    s = s[np.concatenate([[True], np.diff(s) > 1e-7 * total])]

    index = np.clip(np.searchsorted(at, s, side="right") - 1, 0, len(length) - 1)
    share = ((s - at[index]) / length[index])[:, None]
    after = (index + 1) % count

    def lerp(values: Floats) -> Floats:
        return values[index] * (1.0 - share) + values[after] * share

    base = lerp(points)
    tangent = _unit(lerp(_tangents(points, closed)))
    straight = _unit(points[after] - points[index])
    tangent = np.where(np.linalg.norm(tangent, axis=1, keepdims=True) > 0.0, tangent, straight)
    down = lerp(np.asarray(drop, dtype=np.float64))
    square = down - np.einsum("ij,ij->i", down, tangent)[:, None] * tangent
    # Drop along the path (to within rounding): hang toward the front instead.
    lost = np.linalg.norm(square, axis=1) <= 1e-6 * np.linalg.norm(down, axis=1)
    down = _unit(square)
    front = np.array([0.0, -1.0, 0.0])
    down[lost] = _unit(front - (tangent[lost] @ front)[:, None] * tangent[lost])
    sway = np.cross(down, tangent)
    if lift is not None:
        base = base + _RUFFLE_LIFT * _unit(lerp(lift))

    across = np.arange(settings.rows + 1) / settings.rows
    wave = np.sin(2.0 * math.pi * waves * s / total)
    co = (base[None] + (settings.width * across)[:, None, None] * down[None]
          + (settings.amplitude * across)[:, None, None] * (wave[:, None] * sway)[None])
    samples = len(s)
    start = np.arange(samples if closed else samples - 1)
    end = (start + 1) % samples
    band = np.arange(settings.rows)[:, None]
    quads = np.stack([band * samples + start, (band + 1) * samples + start,
                      (band + 1) * samples + end, band * samples + end], axis=-1).reshape(-1, 4)
    u0 = np.broadcast_to(s[start], (settings.rows, len(start)))
    u1 = np.broadcast_to(np.where(end == 0, total, s[end]), u0.shape)
    span = settings.width if repeat is None else 1.0
    v = np.broadcast_to(((1.0 - across) * span)[:, None], (settings.rows + 1, len(start)))
    uv = np.stack([np.stack([u0, v[:-1]], -1), np.stack([u0, v[1:]], -1),
                   np.stack([u1, v[1:]], -1), np.stack([u1, v[:-1]], -1)], axis=2).reshape(-1, 2)
    if repeat is None:
        uv = uv / max(total, settings.width)
    else:
        uv[:, 0] /= repeat

    def dress(obj: bpy.types.Object, _mesh: bpy.types.Mesh) -> None:
        obj.vertex_groups.new(name="sewn").add(range(samples), 1.0, 'REPLACE')
        _ = stamp(obj, settings.part or "frill")

    return _quads_object(settings.name, co.reshape(-1, 3), quads, uv, dress)


def _quads_object(name: str, co: Floats, quads: Ints, uv: Floats,
                  dress: Callable[[bpy.types.Object, bpy.types.Mesh], None]) -> bpy.types.Object:
    """
    A new smooth-shaded mesh object of ``quads`` (rows of 4 vertex indices) with the UV map
    ``UVMap`` (a UV a face corner), given the rest of its data by ``dress``, linked to the active
    collection; nothing is left behind when a step fails.
    """
    def fill(mesh: bpy.types.Mesh) -> None:
        mesh.vertices.add(len(co))
        mesh.vertices.foreach_set("co", co.astype(np.float32).ravel())
        mesh.loops.add(quads.size)
        mesh.loops.foreach_set("vertex_index", quads.astype(np.int32).ravel())
        mesh.polygons.add(len(quads))
        mesh.polygons.foreach_set("loop_start", (np.arange(len(quads)) * 4).astype(np.int32))
        mesh.update(calc_edges=True)
        mesh.polygons.foreach_set("use_smooth", np.ones(len(quads), dtype=np.bool_))
        layer = mesh.uv_layers.new(name="UVMap")
        assert layer is not None
        layer.uv.foreach_set("vector", uv.astype(np.float32).ravel())

    return _new_object(name, fill, dress)


def _new_object(name: str, fill: Callable[[bpy.types.Mesh], None],
                dress: Callable[[bpy.types.Object, bpy.types.Mesh], None] | None = None) -> bpy.types.Object:
    """
    A new mesh object ``name`` whose mesh ``fill`` builds and ``dress`` finishes, linked to the
    active collection; nothing is left behind when a step fails.
    """
    mesh = bpy.data.meshes.new(name)
    obj: bpy.types.Object | None = None
    try:
        fill(mesh)
        obj = bpy.data.objects.new(name, mesh)
        if dress is not None:
            dress(obj, mesh)
        bpy.context.collection.objects.link(obj)
    except BaseException:
        if obj is not None:
            bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)
        raise
    return obj


def _gone(obj: bpy.types.Object | None) -> None:
    """Remove ``obj`` and its mesh (unless something else uses the mesh)."""
    if obj is None:
        return
    data = obj.data
    bpy.data.objects.remove(obj)
    if isinstance(data, bpy.types.Mesh) and data.users == 0:
        bpy.data.meshes.remove(data)


def bow(location: Sequence[float], *, width: float = 0.08, loop_height: float = 0.04, tails: int = 2,
        tail_length: float = 0.06, thickness: float = 0.006, normal: Sequence[float] = (0.0, -1.0, 0.0),
        up: Sequence[float] = (0.0, 0.0, 1.0), name: str = "Bow", part: str | None = None) -> bpy.types.Object:
    """
    A ribbon bow centred on ``location``: two loops, a knot wrapped round their middle and tails
    hanging from it, mirror-symmetric across the plane of ``up`` and ``normal``.

    Each loop is a flat ribbon ``thickness`` thick swept (as ``agent.shapes.sweep`` sweeps) round
    a teardrop lying across the bow: pinched inside the knot, round at the tip, ``loop_height``
    tall there and half that at the knot. The tails are ribbons half ``loop_height`` broad.

    :param location: The knot's centre, in world space.
    :param width: From one loop's tip to the other's.
    :param loop_height: How tall the loops are at their tips.
    :param tails: 0 to 4: pairs hang to either side, and an odd one straight down the middle;
        where tails overlap, the outer ones and the middle one sit a ribbon's thickness behind.
    :param tail_length: How far the tails reach from the knot.
    :param thickness: The ribbon's thickness, under half of ``loop_height``.
    :param normal: The way the bow faces (its front).
    :param up: The bow's up, made square to ``normal``; it must not lie along it.
    :param name: The object's and mesh's name; Blender adds ``.001`` and so on when it is taken.
    :param part: The part (``agent.parts``) its faces are in; None is ``bow``.
    :return: A new mesh object in the active collection, smooth shaded with the ribbon's edges
        sharp, its UVs in ``UVMap`` as ``agent.shapes.sweep`` lays them: each ribbon a strip in
        metres, side by side.
    :raises TypeError: If an argument has the wrong type.
    :raises ValueError: If a size is not a finite number over 0, ``thickness`` is half the loop
        height or more, ``width`` is too narrow for the knot and the ribbon, ``tails`` is outside
        0 to 4, ``normal`` is zero, ``up`` lies along ``normal``, or ``name`` is empty.
    """
    at = _vector(location, "location", nonzero=False)
    span = number(width, "width", low=0.0, above=True)
    tall = number(loop_height, "loop_height", low=0.0, above=True)
    count = whole(tails, "tails", low=0, high=_MOST_TAILS)
    hang = number(tail_length, "tail_length", low=0.0, above=True)
    thick = number(thickness, "thickness", low=0.0, above=True)
    if thick >= 0.5 * tall:
        raise ValueError(f"thickness must be under half the loop_height ({0.5 * tall:g} m), not {shown(thickness)}")
    knot = _KNOT * span
    near, far = 0.5 * knot, 0.5 * (span - thick)
    if far <= 2.0 * near:
        raise ValueError(f"width must be over {thick / (1.0 - 2.0 * _KNOT):g} m for a ribbon {thick:g} m thick, "
                         f"not {shown(width)}")
    front = _vector(normal, "normal")
    front /= np.linalg.norm(front)
    given = _vector(up, "up")
    rise = given - (given @ front) * front
    if np.linalg.norm(rise) <= 1e-6 * np.linalg.norm(given):
        raise ValueError(f"up must not lie along normal ({shown(normal)}), not {shown(up)}")
    rise /= np.linalg.norm(rise)
    label = _name(name)
    own_part = _part(part, "bow")

    # Built across x (right), up y and out z (front), then turned into place.
    x_axis, y_axis, z_axis = np.eye(3)
    depth = 0.3 * tall
    turn = np.linspace(0.0, 2.0 * math.pi, 33)[:-1]
    teardrop = np.column_stack([near + (far - near) * 0.5 * (1.0 - np.cos(turn)), np.zeros_like(turn),
                                depth * np.sin(turn) * np.sin(0.5 * turn) / _TEARDROP])
    loop = sweep_rows(_rectangle(thick, tall), teardrop, True, scale=0.75 - 0.25 * np.cos(turn), up=y_axis)
    mirror = np.array([-1.0, 1.0, 1.0])
    grids = [Grid(loop, closed_profile=True, closed_path=True),
             Grid(loop * mirror, closed_profile=True, closed_path=True)]
    along = np.linspace(0.0, 1.0, 9)
    ribbon = _rectangle(0.5 * tall, thick)
    start = np.array([0.3 * knot, -0.15 * tall, -0.5 * thick])
    for k, angle in enumerate(_TAIL_ANGLES[count // 2 - 1] if count >= 2 else ()):
        slant = math.radians(angle)
        path = (start - k * thick * z_axis + hang * along[:, None] * np.array([math.sin(slant), -math.cos(slant), 0.0])
                + (0.25 * depth * np.sin(math.pi * along))[:, None] * z_axis)
        tail = sweep_rows(ribbon, path, False, scale=0.75 + 0.25 * along, up=z_axis)
        grids += [Grid(tail, closed_profile=True, closed_path=False, cap="NGON"),
                  Grid(tail * mirror, closed_profile=True, closed_path=False, cap="NGON")]
    if count % 2:  # behind the tails to either side, which it overlaps
        path = (start * np.array([0.0, 1.0, 1.0]) - (count // 2) * thick * z_axis - hang * along[:, None] * y_axis
                + (0.25 * depth * np.sin(math.pi * along))[:, None] * z_axis)
        grids.append(Grid(sweep_rows(ribbon, path, False, scale=0.75 + 0.25 * along, up=z_axis),
                          closed_profile=True, closed_path=False, cap="NGON"))
    # The knot: a band round the loops where they pinch, a rounded square (|y|^4 + |z|^4 = 1) wide
    # enough for the corners of what it holds.
    held = np.abs(loop[np.abs(loop[..., 0]) <= knot])
    wrap = np.linspace(0.0, 2.0 * math.pi, 25)[:-1]
    reach_y = 1.2 * float(held[:, 1].max()) + 0.5 * thick
    reach_z = 1.2 * float(held[:, 2].max()) + 0.5 * thick
    band = np.column_stack([np.zeros_like(wrap),
                            reach_y * np.sign(np.cos(wrap)) * np.sqrt(np.abs(np.cos(wrap))),
                            reach_z * np.sign(np.sin(wrap)) * np.sqrt(np.abs(np.sin(wrap)))])
    grids.append(Grid(sweep_rows(_rectangle(thick, 2.0 * knot), band, True, up=x_axis),
                      closed_profile=True, closed_path=True))

    right = np.cross(rise, front)
    frame = Matrix([[*right, 0.0], [*rise, 0.0], [*front, 0.0], [*at, 1.0]]).transposed()
    bm = bmesh.new()
    try:
        layout = Layout()
        for grid in grids:
            add_grid(bm, grid, layout, 1.0, _SMOOTH)
        bmesh.ops.transform(bm, matrix=frame, verts=list(bm.verts))
        def dress(obj: bpy.types.Object, _mesh: bpy.types.Mesh) -> None:
            _ = stamp(obj, own_part)

        return _new_object(label, bm.to_mesh, dress)
    finally:
        bm.free()


def belt(body_obj: bpy.types.Object, *, height: float, width: float = 0.04, thickness: float = 0.004,
         offset: float = 0.003, buckle: str | None = "RECT", forward: Sequence[float] = (0.0, -1.0, 0.0),
         name: str = "Belt", part: str | None = None) -> bpy.types.Object:
    """
    A belt round a body at world height ``height``: a strap ``width`` tall and ``thickness`` thick
    whose inside follows the body's outer outline there, ``offset`` off it, with a buckle in front.

    The outline is the convex hull of the body's cross-section at that height (modifiers applied,
    in world space), so the belt spans hollows and goes round both legs where it crosses them.

    :param body_obj: A mesh object.
    :param height: The world z of the belt's middle.
    :param width: The strap's height.
    :param thickness: The strap's thickness.
    :param offset: How far the strap's inside stands off the outline, at least 0.
    :param buckle: ``RECT`` (a rectangular frame), ``ROUND`` (an elliptical one) or None. It is
        chamfered with ``agent.hardsurface.chamfer``, the chamfer applied, and sits on the strap
        where the outline reaches furthest along ``forward``.
    :param forward: The belt's front, laid level; it must not point straight up or down.
    :param name: The object's and mesh's name; Blender adds ``.001`` and so on when it is taken.
    :param part: Put every face in this part (``agent.parts``) instead of ``belt`` (the strap)
        and ``buckle``.
    :return: A new mesh object in the active collection with the vertex groups ``strap`` and
        ``buckle`` (empty without a buckle), the strap's UVs in ``UVMap`` (metres, as
        ``agent.shapes.sweep`` lays them) and the buckle's projected from its front beside them.
    :raises TypeError: If ``body_obj`` is not a mesh object or an argument has the wrong type.
    :raises ValueError: If ``height`` is not finite or misses the body, a size is not a finite
        number over 0 (``offset`` at least 0), ``width`` is so small the strap would have over
        1,000,000 vertices, ``buckle`` is not None or in ``BUCKLES``, ``forward`` is zero or
        vertical, or ``name`` is empty.
    """
    body = _mesh_object(body_obj, "body_obj")
    level = number(height, "height")
    strap = number(width, "width", low=0.0, above=True)
    thick = number(thickness, "thickness", low=0.0, above=True)
    gap = number(offset, "offset", low=0.0)
    kind = None if buckle is None else _choice(buckle, "buckle", BUCKLES)
    given = _vector(forward, "forward")
    ahead = np.array([given[0], given[1], 0.0])
    if np.linalg.norm(ahead) <= 1e-6 * np.linalg.norm(given):
        raise ValueError(f"forward must point to the side, not straight up or down: {shown(forward)}")
    ahead /= np.linalg.norm(ahead)
    label = _name(name)
    own_part = _part(part, "belt")
    with ExitStack() as cleanup:
        mesh, matrix = evaluated_mesh(body, bpy.context.evaluated_depsgraph_get(), cleanup)
        co = world_positions(mesh, matrix)
        edges = np.zeros(len(mesh.edges) * 2, dtype=np.int64)
        mesh.edges.foreach_get("vertices", edges)
    hull = _hull(_section(co, edges.reshape(-1, 2), level))
    if len(hull) < 3:
        low, high = (float(co[:, 2].min()), float(co[:, 2].max())) if len(co) else (0.0, 0.0)
        raise ValueError(f"height: {body.name!r} has no cross-section to go round at z = {level:g} "
                         f"(it runs from z = {low:g} to {high:g})")
    grown = _grown(hull, gap)
    perimeter = float(np.linalg.norm(np.roll(grown, -1, axis=0) - grown, axis=1).sum())
    if 4.0 * (perimeter / (0.5 * strap) + len(grown)) > _MOST_VERTICES:
        raise ValueError(f"width: a strap {strap:g} m wide round an outline {perimeter:g} m long would have over "
                         f"{_MOST_VERTICES} vertices: give a larger width")
    outline = _divided(grown, 0.5 * strap)
    path = np.column_stack([outline, np.full(len(outline), level)])
    # The profile's x points into a counter-clockwise loop: the strap stands outward from the path.
    profile = np.array([[0.0, -0.5 * strap], [0.0, 0.5 * strap], [-thick, 0.5 * strap], [-thick, -0.5 * strap]])
    rows = sweep_rows(profile, path, True, up=np.array([0.0, 0.0, 1.0]))
    reach = outline @ ahead[:2]
    front = outline[reach >= reach.max() - 1e-9 * max(1.0, float(np.abs(reach).max()))].mean(axis=0)
    centre = np.array([front[0], front[1], level]) + thick * ahead

    bm = bmesh.new()
    clasp: bpy.types.Object | None = None
    try:
        add_grid(bm, Grid(rows, closed_profile=True, closed_path=True), Layout(), 1.0, _SMOOTH)
        strap_verts, strap_faces = len(bm.verts), len(bm.faces)
        if kind is not None:
            clasp = _buckle(kind, centre, ahead, strap, thick)
            baked = bpy.data.meshes.new_from_object(clasp.evaluated_get(bpy.context.evaluated_depsgraph_get()))
            try:
                bm.from_mesh(baked)
            finally:
                bpy.data.meshes.remove(baked)
            _project_uvs(bm, strap_faces, centre, np.cross([0.0, 0.0, 1.0], ahead))
        total = len(bm.verts)

        def dress(obj: bpy.types.Object, _mesh: bpy.types.Mesh) -> None:
            obj.vertex_groups.new(name="strap").add(range(strap_verts), 1.0, 'REPLACE')
            held = obj.vertex_groups.new(name="buckle")
            if total > strap_verts:
                held.add(range(strap_verts, total), 1.0, 'REPLACE')
            if part is not None:
                _ = stamp(obj, own_part)
            else:
                _ = assign(obj, ["belt"] * strap_faces + ["buckle"] * (len(obj.data.polygons) - strap_faces))  # pyright: ignore[reportOptionalMemberAccess, reportAttributeAccessIssue]

        return _new_object(label, bm.to_mesh, dress)
    finally:
        bm.free()
        _gone(clasp)


def buttons(target: bpy.types.Object, points: Sequence[Sequence[float]], *, radius: float = 0.006,
            holes: int = 4, mode: str = "JOIN", name: str = "Buttons", part: str | None = None) -> bpy.types.Object:
    """
    Buttons on ``target``: a turned (lathe) button with ``holes`` sewing holes, put with
    ``agent.insert.place`` at the surface point nearest each of ``points``, standing on the
    surface normal 1 mm off it.

    :param target: A mesh object, in object mode.
    :param points: World-space points on or near the surface, one a button (each goes to the
        surface point nearest it, so a point far off the surface drifts).
    :param radius: The button's radius; it is 0.4 times that thick.
    :param holes: 0, or 2 to 8 round a circle 0.3 times the radius out.
    :param mode: As ``agent.insert`` takes it: ``JOIN`` and ``UNION`` add the buttons to the
        target (each its own insert id in the face attribute ``agent_insert``); ``SEPARATE`` makes
        one new object of them all, named ``name`` and parented to the target.
    :param name: The ``SEPARATE`` object's name, at most 63 characters (``agent.insert.place``'s
        limit; other modes do not use it); Blender adds ``.001`` and on when an object has it
        already, and its mesh takes the name the object gets.
    :param part: The part (``agent.parts``) the buttons' faces are in, in the target or the
        ``SEPARATE`` object; None is ``button``.
    :return: The object now holding the buttons: the target, or the new ``SEPARATE`` object.
    :raises TypeError: If ``target`` is not a mesh object or an argument has the wrong type.
    :raises ValueError: If ``points`` is empty or a point is not three finite numbers,
        ``radius`` is not a finite number over 0, ``holes`` is 1 or outside 0 to 8, ``mode`` is not
        in ``agent.insert.MODES``, ``name`` is empty or over 63 characters, the target is not in
        object mode, or the insert refuses. A failure once building has begun rolls the file
        back (``agent.checkpoint.transaction``): references to its objects held from before the
        call, ``target`` too, must then be looked up again by name.
    """
    surface = _mesh_object(target, "target")
    spots = _points(points, "points")
    if not len(spots):
        raise ValueError("points must hold at least one point")
    size = number(radius, "radius", low=0.0, above=True)
    count = whole(holes, "holes", low=0, high=_MOST_HOLES)
    if count == 1:
        raise ValueError("holes must be 0 or 2 to 8, not 1: a single hole would run down the button's axis")
    how = _choice(mode, "mode", INSERT_MODES)
    label = _name(name)
    if how == "SEPARATE" and len(label) > 63:
        raise ValueError(f"name must be at most 63 characters (agent.insert.place's limit), not {len(label)}")
    own_part = _part(part, "button")
    if surface.mode != 'OBJECT':
        raise ValueError(f"target: {surface.name!r} is in {surface.mode.lower()} mode: leave it first")
    try:
        with transaction():
            button = _button(size, count)
            try:
                _ = stamp(button, own_part)  # the inserts carry it into the target
                held = [place(surface, button, point, offset=_BUTTON_LIFT, mode=how,
                                     name=label if how == "SEPARATE" else None)["object"] for point in spots.tolist()]
            finally:
                _gone(button)
            if how != "SEPARATE":
                return surface
            made = [bpy.data.objects[holder] for holder in held]
            _join(made)
            if made[0].data is not None:
                made[0].data.name = made[0].name  # not the temporary _agent_button
            return made[0]
    except RolledBack as rolled:
        raise rolled.original from None


def lace(path: Sequence[Sequence[float]] | bpy.types.Object, *, width: float = 0.03, pattern: str = "SCALLOP",
         texture_size: int = 512, filepath: str | None = None, name: str = "Lace",
         part: str | None = None) -> bpy.types.Object:
    """
    Lace trim along ``path``: a strip ``width`` broad hanging from it as ``frill`` hangs (without
    waves), cut by an alpha-clipped lace texture drawn here.

    :param path: As ``frill`` takes it: points in world space or a mesh or curve object.
    :param width: The trim's breadth; one repeat of the pattern is as long.
    :param pattern: ``SCALLOP`` (a net with flowers above a scalloped edge) or ``EYELET`` (cotton
        cut with eyelets, broderie anglaise).
    :param texture_size: The square texture's side in pixels, 16 to 4096.
    :param filepath: Also save the texture here as an 8-bit PNG (the image then loads from it);
        without one the image is packed into the blend file.
    :param name: The object's, mesh's, material's and image's name; Blender adds ``.001`` and so
        on when it is taken.
    :param part: The part (``agent.parts``) its faces are in; None is ``lace``.
    :return: A new mesh object in the active collection with the vertex group ``sewn`` and UVs in
        ``UVMap``: u counts pattern repeats along the path, v runs from 1 at the sewn edge to 0 at
        the free edge. Its material shows the texture (white thread, alpha where the lace is), cut
        where the alpha is under 0.5 (EEVEE ``DITHERED``). To toon it and keep the cut, shade it
        by its texture: ``toon.setup(obj, base_color=<the image's name>, alpha_from_base_color=True)``.
    :raises TypeError: If an argument has the wrong type, or ``path`` is an object that is not a
        mesh or curve.
    :raises ValueError: If ``width`` is not a finite number over 0, ``pattern`` is not in
        ``LACE_PATTERNS``, ``texture_size`` is outside 16 to 4096, ``filepath`` or ``name`` is
        empty, ``path`` is not a chain of at least 2 distinct points, or the lace would have over
        1,000,000 vertices (a path too long for ``width``).
    """
    across = number(width, "width", low=0.0, above=True)
    kind = _choice(pattern, "pattern", LACE_PATTERNS)
    size = whole(texture_size, "texture_size", low=16, high=4096)
    target = None if filepath is None else _filepath(filepath)
    label = _name(name)
    points, closed = _path(path)
    pixels = _lace_pixels(kind, size)
    settings = _Frill(width=across, waves=None, amplitude=0.0, gather=1.0, rows=1, name=label,
                      part=_part(part, "lace"))
    drop = np.broadcast_to(np.array([0.0, 0.0, -1.0]), points.shape)
    image: bpy.types.Image | None = None
    material: bpy.types.Material | None = None
    obj: bpy.types.Object | None = None
    try:
        image = bpy.data.images.new(label, size, size, alpha=True)
        image.pixels.foreach_set(pixels.ravel())  # pyright: ignore[reportArgumentType]
        image.update()
        material = _lace_material(label, image)
        obj = _strip(settings, points, closed, drop, None, repeat=across)
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        mesh.materials.append(material)
        if target is not None:
            saved = write_png(bpy.path.abspath(target), pixels, bit_depth=8)
            image.source = 'FILE'
            image.filepath = str(saved)  # frees the buffer: it loads from the file
        else:
            _ = keep(image)  # saved with the blend file
    except BaseException:
        _gone(obj)
        if material is not None:
            bpy.data.materials.remove(material)
        if image is not None:
            bpy.data.images.remove(image)
        raise
    return obj


def _rectangle(across: float, tall: float) -> Floats:
    """A closed profile ``across`` wide (x) and ``tall`` (y), centred on its origin."""
    return np.array([[-0.5 * across, -0.5 * tall], [0.5 * across, -0.5 * tall], [0.5 * across, 0.5 * tall],
                     [-0.5 * across, 0.5 * tall]])


def _section(co: Floats, edges: Ints, level: float) -> Floats:
    """Where the mesh's ``edges`` cross the plane z = ``level`` (and its vertices on it), as x, y."""
    below = co[edges[:, 0], 2] - level
    above = co[edges[:, 1], 2] - level
    crossing = below * above < 0.0
    start, end = co[edges[crossing, 0]], co[edges[crossing, 1]]
    share = (below[crossing] / (below[crossing] - above[crossing]))[:, None]
    points = start + share * (end - start)
    touching = co[np.abs(co[:, 2] - level) <= 1e-9]
    return np.concatenate([points[:, :2], touching[:, :2]])


def _hull(points: Floats) -> Floats:
    """The convex hull of 2D ``points``, counter-clockwise, without points along its edges."""
    unique = np.unique(np.round(points, 9), axis=0) if len(points) else points
    if len(unique) < 3:
        return unique

    def half(sequence: list[tuple[float, float]]) -> list[tuple[float, float]]:
        chain: list[tuple[float, float]] = []
        for x, y in sequence:
            while len(chain) >= 2:
                (ax, ay), (bx, by) = chain[-2:]
                if (bx - ax) * (y - ay) - (by - ay) * (x - ax) > 0.0:
                    break
                _ = chain.pop()
            chain.append((x, y))
        return chain[:-1]

    points_in_order: list[tuple[float, float]] = [(x, y) for x, y in unique.tolist()]
    return np.array(half(points_in_order) + half(points_in_order[::-1])).reshape(-1, 2)


def _grown(polygon: Floats, gap: float) -> Floats:
    """A convex counter-clockwise polygon with every edge moved ``gap`` outward; a corner sharper
    than a right angle moves at most ``_MITRE_LIMIT`` times ``gap`` along its bisector (a mitre
    limit: no spike round a sliver), still outside both its edges."""
    ahead = np.roll(polygon, -1, axis=0) - polygon
    out = np.column_stack([ahead[:, 1], -ahead[:, 0]]) / np.linalg.norm(ahead, axis=1, keepdims=True)
    before = np.roll(out, 1, axis=0)
    offset = gap * (out + before) / np.maximum(1.0 + np.einsum("ij,ij->i", out, before), 1e-12)[:, None]
    reach = np.linalg.norm(offset, axis=1)
    offset *= np.minimum(1.0, _MITRE_LIMIT * gap / np.maximum(reach, 1e-300))[:, None]
    return polygon + offset


def _divided(polygon: Floats, step: float) -> Floats:
    """A closed polygon with every edge cut into pieces no longer than ``step``."""
    ahead = np.roll(polygon, -1, axis=0)
    pieces = np.maximum(1, np.ceil(np.linalg.norm(ahead - polygon, axis=1) / step)).astype(np.int64)
    return np.concatenate([a + (b - a) * (np.arange(k) / k)[:, None]
                           for a, b, k in zip(polygon, ahead, pieces.tolist(), strict=True)])


def _buckle(kind: str, centre: Floats, facing: Floats, strap: float, thick: float) -> bpy.types.Object:
    """
    A buckle frame round a strap ``strap`` tall, standing out from ``centre`` along ``facing``
    (level), chamfered: a new object in the active collection, its Bevel modifier not applied.
    """
    bar = 0.18 * strap
    inner = np.array([0.4 * strap, 0.5 * strap + 0.1 * bar])
    outer = inner + bar
    depth = max(thick, 0.002)
    if kind == "RECT":
        shape = np.array([[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]])
    else:
        turn = np.linspace(0.0, 2.0 * math.pi, 33)[:-1]
        shape = np.column_stack([np.cos(turn), np.sin(turn)])
    along, rise = np.cross([0.0, 0.0, 1.0], facing), np.array([0.0, 0.0, 1.0])

    def fill(mesh: bpy.types.Mesh) -> None:
        bm = bmesh.new()
        try:
            rings = [[bm.verts.new(centre + x * along + y * rise + out * facing) for x, y in shape * radii]
                     for radii, out in ((outer, 0.0), (outer, depth), (inner, depth), (inner, 0.0))]
            sides = len(shape)
            for here, there in zip(rings, rings[1:] + rings[:1], strict=True):
                for k in range(sides):
                    _ = bm.faces.new((here[k], here[(k + 1) % sides], there[(k + 1) % sides], there[k]))
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
            bm.to_mesh(mesh)
        finally:
            bm.free()

    made = _new_object("_agent_buckle", fill)
    try:
        _ = chamfer(made, edges="ANGLE", angle=30.0, width=min(0.3 * bar, 0.3 * depth), segments=2)
    except BaseException:
        _gone(made)
        raise
    return made


def _project_uvs(bm: bmesh.types.BMesh, first: int, centre: Floats, along: Floats) -> None:
    """UVs for the faces from ``first`` on, projected on the plane of ``along`` and world up at
    ``centre``, placed right of the UVs before them."""
    layer = bm.loops.layers.uv.get("UVMap") or bm.loops.layers.uv.new("UVMap")
    bm.faces.ensure_lookup_table()
    faces = [bm.faces[k] for k in range(first, len(bm.faces))]
    before = [corner[layer].uv.x for k in range(first) for corner in bm.faces[k].loops]
    flat = [[(float((np.array(corner.vert.co) - centre) @ along), corner.vert.co.z - float(centre[2]))
             for corner in face.loops] for face in faces]
    if not flat:
        return
    low_u = min(u for face in flat for u, _ in face)
    low_v = min(v for face in flat for _, v in face)
    shift = (max(before, default=0.0) + 0.1 - low_u, -low_v)
    for face, uvs in zip(faces, flat, strict=True):
        for corner, (u, v) in zip(face.loops, uvs, strict=True):
            corner[layer].uv = (u + shift[0], v + shift[1])


def _button(radius: float, holes: int) -> bpy.types.Object:
    """A button part, base at z = 0 and face up +Z, with its sewing holes cut (a Boolean applied)."""
    tall = 0.4 * radius
    profile = [(0.0, 0.0), (0.9 * radius, 0.0), (radius, 0.25 * tall), (radius, 0.7 * tall), (0.88 * radius, tall),
               (0.72 * radius, 0.85 * tall), (0.0, 0.75 * tall)]
    part = lathe(profile, segments=24, cap=None, name="_agent_button")
    if holes == 0:
        return part
    cutter: bpy.types.Object | None = None
    try:
        ring = 0.3 * radius
        hole = min(0.12 * radius, 0.4 * ring * math.sin(math.pi / holes))

        def fill(mesh: bpy.types.Mesh) -> None:
            bm = bmesh.new()
            try:
                for k in range(holes):
                    angle = 2.0 * math.pi * (k + 0.5) / holes
                    _ = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=12, radius1=hole,
                                              radius2=hole, depth=3.0 * tall,
                                              matrix=Matrix.Translation((ring * math.cos(angle),
                                                                         ring * math.sin(angle), 0.5 * tall)))
                bm.to_mesh(mesh)
            finally:
                bm.free()

        cutter = _new_object("_agent_button_holes", fill)
        modifier = part.modifiers.new("Holes", 'BOOLEAN')
        assert isinstance(modifier, bpy.types.BooleanModifier)
        modifier.operation = 'DIFFERENCE'
        modifier.solver = 'EXACT'
        modifier.object = cutter
        baked = bpy.data.meshes.new_from_object(part.evaluated_get(bpy.context.evaluated_depsgraph_get()))
        plain = part.data
        part.data = baked
        part.modifiers.remove(modifier)
        if isinstance(plain, bpy.types.Mesh):
            bpy.data.meshes.remove(plain)
    except BaseException:
        _gone(part)
        raise
    finally:
        _gone(cutter)
    return part


def _join(objects: list[bpy.types.Object]) -> None:
    """Join ``objects`` into the first."""
    if len(objects) < 2:
        return
    first = objects[0]
    joined = [obj.data for obj in objects[1:]]
    with bpy.context.temp_override(active_object=first, object=first, selected_objects=objects,
                                   selected_editable_objects=objects):
        result = bpy.ops.object.join()
    if 'FINISHED' not in result:
        raise RuntimeError(f"joining the buttons into {first.name!r} failed")
    # Joining removes the objects but not their meshes.
    bpy.data.batch_remove([mesh for mesh in joined if mesh is not None and mesh.users == 0])


def _lace_material(name: str, image: bpy.types.Image) -> bpy.types.Material:
    """The texture's colour, cut where its alpha is under 0.5 (EEVEE dithered), both sides drawn."""
    material = bpy.data.materials.new(name)
    try:
        material.use_nodes = True
        tree = material.node_tree
        assert tree is not None
        nodes, links = tree.nodes, tree.links
        nodes.clear()
        picture = nodes.new("ShaderNodeTexImage")
        picture.image = image  # pyright: ignore[reportAttributeAccessIssue]
        clip = nodes.new("ShaderNodeMath")
        clip.operation = 'GREATER_THAN'  # pyright: ignore[reportAttributeAccessIssue]
        clip.inputs[1].default_value = 0.4999  # pyright: ignore[reportAttributeAccessIssue]
        shader = nodes.new("ShaderNodeBsdfPrincipled")
        output = nodes.new("ShaderNodeOutputMaterial")
        _ = links.new(picture.outputs["Color"], shader.inputs["Base Color"])
        _ = links.new(picture.outputs["Alpha"], clip.inputs[0])
        _ = links.new(clip.outputs["Value"], shader.inputs["Alpha"])
        _ = links.new(shader.outputs["BSDF"], output.inputs["Surface"])
        material.surface_render_method = 'DITHERED'
        material.use_backface_culling = False
    except BaseException:
        bpy.data.materials.remove(material)
        raise
    return material


def _lace_pixels(pattern: str, size: int) -> npt.NDArray[np.float32]:
    """
    One tile of lace, RGBA, bottom row first: white thread, alpha 0 in the holes (edges softened
    over a pixel). The free edge is at the bottom, the sewn edge at the top; it repeats left to right.
    """
    centres = (np.arange(size) + 0.5) / size
    x, y = np.meshgrid(centres, centres)
    thread = _scallop_lace(x, y) if pattern == "SCALLOP" else _eyelet_lace(x, y)
    pixels = np.ones((size, size, 4), dtype=np.float32)
    pixels[..., 3] = np.clip(0.5 + thread * size, 0.0, 1.0)
    return pixels


def _disc(x: Floats, y: Floats, cx: float, cy: float, radius: float) -> Floats:
    """How far inside a circle each point is (negative outside), the tile repeating along x."""
    return radius - np.hypot((x - cx + 0.5) % 1.0 - 0.5, y - cy)


def _oval(x: Floats, y: Floats, cx: float, cy: float, rx: float, ry: float) -> Floats:
    """About how far inside an ellipse each point is (negative outside), repeating along x."""
    return (1.0 - np.hypot(((x - cx + 0.5) % 1.0 - 0.5) / rx, (y - cy) / ry)) * min(rx, ry)


def _scallop_lace(x: Floats, y: Floats) -> Floats:
    """How far into the thread each point is (tile widths, negative in holes): a diamond net with
    two six-petalled rosettes, a solid band along the top, and two scallops along the bottom edged
    with a solid border."""
    edge = np.maximum.reduce([y - 0.3, _disc(x, y, 0.25, 0.3, 0.25), _disc(x, y, 0.75, 0.3, 0.25)])
    cells = 8.0 * math.sqrt(2.0)

    def lines(t: Floats) -> Floats:
        part = t % 1.0
        return np.minimum(part, 1.0 - part) / cells

    net = 0.012 - np.minimum(lines(8.0 * (x + y)), lines(8.0 * (x - y)))
    border = [np.minimum(np.minimum(_disc(x, y, cx, 0.3, 0.25), -_disc(x, y, cx, 0.3, 0.2)), 0.3 - y)
              for cx in (0.25, 0.75)]
    rosettes: list[Floats] = []
    for cx in (0.0, 0.5):
        petals = [_disc(x, y, cx + 0.055 * math.cos(k * math.pi / 3.0), 0.6 + 0.055 * math.sin(k * math.pi / 3.0),
                        0.017) for k in range(6)]
        rosettes.append(np.minimum(_disc(x, y, cx, 0.6, 0.09), -np.maximum.reduce([_disc(x, y, cx, 0.6, 0.025), *petals])))
    return np.minimum(np.maximum.reduce([net, y - 0.84, 0.018 - np.abs(y - 0.3), *border, *rosettes]), edge)


def _eyelet_lace(x: Floats, y: Floats) -> Floats:
    """How far into the cotton each point is (tile widths, negative in holes): big oval eyelets,
    small round ones and a row of pinholes, above four small scallops."""
    edge = np.maximum.reduce([y - 0.25, *(_disc(x, y, (k + 0.5) / 4.0, 0.25, 0.125) for k in range(4))])
    holes = [_oval(x, y, cx, 0.55, 0.13, 0.19) for cx in (0.25, 0.75)]
    holes += [_disc(x, y, cx, cy, 0.045) for cx in (0.0, 0.5) for cy in (0.4, 0.7)]
    holes += [_disc(x, y, cx, 0.55, 0.06) for cx in (0.0, 0.5)]
    holes += [_disc(x, y, (k + 0.5) / 8.0, 0.86, 0.018) for k in range(8)]
    holes += [_disc(x, y, (k + 0.5) / 4.0, 0.25, 0.04) for k in range(4)]
    return np.minimum(edge, -np.maximum.reduce(holes))
