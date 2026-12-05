# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Garment details built as meshes of their own: pleated skirts (``pleated_skirt``), frills along a
path (``frill``) and ruffles sewn to a garment's open edge (``ruffle_on_edge``).

Each returns a new mesh object of quads in the active collection, named as Blender names new data
(``Frill``, then ``Frill.001``), with straight UV strips in ``UVMap``. Every argument is checked
before anything is built, so a refused call leaves the file as it was.

Typical use::

    skirt = agent.garment.details.pleated_skirt(waist=0.66, hip=0.9, pleats=20, kind="BOX")
    ruffle = agent.garment.details.ruffle_on_edge(skirt, boundary="HEM", width=0.05)
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix

from .._numbers import number, shown, whole
from ..texture.mesh_maps import evaluated_mesh, world_positions

__all__ = ("BOUNDARIES", "PLEAT_KINDS", "frill", "pleated_skirt", "ruffle_on_edge")

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]

#: The pleats ``pleated_skirt`` folds: a sawtooth (``KNIFE``) or a square wave (``BOX``).
PLEAT_KINDS = ("KNIFE", "BOX")
#: The open edges ``ruffle_on_edge`` sews to: the lowest loop (``HEM``) or the highest (``TOP``).
BOUNDARIES = ("HEM", "TOP")

_HIP_DEPTH = 0.18  # metres from the waist down to the hip line
_KNIFE_SLOPE = 0.85  # the share of a knife pleat's width its long, sloping face takes
_SAMPLES_PER_WAVE = 8
_RUFFLE_LIFT = 0.001  # metres a ruffle sits off the garment, along its normals
_UV_MARGIN = 0.02  # the gap between a skirt's pleat strips, as a share of a strip's longer side
_MOST_PLEATS = 512
_MOST_SEGMENTS = 64
_MOST_ROWS = 1024
_MOST_WAVES = 100_000
_FRILL_ARGS = ("waves", "amplitude", "gather", "rows", "name")


@dataclass(frozen=True)
class _Frill:
    """A frill's checked settings."""

    width: float
    waves: int | None
    amplitude: float
    gather: float
    rows: int
    name: str


def pleated_skirt(waist: float = 0.68, hip: float = 0.92, length: float = 0.45, *, pleats: int = 16,
                  depth: float = 0.025, kind: str = "KNIFE", flare: float = 0.2, segments_per_pleat: int = 4,
                  rows: int = 12, name: str = "PleatedSkirt") -> bpy.types.Object:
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

    return _quads_object(label, co.reshape(-1, 3), quads, uv, dress)


def frill(path: Sequence[Sequence[float]] | bpy.types.Object, *, width: float = 0.04, waves: int | None = None,
          amplitude: float = 0.012, gather: float = 1.6, rows: int = 3, name: str = "Frill") -> bpy.types.Object:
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
        distinct points or its object's edges do not make one chain, or ``name`` is empty.
    """
    settings = _settings(width=width, waves=waves, amplitude=amplitude, gather=gather, rows=rows, name=name)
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
    :param frill_args: ``waves``, ``amplitude``, ``gather``, ``rows`` and ``name`` as ``frill``
        takes them; ``name`` is ``"Ruffle"`` when not given.
    :return: The ruffle, a new mesh object as ``frill`` makes it.
    :raises TypeError: If ``garment_obj`` is not a mesh object, ``frill_args`` holds a name
        ``frill`` does not take, or an argument has the wrong type.
    :raises ValueError: If ``boundary`` is not in ``BOUNDARIES``, the garment has no open edge
        loop, or a frill argument is out of range (as ``frill`` says).
    """
    unknown = sorted(set(frill_args) - set(_FRILL_ARGS))
    if unknown:
        raise TypeError(f"ruffle_on_edge takes no argument {unknown[0]!r} (frill_args: {', '.join(_FRILL_ARGS)})")
    settings = _settings(width=width, **{"name": "Ruffle", **frill_args})  # pyright: ignore[reportArgumentType]
    edge = _choice(boundary, "boundary", BOUNDARIES)
    garment = _mesh_object(garment_obj, "garment_obj")
    with ExitStack() as cleanup:
        mesh, matrix = evaluated_mesh(garment, bpy.context.evaluated_depsgraph_get(), cleanup)
        loop, normal, drop = _sewn_loop(mesh, matrix, edge, garment.name)
    return _strip(settings, loop, True, drop, normal)


def _settings(*, width: float = 0.04, waves: int | None = None, amplitude: float = 0.012, gather: float = 1.6,
              rows: int = 3, name: str = "Frill") -> _Frill:
    """A frill's settings, checked: the keywords ``frill`` takes after its path."""
    return _Frill(width=number(width, "width", low=0.0, above=True),
                  waves=None if waves is None else whole(waves, "waves", low=1, high=_MOST_WAVES),
                  amplitude=number(amplitude, "amplitude", low=0.0), gather=number(gather, "gather", low=1.0),
                  rows=whole(rows, "rows", low=1, high=_MOST_ROWS), name=_name(name))


def _name(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"name must be a string, not {shown(value)}")
    if not value.strip():
        raise ValueError("name must not be empty")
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
        return co[order], closed
    if isinstance(path, (str, bytes)) or not isinstance(path, Iterable):
        raise TypeError(f"path must be points or a mesh or curve object, not {shown(path)}")
    points: list[list[float]] = []
    for index, point in enumerate(path):
        if isinstance(point, (str, bytes)) or not isinstance(point, Iterable):
            raise TypeError(f"path[{index}] must be three numbers, not {shown(point)}")
        values = list(point)
        if len(values) != 3:
            raise ValueError(f"path[{index}] must be three numbers, not {len(values)}")
        points.append([number(value, f"path[{index}]") for value in values])
    co = np.array(points, dtype=np.float64).reshape(-1, 3)
    if len(co):
        co = co[np.concatenate([[True], np.linalg.norm(np.diff(co, axis=0), axis=1) > 1e-9])]
    closed = len(co) > 3 and float(np.linalg.norm(co[-1] - co[0])) <= 1e-9
    if closed:
        co = co[:-1]
    if len(co) < 2:
        raise ValueError(f"path must have at least 2 distinct points, not {len(co)}")
    return co, closed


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


def _strip(settings: _Frill, points: Floats, closed: bool, drop: Floats, lift: Floats | None) -> bpy.types.Object:
    """
    The frill along ``points``: sampled 8 times a wave and at every point, hanging along ``drop``
    (each point's, made square to the path), lifted 1 mm along ``lift`` (unit normals) when given.
    """
    count = len(points)
    length = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    if not closed:
        length = length[:-1]
    at = np.concatenate([[0.0], np.cumsum(length)])
    total = float(at[-1])
    waves = settings.waves if settings.waves is not None else max(1, round(total * settings.gather / settings.width))
    if waves > _MOST_WAVES:
        raise ValueError(f"waves: a path {total:g} m long would wave {waves} times at width {settings.width:g} "
                         f"(at most {_MOST_WAVES}): give waves, or a larger width")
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
    down = _unit(down - np.einsum("ij,ij->i", down, tangent)[:, None] * tangent)
    front = np.array([0.0, -1.0, 0.0])
    lost = np.linalg.norm(down, axis=1) == 0.0  # drop along the path: hang toward the front instead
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
    v = np.broadcast_to(((1.0 - across) * settings.width)[:, None], (settings.rows + 1, len(start)))
    uv = np.stack([np.stack([u0, v[:-1]], -1), np.stack([u0, v[1:]], -1),
                   np.stack([u1, v[1:]], -1), np.stack([u1, v[:-1]], -1)], axis=2)
    uv = uv.reshape(-1, 2) / max(total, settings.width)

    def dress(obj: bpy.types.Object, _mesh: bpy.types.Mesh) -> None:
        obj.vertex_groups.new(name="sewn").add(range(samples), 1.0, 'REPLACE')

    return _quads_object(settings.name, co.reshape(-1, 3), quads, uv, dress)


def _quads_object(name: str, co: Floats, quads: Ints, uv: Floats,
                  dress: Callable[[bpy.types.Object, bpy.types.Mesh], None]) -> bpy.types.Object:
    """
    A new smooth-shaded mesh object of ``quads`` (rows of 4 vertex indices) with the UV map
    ``UVMap`` (a UV a face corner), given the rest of its data by ``dress``, linked to the active
    collection; nothing is left behind when a step fails.
    """
    mesh = bpy.data.meshes.new(name)
    obj: bpy.types.Object | None = None
    try:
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
        obj = bpy.data.objects.new(name, mesh)
        dress(obj, mesh)
        bpy.context.collection.objects.link(obj)
    except BaseException:
        if obj is not None:
            bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)
        raise
    return obj
