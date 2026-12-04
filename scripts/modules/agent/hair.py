# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Anime hair from guides: a ribbon (a quad strip) or a clump (a tube of lens cross-section) along
each guide curve, with the attributes a toon shader and a hair rig read, a check against the head,
and a bone chain per strand.

Guides come from a hair ``Curves`` object, a legacy curve object or point lists; each is followed
through its points as Blender draws hair (Catmull-Rom) and cut into segments of about
``segment_length``. For soft, clean shading give the result custom normals from a proxy shape:
``normals.from_proxy(hair, "ELLIPSOID")``.
"""

from __future__ import annotations

__all__ = (
    "KINDS",
    "chains",
    "check",
    "guides",
    "strands",
)

import math
from collections.abc import Iterable, Sequence
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils.bvhtree import BVHTree

from ._result import returns

Array = npt.NDArray[np.float64]
#: What ``guides`` (and ``strands``) take: a curves or curve object, or point lists.
Source = bpy.types.Object | Sequence[npt.ArrayLike]

#: The kinds of strand ``strands`` makes.
KINDS = ("RIBBON", "CLUMP")

_DENSE = 16  # Catmull-Rom samples per guide segment, before the even resampling.


def _number(name: str, value: object, *, low: float | None = None, above: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, not {value!r}")
    number = float(value)
    if low is not None and number < low:
        raise ValueError(f"{name} must be at least {low}, not {value!r}")
    if above is not None and number <= above:
        raise ValueError(f"{name} must be more than {above}, not {value!r}")
    return number


def _mesh_object(obj: object, name: str) -> bpy.types.Object:
    if not isinstance(obj, bpy.types.Object) or not isinstance(obj.data, bpy.types.Mesh):
        raise TypeError(f"{name} must be a mesh object, not {obj!r}")
    return obj


def _world(points: Array, obj: bpy.types.Object) -> Array:
    m = np.array(obj.matrix_world, dtype=np.float64)
    return points @ m[:3, :3].T + m[:3, 3]


def _hair_lines(curves: bpy.types.Curves) -> list[Array]:
    """The curves' points as authored (object space), one array per curve."""
    co = np.zeros(len(curves.points) * 3, dtype=np.float64)
    curves.position_data.foreach_get("vector", co)
    co = co.reshape(-1, 3)
    offsets = np.zeros(len(curves.curves) + 1, dtype=np.int32)
    curves.curve_offset_data.foreach_get("value", offsets)
    return [co[a:b] for a, b in zip(offsets[:-1].tolist(), offsets[1:].tolist(), strict=True)]


def _curve_lines(curve: bpy.types.Curve) -> list[Array]:
    """Each spline as Blender evaluates it (Bezier at its resolution, NURBS from its knots),
    object space, from a copy of the curve with no bevel, extrusion or offset."""
    plain = curve.copy()
    assert isinstance(plain, bpy.types.Curve)
    holder = bpy.data.objects.new("_agent_hair_guides", plain)
    try:
        plain.bevel_depth = 0.0
        plain.bevel_mode = 'ROUND'
        plain.bevel_object = None
        plain.taper_object = None
        plain.extrude = 0.0
        plain.offset = 0.0
        mesh = holder.to_mesh()
        assert mesh is not None
        try:
            co = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
            mesh.vertices.foreach_get("co", co)
            edges = np.zeros(len(mesh.edges) * 2, dtype=np.int32)
            mesh.edges.foreach_get("vertices", edges)
        finally:
            holder.to_mesh_clear()
    finally:
        bpy.data.objects.remove(holder)
        bpy.data.curves.remove(plain)
    co = co.reshape(-1, 3)
    # A spline's points are consecutive, each joined to the next by an edge.
    pairs = np.sort(edges.reshape(-1, 2), axis=1)
    joined = np.zeros(max(len(co) - 1, 0), dtype=np.bool_)
    step = pairs[pairs[:, 1] - pairs[:, 0] == 1, 0]
    joined[step] = True
    breaks = np.flatnonzero(~joined) + 1
    return [part for part in np.split(co, breaks) if len(part)]


def guides(source: Source) -> list[Array]:
    """
    Guide curves as world-space point arrays, root first.

    :param source: A hair ``Curves`` object (its curves as authored, not the children a
        modifier makes), a legacy curve object (each spline as Blender evaluates it, without
        bevel), or a list of point lists (world space).
    :return: One (N, 3) float array per guide, N >= 2, repeated points removed.
    :raises TypeError: For a source that is none of those.
    :raises ValueError: For no guides, or a guide (named by its index) with under two distinct
        points.
    """
    if isinstance(source, bpy.types.Object):
        data = source.data
        if isinstance(data, bpy.types.Curves):
            lines = [_world(line, source) for line in _hair_lines(data)]
        elif isinstance(data, bpy.types.Curve):
            lines = [_world(line, source) for line in _curve_lines(data)]
        else:
            raise TypeError(f"source must be a hair Curves object, a curve object or point lists, not "
                            f"{source.name!r} (type {source.type})")
    elif isinstance(source, (str, bytes, bpy.types.ID)):
        raise TypeError(f"source must be a hair Curves object, a curve object or point lists, not {source!r}")
    else:
        try:
            lines = [np.array(line, dtype=np.float64) for line in cast(Iterable[object], source)]
        except (TypeError, ValueError) as error:
            raise TypeError(f"source must be a hair Curves object, a curve object or point lists: {error}") from error
    if not lines:
        raise ValueError("no guides: the source holds no curves")
    out: list[Array] = []
    for index, line in enumerate(lines):
        if line.ndim != 2 or line.shape[1] != 3 or not np.isfinite(line).all():
            raise ValueError(f"guide {index} must be a list of finite (x, y, z) points")
        if len(line) < 2:
            raise ValueError(f"guide {index} has {len(line)} point(s): it needs at least 2")
        steps = np.linalg.norm(np.diff(line, axis=0), axis=1)
        kept = line[np.concatenate(([True], steps > 1e-9))]
        if len(kept) < 2:
            raise ValueError(f"guide {index} has no length: its points are all in one place")
        out.append(kept)
    return out


_read_guides = guides  # ``strands`` takes a parameter of that name.


def _catmull_rom(points: Array) -> Array:
    """A dense polyline through ``points`` along the uniform Catmull-Rom spline (Blender's hair
    curve type), its ends extended by reflection."""
    padded = np.concatenate((2.0 * points[:1] - points[1:2], points, 2.0 * points[-1:] - points[-2:-1]))
    u = np.linspace(0.0, 1.0, _DENSE, endpoint=False)[:, None]
    u2, u3 = u * u, u * u * u
    out = []
    for j in range(len(points) - 1):
        p0, p1, p2, p3 = padded[j], padded[j + 1], padded[j + 2], padded[j + 3]
        out.append(0.5 * (2.0 * p1 + (p2 - p0) * u + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
                          + (3.0 * p1 - p0 - 3.0 * p2 + p3) * u3))
    out.append(points[-1:])
    return np.concatenate(out)


def _resample(line: Array, count: int) -> Array:
    """``count`` + 1 points evenly spaced along the polyline ``line`` by arc length."""
    lengths: Array = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))))
    targets: Array = np.linspace(0.0, float(lengths[-1]), count + 1)
    return np.stack([np.interp(targets, lengths, line[:, k]) for k in range(3)], axis=1)


class _Scalp:
    """The scalp's surface in world space: nearest points, their face and smooth normals."""

    def __init__(self, obj: bpy.types.Object) -> None:
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = evaluated.to_mesh()
        assert mesh is not None
        try:
            mesh.calc_loop_triangles()
            co = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
            mesh.vertices.foreach_get("co", co)
            normals = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
            mesh.vertex_normals.foreach_get("vector", normals)
            tris = np.zeros(len(mesh.loop_triangles) * 3, dtype=np.int32)
            mesh.loop_triangles.foreach_get("vertices", tris)
        finally:
            evaluated.to_mesh_clear()
        if not len(tris):
            raise ValueError(f"the scalp {obj.name!r} has no faces")
        m = np.array(obj.matrix_world, dtype=np.float64)
        self.co: Array = co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
        smooth = normals.reshape(-1, 3) @ np.linalg.inv(m[:3, :3])  # by the inverse transpose
        self.normals: Array = smooth / np.maximum(np.linalg.norm(smooth, axis=1), 1e-12)[:, None]
        tris = tris.reshape(-1, 3)
        # A mirroring matrix turns the faces inside out in world space: wind them back.
        self.tris: npt.NDArray[np.int32] = tris[:, ::-1].copy() if np.linalg.det(m[:3, :3]) < 0.0 else tris
        self.tree: BVHTree = BVHTree.FromPolygons(self.co.tolist(), self.tris.tolist(), all_triangles=True)

    def nearest(self, point: Array) -> tuple[Array, Array, float]:
        """The nearest surface point, its smooth normal there, and the signed distance to it
        (negative inside, by the face normal)."""
        location, face_normal, index, distance = self.tree.find_nearest(point.tolist())
        assert location is not None and face_normal is not None and index is not None and distance is not None
        q = np.array(location)
        a, b, c = self.co[self.tris[index]]
        weights = _barycentric(q, a, b, c)
        normal = weights @ self.normals[self.tris[index]]
        length = float(np.linalg.norm(normal))
        normal = normal / length if length > 1e-12 else np.array(face_normal)
        sign = 1.0 if float(np.dot(point - q, np.array(face_normal))) >= 0.0 else -1.0
        return q, normal, sign * float(distance)

    def signed_distance(self, point: Array) -> float:
        """Distance to the surface, negative inside (by the nearest face's normal)."""
        location, face_normal, _index, distance = self.tree.find_nearest(point.tolist())
        assert location is not None and face_normal is not None and distance is not None
        inside = (point[0] - location[0]) * face_normal[0] + (point[1] - location[1]) * face_normal[1] \
            + (point[2] - location[2]) * face_normal[2] < 0.0
        return -float(distance) if inside else float(distance)


def _barycentric(p: Array, a: Array, b: Array, c: Array) -> Array:
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = float(v0 @ v0), float(v0 @ v1), float(v1 @ v1)
    d20, d21 = float(v2 @ v0), float(v2 @ v1)
    denom = d00 * d11 - d01 * d01
    if abs(denom) < 1e-30:
        return np.array([1.0, 0.0, 0.0])
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    return np.clip(np.array([1.0 - v - w, v, w]), 0.0, 1.0)


def _tangents(samples: Array) -> Array:
    ahead = np.concatenate((samples[1:], samples[-1:]))
    behind = np.concatenate((samples[:1], samples[:-1]))
    tangent = ahead - behind
    return tangent / np.maximum(np.linalg.norm(tangent, axis=1), 1e-12)[:, None]


def _frames(tangents: Array, outward: Array, twist: float, t: Array) -> tuple[Array, Array]:
    """Each sample's face normal (``outward`` across the tangent, turned ``twist`` radians from
    root to tip) and its width direction (tangent x normal)."""
    normals = np.zeros_like(tangents)
    previous: Array | None = None
    for i, (tangent, out) in enumerate(zip(tangents, outward, strict=True)):
        across = out - float(out @ tangent) * tangent
        if float(np.linalg.norm(across)) < 1e-3 * max(float(np.linalg.norm(out)), 1e-12):
            if previous is not None:
                across = previous - float(previous @ tangent) * tangent
            if previous is None or float(np.linalg.norm(across)) < 1e-6:
                axis = np.eye(3)[int(np.argmin(np.abs(tangent)))]
                across = np.cross(tangent, np.cross(axis, tangent))
        across /= float(np.linalg.norm(across))
        if previous is not None and float(across @ previous) < 0.0:
            across = -across  # Same side as the sample before: where the tangent crosses ``out``, no flip.
        normals[i] = across
        previous = across
    angle = twist * t
    sideways = np.cross(tangents, normals)
    turned = normals * np.cos(angle)[:, None] + sideways * np.sin(angle)[:, None]
    return turned, np.cross(tangents, turned)


def _lens(sides: int) -> tuple[Array, Array]:
    """The lens cross-section's corners: (across, through) in units of the half width and half
    thickness, pointed at the two ends across."""
    a = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    return np.cos(a), np.sin(a) * np.abs(np.sin(a))


def _clear(surface: _Scalp, samples: Array, clearance: Array) -> None:
    """Put the root ``clearance`` out of the surface along its normal, and push every later sample
    nearer than its ``clearance`` (or inside) out to it, in place."""
    for i in range(len(samples)):
        q, normal, distance = surface.nearest(samples[i])
        if i == 0 or distance < clearance[i]:
            samples[i] = q + float(clearance[i]) * normal


def _oriented(surface: _Scalp, samples: Array, twist: float, t: Array) -> tuple[Array, Array, Array, Array]:
    """Tangents, face normals and width directions facing away from ``surface``, and its normal
    nearest each sample."""
    tangents = _tangents(samples)
    outward = np.array([surface.nearest(p)[1] for p in samples])
    normals, across = _frames(tangents, outward, twist, t)
    return tangents, normals, across, outward


class _Builder:
    """Vertices, faces (as corner lists), corner UVs and per-point and per-face attributes."""

    def __init__(self) -> None:
        self.co: list[Array] = []
        self.distance: list[Array] = []
        self.tangent: list[Array] = []
        self.corners: list[int] = []
        self.starts: list[int] = []
        self.uv: list[tuple[float, float]] = []
        self.strand: list[int] = []
        self.count: int = 0

    def points(self, co: Array, distance: Array, tangent: Array) -> int:
        first = self.count
        self.co.append(co)
        self.distance.append(distance)
        self.tangent.append(tangent)
        self.count += len(co)
        return first

    def face(self, corners: Sequence[int], uvs: Sequence[tuple[float, float]], strand: int) -> None:
        self.starts.append(len(self.corners))
        self.corners += list(corners)
        self.uv += list(uvs)
        self.strand.append(strand)


def _ribbon(build: _Builder, strand: int, samples: Array, tangents: Array, across: Array, widths: Array,
            t: Array) -> None:
    n = len(samples) - 1
    tip = widths[-1] <= 1e-9
    rows = n if tip else n + 1
    half = (widths[:rows] / 2.0)[:, None] * across[:rows]
    rails = np.stack((samples[:rows] - half, samples[:rows] + half), axis=1).reshape(-1, 3)
    base = build.points(rails, np.repeat(t[:rows], 2), np.repeat(tangents[:rows], 2, axis=0))
    for i in range(n):
        left, right = base + 2 * i, base + 2 * i + 1
        if tip and i == n - 1:
            end = build.points(samples[-1:], t[-1:], tangents[-1:])
            build.face((left, right, end), ((0.0, t[i]), (1.0, t[i]), (0.5, 1.0)), strand)
        else:
            build.face((left, right, right + 2, left + 2),
                       ((0.0, t[i]), (1.0, t[i]), (1.0, t[i + 1]), (0.0, t[i + 1])), strand)


def _section(what: str, widths: Array, normals: Array, across: Array, sides: int, thickness: float) -> Array:
    """Each sample's cross-section corners, relative to the sample: (samples, corners, 3)."""
    if what == "RIBBON":
        x, y = np.array([-1.0, 1.0]), np.zeros(2)
    else:
        x, y = _lens(sides)
    half = widths[:, None] / 2.0
    return (half * x)[:, :, None] * across[:, None, :] + (half * thickness * y)[:, :, None] * normals[:, None, :]


def _clump(build: _Builder, strand: int, samples: Array, tangents: Array, normals: Array, across: Array,
           widths: Array, t: Array, sides: int, thickness: float) -> None:
    n = len(samples) - 1
    tip = widths[-1] <= 1e-9
    rows = n if tip else n + 1
    rings = samples[:rows, None, :] + _section("CLUMP", widths[:rows], normals[:rows], across[:rows], sides,
                                               thickness)
    base = build.points(rings.reshape(-1, 3), np.repeat(t[:rows], sides), np.repeat(tangents[:rows], sides, axis=0))
    for i in range(rows - 1):
        for k in range(sides):
            a, b = base + i * sides + k, base + i * sides + (k + 1) % sides
            build.face((a, a + sides, b + sides, b),
                       ((k / sides, t[i]), (k / sides, t[i + 1]), ((k + 1) / sides, t[i + 1]),
                        ((k + 1) / sides, t[i])), strand)
    last = rows - 1
    end = build.points(samples[-1:], t[-1:], tangents[-1:])
    for k in range(sides):
        a, b = base + last * sides + k, base + last * sides + (k + 1) % sides
        build.face((a, end, b), ((k / sides, t[last]), ((k + 0.5) / sides, 1.0), ((k + 1) / sides, t[last])), strand)


def strands(
    guides: Source,
    *,
    kind: str = "RIBBON",
    width: float = 0.02,
    width_profile: Sequence[float] = (1.0, 0.8, 0.0),
    thickness: float = 0.35,
    sides: int = 6,
    segment_length: float | None = None,
    twist: float = 0.0,
    scalp: bpy.types.Object | None = None,
    offset: float = 0.002,
    tiles: tuple[int, int] = (1, 1),
    seed: int = 0,
    name: str = "Hair",
) -> bpy.types.Object:
    """
    A hair mesh with one strand along each guide, in world space (the object at the identity,
    in the active collection, smooth shaded).

    - ``"RIBBON"``: a quad strip, its front facing away from the scalp (the scalp's normal
      nearest each point, or without a scalp, away from the middle of all the guides). A zero
      tip width ends it in one triangle.
    - ``"CLUMP"``: a tube of ``sides`` corners whose cross-section is a lens ``width`` across
      and ``width`` x ``thickness`` through, oriented as a ribbon would be, ending in a fan to
      the tip; its root ring is open.

    Each guide is followed along its Catmull-Rom curve and cut into ceil(length /
    ``segment_length``) equal segments (length of the guide's polyline). With a ``scalp``, the
    strand's surface stays ``offset`` out of it: the root is put out along the scalp's normal by
    ``offset`` plus as far as the strand's cross-section reaches back towards the scalp there (a
    clump's half thickness; nothing for a flat ribbon), and every later point nearer than that
    (or inside) is pushed out to it.

    Attributes: ``hair_root_distance`` (point float: 0 at the root, 1 at the tip, by length),
    ``hair_tangent`` (point vector: unit, root to tip), ``hair_strand`` (face int: the guide's
    index). UVs (``UVMap``): v from 0 at the root to 1 at the tip, u from 0 to 1 across (around
    a clump); with ``tiles=(columns, rows)`` each strand is put in one tile, picked by ``seed``
    (the same every run). For clean cel shading: ``normals.from_proxy(hair, "ELLIPSOID")``.

    :param guides: Guides as ``guides`` takes them (an object or point lists).
    :param width: Width at the root, metres (``width_profile`` scales it).
    :param width_profile: Width factors spread evenly from root to tip (linear between); all
        positive but the last, which may be 0.
    :param thickness: A clump's thickness through, as a share of its width.
    :param sides: A clump's corners around (3 or more).
    :param segment_length: Longest segment, metres (default ``width``).
    :param twist: Degrees the strand turns about itself from root to tip.
    :param offset: How far out of the scalp the strands stay, metres.
    :param tiles: Tiles (columns, rows) of a hair texture to spread the strands over.
    :param seed: Picks each strand's tile.
    :return: The new mesh object.
    :raises TypeError: For guides ``guides`` refuses, a scalp that is not a mesh object, or a seed
        that is not an int.
    :raises ValueError: For bad options (named) or guides; nothing is made then.
    """
    what = kind if isinstance(kind, str) else ""  # pyright: ignore[reportUnnecessaryIsInstance]
    if what not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}, not {kind!r}")
    root_width = _number("width", width, above=0.0)
    if isinstance(width_profile, (str, bytes)) or not isinstance(width_profile, Sequence) or not width_profile:  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ValueError(f"width_profile must be a non-empty list of numbers, not {width_profile!r}")
    profile = np.array([_number("width_profile", f, low=0.0) for f in width_profile])
    if (profile[:-1] <= 0.0).any() or (len(profile) == 1 and profile[0] <= 0.0):
        raise ValueError(f"width_profile must be positive except at the tip, not {tuple(width_profile)!r}")
    depth = _number("thickness", thickness, above=0.0)
    if isinstance(sides, bool) or not isinstance(sides, int) or sides < 3:  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ValueError(f"sides must be an int of 3 or more, not {sides!r}")
    step = root_width if segment_length is None else _number("segment_length", segment_length, above=0.0)
    turn = math.radians(_number("twist", twist))
    gap = _number("offset", offset, low=0.0)
    if (not isinstance(tiles, Sequence) or len(tiles) != 2  # pyright: ignore[reportUnnecessaryIsInstance]
            or any(isinstance(c, bool) or not isinstance(c, int) or c < 1 for c in tiles)):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ValueError(f"tiles must be two ints of 1 or more (columns, rows), not {tiles!r}")
    columns, rows = int(tiles[0]), int(tiles[1])
    if isinstance(seed, bool) or not isinstance(seed, int):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(f"seed must be an int, not {seed!r}")
    if not isinstance(name, str) or not name:  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ValueError(f"name must be a non-empty string, not {name!r}")
    if scalp is not None:
        _mesh_object(scalp, "scalp")
    lines = _read_guides(guides)
    surface = _Scalp(scalp) if scalp is not None else None
    middle = np.concatenate(lines).mean(axis=0)

    build = _Builder()
    for index, line in enumerate(lines):
        segments = max(1, math.ceil(float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum()) / step - 1e-9))
        samples = _resample(_catmull_rom(line), segments)
        t = np.linspace(0.0, 1.0, segments + 1)
        widths = root_width * np.interp(t, np.linspace(0.0, 1.0, len(profile)), profile)
        if surface is None:
            tangents = _tangents(samples)
            normals, across = _frames(tangents, samples - middle, turn, t)
        else:
            # Keep the middle line ``offset`` out, then the strand's surface: push each sample out by
            # how far its cross-section reaches towards the scalp, and turn the frames again.
            _clear(surface, samples, np.full(len(samples), gap))
            tangents, normals, across, outward = _oriented(surface, samples, turn, t)
            corners = _section(what, widths, normals, across, sides, depth)
            reach = np.maximum((-np.einsum("skc,sc->sk", corners, outward)).max(axis=1), 0.0)
            _clear(surface, samples, gap + reach)
            tangents, normals, across, _outward = _oriented(surface, samples, turn, t)
        if what == "RIBBON":
            _ribbon(build, index, samples, tangents, across, widths, t)
        else:
            _clump(build, index, samples, tangents, normals, across, widths, t, sides, depth)

    tile = np.random.default_rng(seed).integers(0, columns * rows, size=len(lines))
    strand = np.array(build.strand, dtype=np.int32)
    starts = np.array(build.starts, dtype=np.int32)
    corner_strand = np.repeat(strand, np.diff(np.append(starts, len(build.corners))))
    uv = np.array(build.uv, dtype=np.float64)
    uv[:, 0] = (tile[corner_strand] % columns + uv[:, 0]) / columns
    uv[:, 1] = (tile[corner_strand] // columns + uv[:, 1]) / rows
    return _mesh(name, build, uv)


def _mesh(name: str, build: _Builder, uv: Array) -> bpy.types.Object:
    co = np.concatenate(build.co)
    mesh = bpy.data.meshes.new(name)
    try:
        mesh.vertices.add(len(co))
        mesh.vertices.foreach_set("co", co.astype(np.float32).ravel())
        mesh.loops.add(len(build.corners))
        mesh.loops.foreach_set("vertex_index", np.array(build.corners, dtype=np.int32))
        mesh.polygons.add(len(build.starts))
        mesh.polygons.foreach_set("loop_start", np.array(build.starts, dtype=np.int32))
        mesh.update(calc_edges=True)
        mesh.polygons.foreach_set("use_smooth", np.ones(len(build.starts), dtype=np.bool_))
        layer = mesh.uv_layers.new(name="UVMap")
        assert layer is not None
        layer.uv.foreach_set("vector", uv.astype(np.float32).ravel())
        distance = mesh.attributes.new("hair_root_distance", 'FLOAT', 'POINT')
        assert isinstance(distance, bpy.types.FloatAttribute)
        distance.data.foreach_set("value", np.concatenate(build.distance).astype(np.float32))
        tangent = mesh.attributes.new("hair_tangent", 'FLOAT_VECTOR', 'POINT')
        assert isinstance(tangent, bpy.types.FloatVectorAttribute)
        tangent.data.foreach_set("vector", np.concatenate(build.tangent).astype(np.float32).ravel())
        strand = mesh.attributes.new("hair_strand", 'INT', 'FACE')
        assert isinstance(strand, bpy.types.IntAttribute)
        strand.data.foreach_set("value", np.array(build.strand, dtype=np.int32))
        obj = bpy.data.objects.new(name, mesh)
    except BaseException:
        bpy.data.meshes.remove(mesh)
        raise
    bpy.context.collection.objects.link(obj)
    return obj


def _evaluated_world(obj: bpy.types.Object) -> tuple[Array, npt.NDArray[np.int32] | None, npt.NDArray[np.int32]]:
    """The evaluated mesh's world-space vertices, each vertex's ``hair_strand`` (from its faces;
    None without the attribute), and its edges."""
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    assert mesh is not None
    try:
        co = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
        mesh.vertices.foreach_get("co", co)
        edges = np.zeros(len(mesh.edges) * 2, dtype=np.int32)
        mesh.edges.foreach_get("vertices", edges)
        strand: npt.NDArray[np.int32] | None = None
        found = next((a for a in mesh.attributes if a.name == "hair_strand"), None)
        if isinstance(found, bpy.types.IntAttribute) and found.domain == 'FACE':
            values = np.zeros(len(found.data), dtype=np.int32)
            found.data.foreach_get("value", values)
            corners = np.zeros(len(mesh.loops), dtype=np.int32)
            mesh.loops.foreach_get("vertex_index", corners)
            sizes = np.zeros(len(mesh.polygons), dtype=np.int32)
            mesh.polygons.foreach_get("loop_total", sizes)
            strand = np.full(len(mesh.vertices), -1, dtype=np.int32)
            strand[corners] = np.repeat(values, sizes)
    finally:
        evaluated.to_mesh_clear()
    return _world(co.reshape(-1, 3), obj), strand, edges.reshape(-1, 2)


@returns("penetrating_vertices", "worst_depth", "strands_affected")
def check(hair_obj: bpy.types.Object, head_obj: bpy.types.Object, *, min_offset: float = 0.0) -> dict[str, Any]:
    """
    Hair vertices inside the head, or nearer its surface than ``min_offset``, as evaluated
    (modifiers and pose applied), world space. Inside is judged by the nearest face's normal.

    :param min_offset: Metres the hair must stay out of the head.
    :return: {"penetrating_vertices": how many, "worst_depth": metres inside ``min_offset`` of
        the worst (0.0 when none), "strands_affected": strands (``hair_strand``, else connected
        pieces) with any}.
    :raises TypeError: For objects that are not meshes (named).
    :raises ValueError: For a bad ``min_offset``, or a head with no faces.
    """
    _mesh_object(hair_obj, "hair_obj")
    _mesh_object(head_obj, "head_obj")
    limit = _number("min_offset", min_offset)
    head = _Scalp(head_obj)
    co, strand, edges = _evaluated_world(hair_obj)
    depth = np.array([limit - head.signed_distance(p) for p in co]) if len(co) else np.zeros(0)
    bad = depth > 0.0
    if strand is None:
        strand = _pieces(len(co), edges)
    return {
        "penetrating_vertices": int(bad.sum()),
        "worst_depth": round(float(depth[bad].max()), 6) if bad.any() else 0.0,
        "strands_affected": len(set(strand[bad].tolist())),
    }


def _pieces(count: int, edges: npt.NDArray[np.int32]) -> npt.NDArray[np.int32]:
    root = np.arange(count)

    def find(v: int) -> int:
        while root[v] != v:
            root[v] = root[root[v]]
            v = int(root[v])
        return v

    for a, b in edges.tolist():
        ra, rb = find(a), find(b)
        if ra != rb:
            root[max(ra, rb)] = min(ra, rb)
    return np.array([find(v) for v in range(count)], dtype=np.int32)


def chains(hair_obj: bpy.types.Object, armature_obj: bpy.types.Object, parent: str, *, bones_per_chain: int = 4,
           prefix: str = "hair") -> list[list[str]]:
    """
    A bone chain along each strand of a ``strands`` mesh, rooted at the strand's root and parented
    to ``parent``, the strand skinned to it: ``rig.chains_from_strips`` with its roots from
    ``hair_root_distance``.

    :return: The chains' bone names, root first, in strand order.
    :raises TypeError: For a non-mesh hair or a non-armature.
    :raises ValueError: For hair without ``hair_root_distance``, an unknown parent,
        ``bones_per_chain`` < 1, or names already in use. Nothing is added then.
    """
    from .rig import chains_from_strips

    _mesh_object(hair_obj, "hair_obj")
    mesh = hair_obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    found = next((a for a in mesh.attributes if a.name == "hair_root_distance"), None)
    if not isinstance(found, bpy.types.FloatAttribute) or found.domain != 'POINT':
        raise ValueError(f"{hair_obj.name!r} has no point attribute hair_root_distance: make it with hair.strands")
    return chains_from_strips(armature_obj, hair_obj, parent, root_attribute="hair_root_distance",
                              bones_per_chain=bones_per_chain, prefix=prefix, island_min_verts=3)
