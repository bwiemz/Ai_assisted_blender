# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Anime hair from guides: a ribbon (a quad strip) or a clump (a tube of lens cross-section) along
each guide curve, with the attributes a toon shader and a hair rig read, a check against the head,
and a bone chain per strand; and its shading data for ``agent.toon``: angel-ring UVs and texture
(``highlight_uvs``, ``highlight_texture``), strand-tip alpha (``tip_alpha``) and the hair's
shadow on the face (``shadow_mask``).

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
    "highlight_texture",
    "highlight_uvs",
    "shadow_mask",
    "strands",
    "tip_alpha",
)

import math
from collections.abc import Iterable, Sequence
from contextlib import ExitStack
from itertools import chain
from typing import Any, cast

import _agent
import bpy
import numpy as np
import numpy.typing as npt
from mathutils.bvhtree import BVHTree

from ._images import data_image, keep
from ._numbers import finite, number, shown, whole
from ._outline import outline_off
from ._result import returns
from .parts import assign, check_name
from .texture._png import write_png
from .texture.mesh_maps import evaluated_mesh, texel_samples, world_positions

Array = npt.NDArray[np.float64]
#: What ``guides`` (and ``strands``) take: a curves or curve object, or point lists.
Source = bpy.types.Object | Sequence[npt.ArrayLike]

#: The kinds of strand ``strands`` makes.
KINDS = ("RIBBON", "CLUMP")

_DENSE = 16  # Catmull-Rom samples per guide segment, before the even resampling.
#: The most segments one ``strands`` call cuts its guides into (a units slip, not a hair set).
_MOST_SEGMENTS = 1_000_000
_MOST_SIDES = 64  # a clump's most corners around
_BANGS = 40.0  # degrees either side of the face's forward direction: bangs (above the eyes)
_BACK = 140.0  # degrees from forward and beyond: the back; between the two, the sides
_AHOGE = 20.0  # degrees from the crown: a strand rising from there is an ahoge
_HEAD_LANDMARKS = ("ear_top_L", "ear_top_R", "eye_top_L", "eye_top_R", "nose_tip", "crown")


def _number(name: str, value: object, *, low: float | None = None, above: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not finite(value):
        raise ValueError(f"{name} must be a finite number, not {shown(value)}")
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
    # A spline's points are consecutive, each joined to the next by an edge; a cyclic one's last
    # point is joined back to its first as well.
    pairs = np.sort(edges.reshape(-1, 2), axis=1)
    joined = np.zeros(max(len(co) - 1, 0), dtype=np.bool_)
    step = pairs[pairs[:, 1] - pairs[:, 0] == 1, 0]
    joined[step] = True
    breaks = np.flatnonzero(~joined) + 1
    closing = {(int(a), int(b)) for a, b in pairs[pairs[:, 1] - pairs[:, 0] > 1].tolist()}
    starts = [0, *breaks.tolist()]
    ends = [*breaks.tolist(), len(co)]
    return [np.concatenate((co[a:b], co[a:a + 1])) if (a, b - 1) in closing else co[a:b]
            for a, b in zip(starts, ends, strict=True) if b > a]


def guides(source: Source) -> list[Array]:
    """
    Guide curves as world-space point arrays, root first.

    :param source: A hair ``Curves`` object (its curves as authored, not the children a
        modifier makes), a legacy curve object (each spline as Blender evaluates it, without
        bevel; a cyclic one back to its first point), or a list of point lists (world space). An
        object's curves of under two distinct points are skipped, and a printed note says how
        many.
    :return: One (N, 3) float array per guide, N >= 2, repeated points removed.
    :raises TypeError: For a source that is none of those.
    :raises ValueError: For no guides, or a guide in point lists (named by its index) with under
        two distinct points.
    """
    return _guides(source)[0]


def _guides(source: Source) -> tuple[list[Array], list[int]]:
    """``guides``'s guides, and the index of each in the source (its curve, or its point list)."""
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
    owner = source.name if isinstance(source, bpy.types.Object) else None
    out: list[Array] = []
    indices: list[int] = []
    for index, line in enumerate(lines):
        if line.ndim != 2 or line.shape[1] != 3 or not np.isfinite(line).all():
            raise ValueError(f"guide {index} must be a list of finite (x, y, z) points")
        steps = np.linalg.norm(np.diff(line, axis=0), axis=1)
        kept = line[np.concatenate(([True], steps > 1e-9))]
        if len(kept) >= 2:
            out.append(kept)
            indices.append(index)
        elif owner is None:
            if len(line) < 2:
                raise ValueError(f"guide {index} has {len(line)} point(s): it needs at least 2")
            raise ValueError(f"guide {index} has no length: its points are all in one place")
    if owner is not None and len(out) < len(lines):
        if not out:
            raise ValueError(f"no guides: every curve of {owner!r} has under two distinct points")
        print(f"agent.hair.guides: skipped {len(lines) - len(out)} of the {len(lines)} curves of {owner!r}: "
              "under two distinct points")
    return out, indices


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


def _evaluated(obj: bpy.types.Object, what: str, cleanup: ExitStack) -> bpy.types.Object:
    """``obj`` as evaluated, without an ``agent.toon`` outline shell until ``cleanup`` closes;
    outside the view layer it is not, and a printed note says so when it has modifiers (they are
    left out then)."""
    _ = outline_off(obj, cleanup)
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    if not evaluated.is_evaluated and len(obj.modifiers):
        print(f"agent.hair: {what} {obj.name!r} is not in the view layer, so it is read without its modifiers")
    return evaluated


class _Scalp:
    """The scalp's surface in world space: nearest points, their face and smooth normals."""

    def __init__(self, obj: bpy.types.Object, what: str) -> None:
        with ExitStack() as cleanup:
            evaluated = _evaluated(obj, what, cleanup)
            m = np.array(evaluated.matrix_world, dtype=np.float64)
            try:
                inverse = np.linalg.inv(m[:3, :3])
            except np.linalg.LinAlgError:
                raise ValueError(f"{what} {obj.name!r} has a zero scale: it has no surface to measure from") from None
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
            raise ValueError(f"the {what} {obj.name!r} has no faces")
        self.co: Array = co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
        smooth = normals.reshape(-1, 3) @ inverse  # by the inverse transpose
        self.normals: Array = smooth / np.maximum(np.linalg.norm(smooth, axis=1), 1e-12)[:, None]
        tris = tris.reshape(-1, 3)
        # A mirroring matrix turns the faces inside out in world space: wind them back.
        self.tris: npt.NDArray[np.int32] = tris[:, ::-1].copy() if np.linalg.det(m[:3, :3]) < 0.0 else tris
        self.tree: BVHTree = BVHTree.FromPolygons(self.co.tolist(), self.tris.tolist(), all_triangles=True)

    def _found(self, points: Array) -> tuple[Array, Array, npt.NDArray[np.int64], Array]:
        """For each of ``points`` (N, 3): the nearest surface point, its face's normal and index,
        and the distance to it. Only the tree's queries run in Python, one per point."""
        find = self.tree.find_nearest
        # The tree is not empty and no distance limit is set, so every query finds a face.
        found = cast(list[tuple[Sequence[float], Sequence[float], int, float]], [find(p) for p in points.tolist()])
        count = len(found)
        return (np.fromiter(chain.from_iterable(f[0] for f in found), np.float64, 3 * count).reshape(-1, 3),
                np.fromiter(chain.from_iterable(f[1] for f in found), np.float64, 3 * count).reshape(-1, 3),
                np.fromiter((f[2] for f in found), np.int64, count),
                np.fromiter((f[3] for f in found), np.float64, count))

    def nearest(self, points: Array) -> tuple[Array, Array, Array]:
        """For each of ``points`` (N, 3): the nearest surface point, its smooth normal there, and
        the signed distance to it (negative inside, by the face normal)."""
        q, face_normal, index, distance = self._found(points)
        corners = self.tris[index]
        weights = _barycentric(q, self.co[corners[:, 0]], self.co[corners[:, 1]], self.co[corners[:, 2]])
        normal = np.einsum("nk,nkc->nc", weights, self.normals[corners])
        length = np.linalg.norm(normal, axis=1)
        normal = np.where((length > 1e-12)[:, None], normal / np.maximum(length, 1e-12)[:, None], face_normal)
        inside = np.einsum("nc,nc->n", points - q, face_normal) < 0.0
        return q, normal, np.where(inside, -distance, distance)

    def signed_distance(self, points: Array) -> Array:
        """For each of ``points`` (N, 3): the distance to the surface, negative inside (by the
        nearest face's normal)."""
        q, face_normal, _index, distance = self._found(points)
        inside = np.einsum("nc,nc->n", points - q, face_normal) < 0.0
        return np.where(inside, -distance, distance)


def _barycentric(p: Array, a: Array, b: Array, c: Array) -> Array:
    """Each row of ``p``'s barycentric weights in the triangle of the same row of ``a``, ``b``,
    ``c``, clipped to [0, 1]; (1, 0, 0) in a degenerate one."""
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = (v0 * v0).sum(axis=1), (v0 * v1).sum(axis=1), (v1 * v1).sum(axis=1)
    d20, d21 = (v2 * v0).sum(axis=1), (v2 * v1).sum(axis=1)
    denom = d00 * d11 - d01 * d01
    flat = np.abs(denom) < 1e-30
    denom = np.where(flat, 1.0, denom)
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    weights = np.clip(np.stack((1.0 - v - w, v, w), axis=1), 0.0, 1.0)
    weights[flat] = (1.0, 0.0, 0.0)
    return weights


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
    q, normal, distance = surface.nearest(samples)
    moved = distance < clearance
    moved[0] = True
    samples[moved] = q[moved] + clearance[moved, None] * normal[moved]


def _oriented(surface: _Scalp, samples: Array, twist: float, t: Array) -> tuple[Array, Array, Array, Array]:
    """Tangents, face normals and width directions facing away from ``surface``, and its normal
    nearest each sample."""
    tangents = _tangents(samples)
    outward = surface.nearest(samples)[1]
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
    part: str | None = None,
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

    Attributes: ``hair_root_distance`` (point float: 0 at the root, 1 at the tip, by length along
    the finished strand), ``hair_tangent`` (point vector: unit, root to tip), ``hair_strand`` (face
    int: the guide's index; of an object's guides, its curve's, so a curve ``guides`` skips leaves
    a gap). UVs (``UVMap``): v as ``hair_root_distance``, u from 0 to 1 across
    (around a clump); with ``tiles=(columns, rows)`` each strand is put in one tile, picked by ``seed``
    (the same every run). For clean cel shading: ``normals.from_proxy(hair, "ELLIPSOID")``.

    Parts (``agent.parts``), by where each strand's root lies round the head's up axis:
    ``hair_bangs`` within 40 degrees of the face's forward direction and above the eyes,
    ``hair_side_L`` and ``hair_side_R`` (the character's left and right) beyond that to 140
    degrees (or in front, below the eyes), ``hair_back`` the rest, and ``hair_ahoge`` a strand
    rising from within 20 degrees of the crown. The head is the scalp's ``agent_landmarks``
    (``retopo.anime_head``'s: the ears, eyes, nose tip and crown); without them, the head bone of
    the armature deforming or parenting the scalp (a bone named ``head``: its middle, pointing
    up, the armature facing -Y); without that, the guides' middle, +Z up and -Y forward.

    :param guides: Guides as ``guides`` takes them (an object or point lists).
    :param width: Width at the root, metres (``width_profile`` scales it).
    :param width_profile: Width factors spread evenly from root to tip (linear between); all
        positive but the last, which may be 0.
    :param thickness: A clump's thickness through, as a share of its width.
    :param sides: A clump's corners around (3 or more).
    :param segment_length: Longest segment, metres (default ``width``); all the guides together
        may be cut into at most 1,000,000 segments.
    :param twist: Degrees the strand turns about itself from root to tip.
    :param offset: How far out of the scalp the strands stay, metres.
    :param tiles: Tiles (columns, rows) of a hair texture to spread the strands over.
    :param seed: Picks each strand's tile.
    :param part: Put every strand in this one part instead.
    :return: The new mesh object.
    :raises TypeError: For guides ``guides`` refuses, a scalp that is not a mesh object, or a seed
        that is not an int.
    :raises ValueError: For bad options (named) or guides, or a scalp with no faces or a zero
        scale; nothing is made then.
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
    if isinstance(sides, bool) or not isinstance(sides, int) or not 3 <= sides <= _MOST_SIDES:  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ValueError(f"sides must be an int of 3 to {_MOST_SIDES}, not {shown(sides)}")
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
    own_part = None if part is None else check_name(part)
    lines, curves = _guides(guides)
    lengths = [float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum()) for line in lines]
    # Counted in floats first: a step small enough makes the quotient too large to count in an int.
    counts = [max(1.0, float(np.ceil(length / step - 1e-9))) for length in lengths]
    if sum(counts) > _MOST_SEGMENTS:
        given = "segment_length" if segment_length is not None else "segment_length (default: width)"
        raise ValueError(f"{given} {step:g} m would cut {sum(lengths):g} m of guides into {sum(counts):.3g} segments, "
                         f"over {_MOST_SEGMENTS:,}: is it in metres?")
    surface = _Scalp(scalp, "scalp") if scalp is not None else None
    middle = np.concatenate(lines).mean(axis=0)

    build = _Builder()
    for index, (line, count) in enumerate(zip(lines, counts, strict=True)):
        segments = int(count)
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
        # Root distance (and v) by length along the finished strand: putting the root on the scalp
        # may have made the first segment longer or shorter than the rest.
        along = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(samples, axis=0), axis=1))))
        share = along / along[-1] if along[-1] > 0.0 else t
        if what == "RIBBON":
            _ribbon(build, index, samples, tangents, across, widths, share)
        else:
            _clump(build, index, samples, tangents, normals, across, widths, share, sides, depth)

    tile = np.random.default_rng(seed).integers(0, columns * rows, size=len(lines))
    strand = np.array(build.strand, dtype=np.int32)
    starts = np.array(build.starts, dtype=np.int32)
    corner_strand = np.repeat(strand, np.diff(np.append(starts, len(build.corners))))
    uv = np.array(build.uv, dtype=np.float64)
    uv[:, 0] = (tile[corner_strand] % columns + uv[:, 0]) / columns
    uv[:, 1] = (tile[corner_strand] // columns + uv[:, 1]) / rows
    build.strand = np.asarray(curves, dtype=np.int32)[strand].tolist()  # each strand's index in the source
    if own_part is not None:
        kinds = [own_part] * len(lines)
    else:
        roots, tips = np.array([line[0] for line in lines]), np.array([line[-1] for line in lines])
        kinds = _hair_parts(roots, tips, _head(scalp, middle))
    return _mesh(name, build, uv, [kinds[i] for i in strand.tolist()])


def _head(scalp: bpy.types.Object | None, middle: Array) -> tuple[Array, Array, Array, float, Array]:
    """
    The head ``strands`` sorts strands round: its centre, up, forward (square to up), the eyes'
    height over the centre along up, and the crown's direction from the centre (world space).
    """
    up, forward = np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0])
    if scalp is None:
        return middle, up, forward, 0.0, up
    world = np.array(scalp.matrix_world, dtype=np.float64)
    mesh = cast(bpy.types.Mesh, scalp.data)
    raw: object = scalp.get("agent_landmarks")
    marks = cast(Any, raw).to_dict() if hasattr(raw, "to_dict") else {}
    if all(isinstance(marks.get(k), int) and 0 <= marks[k] < len(mesh.vertices) for k in _HEAD_LANDMARKS):
        at = {k: world[:3, :3] @ np.array(mesh.vertices[marks[k]].co, dtype=np.float64) + world[:3, 3]
              for k in _HEAD_LANDMARKS}
        up = _unit_or(world[:3, :3] @ up, up)
        centre = 0.5 * (at["ear_top_L"] + at["ear_top_R"])
        ahead = at["nose_tip"] - centre
        forward = _unit_or(ahead - (ahead @ up) * up, _unit_or(world[:3, :3] @ forward, forward))
        eyes = 0.5 * (at["eye_top_L"] + at["eye_top_R"])
        return centre, up, forward, float((eyes - centre) @ up), _unit_or(at["crown"] - centre, up)
    rig = scalp.parent if scalp.parent is not None and scalp.parent.type == 'ARMATURE' else next(
        (m.object for m in scalp.modifiers if isinstance(m, bpy.types.ArmatureModifier) and m.object is not None), None)
    bones = cast(bpy.types.Armature, rig.data).bones if rig is not None and rig.type == 'ARMATURE' else None
    bone = next((b for b in bones if b.name.lower().split(":")[-1].removeprefix("def-") == "head"), None) \
        if bones is not None else None
    if rig is None or bone is None:
        return middle, up, forward, 0.0, up
    frame = np.array(rig.matrix_world, dtype=np.float64)
    head, tail = (frame[:3, :3] @ np.array(p, dtype=np.float64) + frame[:3, 3] for p in (bone.head_local, bone.tail_local))
    up = _unit_or(tail - head, up)
    facing = frame[:3, :3] @ forward
    return 0.5 * (head + tail), up, _unit_or(facing - (facing @ up) * up, forward), 0.0, up


def _unit_or(vector: Array, fallback: Array) -> Array:
    """``vector`` made unit length, or ``fallback`` when it has none."""
    length = float(np.linalg.norm(vector))
    return vector / length if length > 1e-9 else fallback


def _hair_parts(roots: Array, tips: Array, head: tuple[Array, Array, Array, float, Array]) -> list[str]:
    """Each strand's part, from its root's place round the head (see ``strands``)."""
    centre, up, forward, eye_level, crown = head
    left = np.cross(up, forward)  # the character's left: +X for a head facing -Y, Z up
    offset = roots - centre
    height = offset @ up
    flat = offset - height[:, None] * up
    azimuth = np.degrees(np.arctan2(flat @ left, flat @ forward))
    lengths = np.linalg.norm(offset, axis=1)
    toward = np.divide(offset @ crown, lengths, out=np.zeros(len(roots)), where=lengths > 1e-12)
    rising = (tips - roots) @ up > 0.0
    found: list[str] = []
    for turn, high, polar, up_ward in zip(azimuth.tolist(), (height > eye_level).tolist(),
                                          np.degrees(np.arccos(np.clip(toward, -1.0, 1.0))).tolist(),
                                          rising.tolist(), strict=True):
        if polar <= _AHOGE and up_ward:
            found.append("hair_ahoge")
        elif abs(turn) <= _BANGS and high:
            found.append("hair_bangs")
        elif abs(turn) > _BACK:
            found.append("hair_back")
        else:
            found.append("hair_side_L" if turn >= 0.0 else "hair_side_R")
    return found


def _mesh(name: str, build: _Builder, uv: Array, face_parts: Sequence[str]) -> bpy.types.Object:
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
    try:
        _ = assign(obj, face_parts)
    except BaseException:
        bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)
        raise
    bpy.context.collection.objects.link(obj)
    return obj


def _evaluated_world(obj: bpy.types.Object) -> tuple[Array, npt.NDArray[np.int32] | None, npt.NDArray[np.int32]]:
    """The evaluated mesh's world-space vertices, each vertex's ``hair_strand`` (from its faces;
    None without the attribute), and its edges."""
    with ExitStack() as cleanup:
        evaluated = _evaluated(obj, "hair_obj", cleanup)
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
        return _world(co.reshape(-1, 3), evaluated), strand, edges.reshape(-1, 2)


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
    :raises ValueError: For a bad ``min_offset``, or a head with no faces or a zero scale.
    """
    _mesh_object(hair_obj, "hair_obj")
    _mesh_object(head_obj, "head_obj")
    limit = _number("min_offset", min_offset)
    head = _Scalp(head_obj, "head_obj")
    co, strand, edges = _evaluated_world(hair_obj)
    depth = limit - head.signed_distance(co)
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


# ---------------------------------------------------------------------------------------------
# Shading data


def _vector(name: str, value: object) -> Array:
    """Three finite numbers, else an error naming ``name``."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be three numbers, not {shown(value)}")
    items: Sequence[object] = value
    if len(items) != 3:
        raise ValueError(f"{name} must be three numbers, not {len(items)}")
    return np.array([number(v, name) for v in items], dtype=np.float64)


def _name(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, not {shown(value)}")
    if not value.strip():
        raise ValueError(f"{name} must not be empty")
    return value


def highlight_uvs(
    hair_obj: bpy.types.Object,
    head_obj: bpy.types.Object | None = None,
    *,
    uv_map: str = "HighlightUV",
    center: Sequence[float] | None = None,
    up: Sequence[float] = (0.0, 0.0, 1.0),
) -> str:
    """
    Angel-ring UVs: UV map ``uv_map`` on the hair, in which a band of rows of a texture
    (``highlight_texture``) is one ring round the head across every strand. Round the centre
    (``center``, else the world bounding-box centre of ``head_obj``, else of the hair), u is
    the azimuth about ``up`` over one turn (0 along world +X, or +Y when ``up`` is along X,
    a quarter turn toward ``up`` × that), and v the height along ``up``: 0 at the hair's lowest
    point and 1 at its highest, so a row of the texture is a level ring. A face whose corners
    straddle the turn's seam has those past it a turn on (u over 1; the texture repeats).

    The map is added after the hair's others (the active and render maps stay as they were),
    or rewritten when the hair has one of that name. Give the hair the ring with
    ``agent.toon.setup(hair, highlight=<image>, highlight_uv=uv_map)``.

    :param hair_obj: The hair mesh (``strands``' or any).
    :param head_obj: Any object, whose bounding box's centre is the ring's.
    :param uv_map: The UV map's name.
    :param center: The ring's centre in world space; overrides ``head_obj``.
    :param up: The ring's axis, in world space (any length but 0).
    :return: ``uv_map``.
    :raises TypeError: If ``hair_obj`` is not a mesh object or ``head_obj`` not an object, or
        for an argument of the wrong type.
    :raises ValueError: For an empty ``uv_map``, a ``center`` or ``up`` that is not three finite
        numbers (``up`` of length 0), a hair that has no faces or no height along ``up``, or one
        with no room for another UV map. Nothing is changed then.
    """
    hair = _mesh_object(hair_obj, "hair_obj")
    if head_obj is not None and not isinstance(cast(object, head_obj), bpy.types.Object):
        raise TypeError(f"head_obj must be an object or None, not {shown(head_obj)}")
    name = _name("uv_map", uv_map)
    axis = _vector("up", up)
    if float(np.linalg.norm(axis)) == 0.0:
        raise ValueError("up must not be (0, 0, 0)")
    axis = axis / np.linalg.norm(axis)
    if center is not None:
        middle = _vector("center", center)
    else:
        boxed = head_obj if head_obj is not None else hair
        corners = np.array([list(c) for c in boxed.bound_box], dtype=np.float64)
        middle = _world(corners, boxed).mean(axis=0)
    mesh = cast(bpy.types.Mesh, hair.data)
    if not len(mesh.polygons):
        raise ValueError(f"hair_obj: {hair.name!r} has no faces")
    co = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    corner_verts = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corner_verts)
    rel = _world(co.reshape(-1, 3), hair)[corner_verts] - middle
    height = rel @ axis
    span = float(height.max() - height.min())
    if span <= 1e-9:
        raise ValueError(f"hair_obj: {hair.name!r} has no height along up {tuple(up)}: v has nothing to spread over")
    east = np.array([0.0, 1.0, 0.0]) if abs(float(axis[0])) > 0.9 else np.array([1.0, 0.0, 0.0])
    east = east - float(east @ axis) * axis
    east /= np.linalg.norm(east)
    north = np.cross(axis, east)
    u = (np.arctan2(rel @ north, rel @ east) / (2.0 * math.pi)) % 1.0
    sides = np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", sides)
    face = np.repeat(np.arange(len(sides)), sides)  # corners are stored face by face
    high = np.full(len(sides), -np.inf)
    np.maximum.at(high, face, u)
    low = np.full(len(sides), np.inf)
    np.minimum.at(low, face, u)
    u = np.where(((high - low) > 0.5)[face] & (u < 0.5), u + 1.0, u)
    uv = np.column_stack((u, (height - height.min()) / span))

    layers = mesh.uv_layers
    layer = layers.get(name)
    if layer is None:
        active = layers.active.name if layers.active is not None else None
        layer = layers.new(name=name, do_init=False)
        if layer is None:
            raise ValueError(f"uv_map: {hair.name!r} has no room for another UV map")
        if active is not None:
            layers.active = layers[active]
    layer.uv.foreach_set("vector", uv.astype(np.float32).ravel())
    mesh.update()
    return name


def _smooth_step(edge: Array, half: float, v: Array) -> Array:
    """0 below ``edge - half``, 1 above ``edge + half``, smoothly between (a step at ``half`` 0)."""
    if half <= 0.0:
        return (v >= edge).astype(np.float64)
    t = np.clip((v - (edge - half)) / (2.0 * half), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


#: Strands ``highlight_texture`` breaks the band into, round u.
_RING_STRANDS = 48


def highlight_texture(
    size: int = 256,
    *,
    band: tuple[float, float] = (0.62, 0.72),
    softness: float = 0.15,
    breakup: float = 0.5,
    seed: int = 0,
    filepath: str | None = None,
) -> np.ndarray:
    """
    An angel-ring texture for ``highlight_uvs``' map: a grey band across it, white in its middle,
    from row v = ``band[0]`` up to ``band[1]`` (v 0 at the bottom), its edges feathered over
    ``softness`` of the band's height. Round u it is broken into 48 strands of random widths, each
    a spike: the lower edge reaches down by up to ``breakup`` of the band's height at the
    strand's middle, the upper edge dips by up to half that; the same for the same ``seed``, and
    continuous across u's seam. ``agent.toon`` adds its red channel on lit pixels.

    :param size: Width and height in pixels, 8 to 4096.
    :param band: The band's lower and upper rows, as v from 0 to 1.
    :param softness: The edges' feather, as a share of the band's height (0 to 1).
    :param breakup: How far the strands reach, as a share of the band's height (0, a plain band,
        to 1).
    :param seed: Picks the strands.
    :param filepath: Also save it here, as an 8-bit PNG of the values (not sRGB: a data image).
    :return: RGBA float32, (size, size, 4), grey in RGB, alpha 1, bottom row first.
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For a value out of range, naming it, or an empty ``filepath``.
    """
    pixels = whole(size, "size", low=8, high=4096)
    if isinstance(band, (str, bytes)) or not isinstance(cast(object, band), Sequence) or len(band) != 2:
        raise ValueError(f"band must be two rows (low, high), not {shown(band)}")
    low, high = number(band[0], "band", low=0.0, high=1.0), number(band[1], "band", low=0.0, high=1.0)
    if not low < high:
        raise ValueError(f"band must go up, low to high, not {shown(band)}")
    feather = number(softness, "softness", low=0.0, high=1.0)
    reach = number(breakup, "breakup", low=0.0, high=1.0)
    pick = whole(seed, "seed", low=-(2**63), high=2**63 - 1)
    if filepath is not None:
        _ = _name("filepath", filepath)

    rng = np.random.default_rng(pick % 2**64)
    widths = rng.uniform(0.5, 1.5, _RING_STRANDS)
    starts = np.concatenate([[0.0], np.cumsum(widths)]) / widths.sum()
    down, dip = rng.uniform(0.0, 1.0, _RING_STRANDS), rng.uniform(0.0, 1.0, _RING_STRANDS)
    u = (np.arange(pixels) + 0.5) / pixels
    strand = np.clip(np.searchsorted(starts, u, side="right") - 1, 0, _RING_STRANDS - 1)
    across = (u - starts[strand]) / (starts[strand + 1] - starts[strand])
    spike = 1.0 - np.abs(2.0 * across - 1.0)  # 0 at a strand's sides, 1 at its middle
    tall = high - low
    lower = low - reach * tall * down[strand] * spike
    upper = high - 0.5 * reach * tall * dip[strand] * spike
    v = ((np.arange(pixels) + 0.5) / pixels)[:, None]
    half = 0.5 * feather * tall
    grey = _smooth_step(lower[None, :], half, v) * (1.0 - _smooth_step(upper[None, :], half, v))
    out = np.ones((pixels, pixels, 4), dtype=np.float32)
    out[..., :3] = grey[..., None]
    if filepath is not None:
        image = bpy.data.images.new("_agent_highlight_texture", pixels, pixels, alpha=True)
        try:
            image.pixels.foreach_set(cast(Sequence[float], cast(object, out.ravel())))
            image.filepath_raw = bpy.path.abspath(filepath)
            image.file_format = 'PNG'
            image.save()
        finally:
            bpy.data.images.remove(image)
    return out


def tip_alpha(hair_obj: bpy.types.Object, *, start: float = 0.75, name: str = "hair_alpha") -> str:
    """
    Strand-tip alpha: point float attribute ``name``, 1 along each strand up to ``start`` of the
    way from root to tip (``hair_root_distance``) and falling linearly to 0 at the tip.
    ``agent.toon.setup(hair, alpha_attribute=name)`` then cuts the hair where it is under 0.5 (the
    outer half of the fall), in the toon view, EEVEE and the engine material, so tips taper
    however wide the strand. A point float attribute of that name is rewritten.

    :param start: Where the fall begins, as a share of the strand's length (0 to under 1).
    :param name: The attribute's name.
    :return: ``name``.
    :raises TypeError: If ``hair_obj`` is not a mesh object, or for an argument of the wrong type.
    :raises ValueError: For hair without the point float ``hair_root_distance`` (make it with
        ``strands``), a ``start`` out of range, or an empty name, one the mesh needs for itself
        (``position``, ``hair_root_distance``, ...) or one of an attribute of another type or
        domain (``hair_strand``, a UV map). Nothing is changed then.
    """
    hair = _mesh_object(hair_obj, "hair_obj")
    begin = number(start, "start", low=0.0)
    if begin >= 1.0:
        raise ValueError(f"start must be under 1, not {shown(start)}")
    attribute = _name("name", name)
    mesh = cast(bpy.types.Mesh, hair.data)
    found = next((a for a in mesh.attributes if a.name == "hair_root_distance"), None)
    if not isinstance(found, bpy.types.FloatAttribute) or found.domain != 'POINT':
        raise ValueError(f"{hair.name!r} has no point float attribute hair_root_distance: make the hair with "
                         "agent.hair.strands")
    existing = next((a for a in mesh.attributes if a.name == attribute), None)
    if attribute == "hair_root_distance" or (existing is not None and (existing.is_required or existing.is_internal)):
        raise ValueError(f"name: {attribute!r} is an attribute {hair.name!r} needs for itself")
    if existing is not None and not (existing.data_type == 'FLOAT' and existing.domain == 'POINT'):
        raise ValueError(f"name: {hair.name!r} already has a {existing.data_type} {existing.domain} attribute "
                         f"{attribute!r} (another kind of data): pick another name")
    distance = np.zeros(len(found.data), dtype=np.float64)
    found.data.foreach_get("value", distance)
    alpha = np.clip((1.0 - distance) / (1.0 - begin), 0.0, 1.0)
    made = existing if existing is not None else mesh.attributes.new(attribute, 'FLOAT', 'POINT')
    assert isinstance(made, bpy.types.FloatAttribute)
    made.data.foreach_set("value", alpha.astype(np.float32))
    mesh.update()
    return attribute


#: How far each shadow ray starts off the head, along the texel's normal (world units).
_SHADOW_LIFT = 0.001
#: Texels past the UV islands' edges that take their nearest covered texel's value.
_SHADOW_PADDING = 8


def _gaussian(values: Array, sigma: float) -> Array:
    """``values`` blurred by a Gaussian of ``sigma`` texels, zero outside the image (in the
    frequency domain, padded so that nothing wraps round)."""
    height, width = values.shape
    pad = min(math.ceil(4.0 * sigma), 2 * max(height, width))
    shape = (height + pad, width + pad)
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.rfftfreq(shape[1])[None, :]
    kernel = np.exp(-2.0 * math.pi**2 * sigma**2 * (fx * fx + fy * fy))
    return np.fft.irfft2(np.fft.rfft2(values, s=shape) * kernel, s=shape)[:height, :width]


def _areas(head: bpy.types.Object, uv_map: str | None) -> tuple[str, float, float]:
    """``head``'s UV map's name, its surface's world area and its layout's area within the 0-1
    square (UDIM tile 1001, the one a bake fills), as the scene shows it."""
    with ExitStack() as cleanup:
        mesh, matrix = evaluated_mesh(head, bpy.context.evaluated_depsgraph_get(), cleanup)
        layer = mesh.uv_layers.active if uv_map is None else mesh.uv_layers.get(uv_map)
        assert layer is not None  # texel_samples found it
        name = layer.name
        mesh.calc_loop_triangles()
        corners = np.zeros(len(mesh.loop_triangles) * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("loops", corners)
        verts = np.zeros(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", verts)
        uv = np.zeros(len(mesh.loops) * 2, dtype=np.float64)
        layer.uv.foreach_get("vector", uv)
        co = world_positions(mesh, matrix)
    tris = corners.reshape(-1, 3)
    p = co[verts[tris]]
    world = 0.5 * float(np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum())
    t = uv.reshape(-1, 2)[tris]
    e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    inside = ((t.mean(axis=1) >= 0.0) & (t.mean(axis=1) < 1.0)).all(axis=1)
    layout = 0.5 * float(np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])[inside].sum())
    return name, world, layout


def shadow_mask(
    head_obj: bpy.types.Object,
    hair_obj: bpy.types.Object,
    *,
    size: int = 1024,
    light: Sequence[float] = (0.0, -1.0, 0.35),
    softness: float = 0.004,
    uv_map: str | None = None,
    filepath: str | None = None,
    image_name: str = "HairShadow",
) -> bpy.types.Image:
    """
    The hair's shadow on the head, baked into the head's UV layout for ``agent.toon``'s
    ``hair_shadow``, which multiplies the lit term by it: white where the head is lit, black where
    the hair stands between it and the light.

    Each texel facing the light (``agent.texture.texel_samples``: the head as the scene shows it)
    sends a ray toward ``light`` from 1 mm off the surface along its normal; where the ray meets
    the hair (either side of its faces, as the scene shows it) the texel is in shadow. Texels
    facing away stay white: the toon's lit term darkens them already. The mask is then blurred by
    ``softness``, turned into texels by the layout's scale (the square root of the head's world
    area over its UV area), within the texels the layout covers; they then pad 8 texels past the
    islands' edges, and the rest is white. Bake it in the UV map the toon material samples (its
    ``uv_map``; both default to the active map), for the light the look is judged in: the mask
    does not follow a light that moves.

    :param head_obj: The head: a mesh with a UV layout.
    :param hair_obj: The hair mesh, whose faces cast the shadow.
    :param size: The image's width and height in pixels, 8 to 4096. Time and memory grow with its
        square: at 4096, some 4 million rays in Python (seconds to tens of seconds) and a few GB.
    :param light: The direction toward the light in world space (any length but 0): the default
        is in front of a character facing -Y, a little above.
    :param softness: The shadow edge's blur, a Gaussian's standard deviation in world units (0
        for a hard edge); past a quarter of the layout's width it blurs no further.
    :param uv_map: The head's UV map (default: its active one).
    :param filepath: Also save the mask here, as an 8-bit grey PNG that the image then loads from;
        without one the image is packed into the blend file.
    :param image_name: The image's name; an image of that name is replaced.
    :return: The image: float, Non-Color, the mask in RGB, alpha 1. Its ``agent_hair_shadow``
        property records ``uv_map``, ``light`` (unit), ``softness`` and ``overlap``: the share of
        the layout whose texels more than one island covers (a mirrored layout). Those texels
        hold the shadow of one of the islands' surfaces for all of them, which an asymmetric
        fringe gets wrong; a printed note says so past 5 %. Bake into a layout without overlaps
        (the toon material's ``uv_map``) for such hair.
    :raises TypeError: If ``head_obj`` or ``hair_obj`` is not a mesh object, or for an argument of
        the wrong type.
    :raises ValueError: For a missing UV map or one that covers no texel (naming ``uv_map``), a
        head or hair without faces, the same object or mesh twice, or a value out of range
        (naming it). No image is made or changed then, nor when the file cannot be written.
    """
    head = _mesh_object(head_obj, "head_obj")
    hair = _mesh_object(hair_obj, "hair_obj")
    if head == hair:
        raise ValueError("hair_obj is head_obj: the hair must be an object of its own")
    if head.data is hair.data:
        raise ValueError(f"hair_obj: {hair.name!r} shares head_obj's mesh {cast(bpy.types.Mesh, head.data).name!r}: the hair must be "
                         "a mesh of its own")
    pixels = whole(size, "size", low=8, high=4096)
    toward = _vector("light", light)
    length = float(np.linalg.norm(toward))
    if length < 1e-12:
        raise ValueError(f"light must be a direction, not {shown(light)}")
    toward /= length
    blur = number(softness, "softness", low=0.0)
    if filepath is not None:
        _ = _name("filepath", filepath)
    name = _name("image_name", image_name)

    samples = texel_samples(head, size=pixels, uv_map=uv_map)
    covered: npt.NDArray[np.bool_] = samples["mask"]
    if not covered.any():
        raise ValueError(f"uv_map: {head.name!r}'s UV layout covers no texel at size {pixels}")
    tree = _Scalp(hair, "hair_obj").tree
    layer, world, layout = _areas(head, uv_map)
    scale = math.sqrt(world / layout) / pixels if world > 0.0 and layout > 0.0 else 0.0
    overlap = max(0.0, 1.0 - float(covered.mean()) / layout) if layout > 0.0 else 0.0
    if overlap > 0.05:
        print(f"agent.hair.shadow_mask: {overlap:.0%} of {head.name!r}'s UV layout {layer!r} overlaps itself "
              "(mirrored islands?): those texels hold one island's shadow for all of them")

    points: Array = samples["position"][covered]
    normals: Array = samples["normal"][covered]
    facing = np.nonzero(normals @ toward > 0.0)[0]
    origins = points[facing] + _SHADOW_LIFT * normals[facing]
    cast_ray, direction = tree.ray_cast, toward.tolist()
    # One query per texel runs in Python; the tree's hit index is None for a miss.
    blocked = np.fromiter((cast_ray(origin, direction)[2] is not None for origin in origins.tolist()),
                          dtype=bool, count=len(origins))
    values = np.ones(len(points))
    values[facing[blocked]] = 0.0
    lit = np.ones((pixels, pixels))
    lit[covered] = values
    if blur > 0.0 and scale > 0.0:
        weight = covered.astype(np.float64)
        sigma = min(blur / scale, 0.25 * pixels)  # wider, the blur is already all but flat
        spread = _gaussian(lit * weight, sigma) / np.maximum(_gaussian(weight, sigma), 1e-12)
        lit = np.where(covered, np.clip(spread, 0.0, 1.0), 1.0)
    holes = np.ascontiguousarray(np.where(covered, lit, np.nan), dtype=np.float32)
    filled = np.frombuffer(_agent.uv_dilate(holes, pixels, pixels, 1, _SHADOW_PADDING), dtype=np.float32)
    mask = np.nan_to_num(filled.reshape(pixels, pixels), nan=1.0)

    out = np.ones((pixels, pixels, 4), dtype=np.float32)
    out[..., :3] = mask[..., None]
    # The file first: an image of that name is replaced only once it is written.
    path = None if filepath is None else write_png(bpy.path.abspath(filepath), mask, bit_depth=8)
    image = data_image(name, pixels, pixels)
    image.pixels.foreach_set(cast(Sequence[float], cast(object, out.ravel())))
    image.update()
    if path is not None:
        image.source = 'FILE'
        image.filepath = str(path)  # frees the buffer: it loads from the file
    else:
        _ = keep(image)  # saved with the blend file
    image["agent_hair_shadow"] = {"uv_map": layer, "light": toward.tolist(), "softness": blur, "overlap": overlap}
    return image
