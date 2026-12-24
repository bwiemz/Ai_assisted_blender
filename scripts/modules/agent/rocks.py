# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Faceted rocks, as stylized games draw them: a rounded hull of seeded points chiselled by planar
cuts into a few broad facets, shaded with soft normals (so cel shading reads the rock's mass, not
every facet) and box-mapped UVs for tiling rock textures.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import bmesh
import bpy
import numpy as np
import numpy.typing as npt

from ._numbers import number, shown, whole
from .normals import from_proxy
from .parts import check_name, stamp

__all__ = (
    "KINDS",
    "RECORD",
    "rock",
)

#: Rock kinds ``rock`` makes.
KINDS: tuple[str, ...] = ("BOULDER", "CLIFF", "SLAB")
#: The object record ``rock`` leaves: {"kind", "size", "facets", "chisel", "seed"}.
RECORD = "agent_rock"
_POINTS = 96  # points on the hull before the cuts
_SHARE = (0.5, 1.0)  # each cut's depth, as a share of chisel x the radius that way
_REACH = 1.1  # a cut reaches this share of the angle to the nearest other cut: just past it, so facets meet

Floats = npt.NDArray[np.float64]

#: The largest size each way (metres): far below where the mesh's 32-bit floats overflow.
_LARGEST = 10_000.0


def _kind(value: object) -> str:
    if not isinstance(value, str) or value.upper() not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}, not {shown(value)}")
    return value.upper()


def _size(value: object) -> Floats:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence) or len(value) != 3:
        raise ValueError(f"size must be 3 positive numbers (x, y, z metres), not {shown(value)}")
    return np.array([number(v, "size", low=0.0, above=True, high=_LARGEST) for v in value], dtype=np.float64)


def _name(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"name must be a non-empty string, not {shown(value)}")
    return value


def _fibonacci(count: int, z_low: float, z_high: float, turn: float) -> Floats:
    """``count`` directions spread evenly over the band of the unit sphere from z_low to z_high."""
    if count <= 0:
        return np.zeros((0, 3))
    z = z_high - (np.arange(count) + 0.5) / count * (z_high - z_low)
    angle = turn + np.arange(count) * math.pi * (3.0 - math.sqrt(5.0))
    ring = np.sqrt(np.maximum(1.0 - z * z, 0.0))
    return np.column_stack((ring * np.cos(angle), ring * np.sin(angle), z))


def _unit(vectors: Floats) -> Floats:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def _directions(kind: str, facets: int, rng: np.random.Generator) -> Floats:
    """The cuts' outward normals on the unit sphere the rock is cut from: a flat base for every
    kind, a top for cliffs and slabs, the rest spread evenly over a band round the sides (all
    round a boulder) and jittered. Stretched to the rock's size, a band's normals turn toward the
    rock's long axes: a tall cliff's become steep walls, a thin slab's its edges."""
    fixed = [np.array((0.0, 0.0, -1.0))]
    if kind != "BOULDER":
        tilt = math.radians(15.0 if kind == "CLIFF" else 6.0) * rng.random()
        heading = 2.0 * math.pi * rng.random()
        fixed.append(np.array((math.sin(tilt) * math.cos(heading), math.sin(tilt) * math.sin(heading),
                               math.cos(tilt))))
    band = {"BOULDER": (0.95, -0.6), "CLIFF": (0.75, -0.3), "SLAB": (0.6, -0.6)}[kind]
    sides = _fibonacci(facets - len(fixed), band[0], band[1], 2.0 * math.pi * rng.random())
    sides = _unit(sides + rng.normal(0.0, 0.05, sides.shape))
    return np.vstack((np.array(fixed), sides))


def _hull(points: Floats) -> bmesh.types.BMesh:
    """A new bmesh holding the convex hull of ``points`` (and nothing inside it)."""
    bm = bmesh.new()
    for point in points:
        _ = bm.verts.new(point.tolist())
    made = bmesh.ops.convex_hull(bm, input=list(bm.verts))
    unused = [v for v in (*made["geom_interior"], *made["geom_unused"]) if isinstance(v, bmesh.types.BMVert)]
    bmesh.ops.delete(bm, geom=list({v: None for v in unused}), context='VERTS')
    return bm


def _coordinates(bm: bmesh.types.BMesh) -> Floats:
    return np.array([v.co[:] for v in bm.verts], dtype=np.float64)


def _shape(kind: str, facets: int, chisel: float, seed: int) -> bmesh.types.BMesh:
    """The rock cut from a unit sphere (``_fit`` stretches it to its size; planes stay planes):
    the hull of jittered points on it, then each cut, then coplanar faces dissolved into facets.
    A cliff's lower half is a cylinder instead, so its walls run straight down to a wide base."""
    rng = np.random.default_rng(seed)
    points = _fibonacci(_POINTS, 1.0, -1.0, 2.0 * math.pi * rng.random())
    if kind == "CLIFF":
        lower = points[:, 2] < 0.0
        points[lower, :2] /= np.maximum(np.linalg.norm(points[lower, :2], axis=1, keepdims=True), 1e-9)
    points *= rng.uniform(0.82, 1.0, (_POINTS, 1))
    bm = _hull(points)
    directions = _directions(kind, facets, rng)
    # A cut d deep into a unit sphere leaves a facet acos(1 - d) wide (half angle): no deeper
    # than lets the nearest other cut keep a facet of its own.
    cosines = directions @ directions.T
    np.fill_diagonal(cosines, -1.0)
    nearest = np.arccos(np.clip(cosines.max(axis=1), -1.0, 1.0))
    shares = rng.uniform(*_SHARE, len(directions))
    for normal, apart, share in zip(directions, nearest, shares, strict=True):
        support = float((_coordinates(bm) @ normal).max())
        depth = min(chisel * float(share), 1.0 - math.cos(_REACH * float(apart)))
        if depth <= 0.0:
            continue
        _ = bmesh.ops.bisect_plane(bm, geom=[*bm.verts, *bm.edges, *bm.faces], dist=1e-7,
                                   plane_co=(normal * (support - depth)).tolist(), plane_no=normal.tolist(),
                                   clear_outer=True)
        kept = _coordinates(bm)
        bm.free()
        bm = _hull(kept)
    _ = bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-6)
    _ = bmesh.ops.dissolve_limit(bm, angle_limit=math.radians(0.5), verts=list(bm.verts), edges=list(bm.edges))
    return bm


def _fit(bm: bmesh.types.BMesh, size: Floats) -> None:
    """Scale ``bm`` to exactly ``size`` (planes stay planes), centred on x and y, its base at z 0."""
    co = _coordinates(bm)
    low, high = co.min(axis=0), co.max(axis=0)
    scale = size / np.maximum(high - low, 1e-12)
    offset = np.array((0.5 * (low[0] + high[0]), 0.5 * (low[1] + high[1]), low[2]))
    for vert in bm.verts:
        vert.co = ((np.array(vert.co[:]) - offset) * scale).tolist()
    bm.normal_update()


def _box_uvs(bm: bmesh.types.BMesh) -> None:
    """Each face mapped from the side of a box it faces most (metres, z up on the sides)."""
    layer = bm.loops.layers.uv.new("UVMap")
    for face in bm.faces:
        n = face.normal
        axis = max(range(3), key=lambda i: abs(n[i]))
        for loop in face.loops:
            x, y, z = loop.vert.co
            if axis == 0:
                loop[layer].uv = (y if n.x > 0.0 else -y, z)
            elif axis == 1:
                loop[layer].uv = (-x if n.y > 0.0 else x, z)
            else:
                loop[layer].uv = (x, y if n.z > 0.0 else -y)


def rock(kind: str = "BOULDER", *, size: Sequence[float] = (1.0, 1.0, 0.8), facets: int = 24, chisel: float = 0.3,
         seed: int = 0, name: str = "Rock", part: str = "rock") -> bpy.types.Object:
    """
    A faceted rock: the convex hull of seeded points on a sphere, cut ``facets`` times by planes
    (``bmesh.ops.bisect_plane``, the outer side cleared), each as deep as ``chisel`` times the
    radius times a random share (0.5 to 1) but no deeper than leaves the nearest other cut a
    facet of its own (so the rock has about ``facets`` facets: many make shallow cuts), then
    stretched to exactly ``size`` (an ellipsoid's rock: planes stay planes). Every kind has a flat base; ``BOULDER`` spreads the other cuts all
    round (a rounded block); ``CLIFF`` makes them steep walls running straight down to a wide base
    under a chamfered, tilted top (a pillar of a cliff face); ``SLAB`` steep sides under a nearly
    level top (a ledge, a stepping stone).

    Shading: soft custom normals from the ellipsoid (``normals.from_proxy("ELLIPSOID")``), so a
    cel shader's shadow follows the rock's mass while the silhouette keeps its facets. UVs
    (``UVMap``): each face mapped from the side of a box it faces most, in metres, for tiling
    textures.

    :param kind: ``BOULDER``, ``CLIFF`` or ``SLAB``.
    :param size: The rock's bounding box in metres (x, y, z), each over 0 and at most 10 km.
    :param facets: Planar cuts, 4 to 256 (later cuts can take earlier facets away).
    :param chisel: 0 (the hull alone) to 1 (deep cuts).
    :param seed: Random seed, 0 or more; the same seed makes the same rock.
    :param name: The object's and mesh's name; Blender adds ``.001`` and so on when taken.
    :param part: The part (``agent.parts``) every face is in.
    :return: A new mesh object in the active collection, its origin at the middle of its base,
        with ``obj["agent_rock"]`` = {"kind", "size", "facets", "chisel", "seed"}.
    :raises TypeError: For a size, ``facets``, ``chisel`` or ``seed`` that is not a number.
    :raises ValueError: For an unknown kind, a size that is not 3 positive numbers up to 10 km,
        ``facets``, ``chisel`` or ``seed`` out of range, an empty name, or a part name that is not
        one. Nothing is made then, nor when making the mesh fails.
    """
    shape = _kind(kind)
    extent = _size(size)
    cuts = whole(facets, "facets", low=4, high=256)
    depth = number(chisel, "chisel", low=0.0, high=1.0)
    start = whole(seed, "seed", low=0)
    label = _name(name)
    own_part = check_name(part)
    bm = _shape(shape, cuts, depth, start)
    made: bpy.types.Mesh | None = None
    try:
        _fit(bm, extent)
        _box_uvs(bm)
        made = bpy.data.meshes.new(label)
        bm.to_mesh(made)
    except BaseException:
        if made is not None:
            bpy.data.meshes.remove(made)
        raise
    finally:
        bm.free()
    assert made is not None  # the try made it or raised
    mesh = made
    obj: bpy.types.Object | None = None
    try:
        mesh.shade_smooth()
        obj = bpy.data.objects.new(label, mesh)
        bpy.context.collection.objects.link(obj)
        _ = from_proxy(obj, "ELLIPSOID", center=(0.0, 0.0, float(extent[2]) / 2.0),
                               radii=tuple(float(v) for v in extent / 2.0))
        obj[RECORD] = {"kind": shape, "size": [float(v) for v in extent], "facets": cuts, "chisel": depth,
                       "seed": start}
        _ = stamp(obj, own_part)
    except BaseException:
        if obj is not None:
            bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)
        raise
    return obj
