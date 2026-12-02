# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Secondary chains for hair, cloth strips and tails: bone chains along curves
(``chains_from_curves``) or along the islands of a hair-card mesh, skinned to them
(``chains_from_strips``).
"""

from __future__ import annotations

import heapq
import itertools
from collections.abc import Sequence

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector, geometry

from ..skin import attach
from .builder import add_chain

__all__ = ("chains_from_curves", "chains_from_strips")

Array = npt.NDArray[np.float64]


def _armature(obj: bpy.types.Object) -> bpy.types.Armature:
    if not isinstance(obj.data, bpy.types.Armature):
        raise TypeError(f"{obj.name!r} is not an armature object (type {obj.type})")
    return obj.data


def _curve_polylines(obj: bpy.types.Object) -> list[list[Vector]]:
    """World-space polylines, root first: one per spline (legacy curves: Bezier segments
    sampled at the spline's resolution, NURBS by their control points) or per hair curve."""
    m = obj.matrix_world
    lines: list[list[Vector]] = []
    data = obj.data
    if isinstance(data, bpy.types.Curves):
        position = data.attributes.get("position")
        assert isinstance(position, bpy.types.FloatVectorAttribute)
        co = np.zeros(len(position.data) * 3)
        position.data.foreach_get("vector", co)
        co = co.reshape(-1, 3)
        for curve in data.curves:
            start = curve.first_point_index
            lines.append([m @ Vector(p) for p in co[start:start + curve.points_length].tolist()])
    elif isinstance(data, bpy.types.Curve):
        for spline in data.splines:
            if spline.type == 'BEZIER':
                knots = list(spline.bezier_points)
                line: list[Vector] = [knots[0].co.copy()] if knots else []
                for a, b in itertools.pairwise(knots):
                    line += geometry.interpolate_bezier(a.co, a.handle_right, b.handle_left, b.co,
                                                        spline.resolution_u + 1)[1:]
                lines.append([m @ p for p in line])
            else:
                lines.append([m @ p.co.xyz for p in spline.points])
    else:
        raise TypeError(f"{obj.name!r} is not a curve or hair curves object (type {obj.type})")
    return lines


def _check_names(armature_obj: bpy.types.Object, prefix: str, chains: int, bones_per_chain: int) -> list[str]:
    data = _armature(armature_obj)
    if bones_per_chain < 1:
        raise ValueError(f"bones_per_chain must be at least 1, not {bones_per_chain}")
    prefixes = [f"{prefix}_{k + 1:02d}" for k in range(chains)]
    longest = f"{prefixes[-1]}_{bones_per_chain:02d}" if prefixes else ""
    if len(longest.encode()) > 63:
        raise ValueError(f"bone names such as {longest!r} would be longer than 63 bytes: use a shorter prefix")
    taken = [f"{p}_{i + 1:02d}" for p in prefixes for i in range(bones_per_chain)
             if f"{p}_{i + 1:02d}" in data.bones]
    if taken:
        raise ValueError(f"bones already exist: {', '.join(taken)}")
    return prefixes


def chains_from_curves(
    armature_obj: bpy.types.Object,
    curves: Sequence[bpy.types.Object],
    parent: str,
    *,
    bones_per_chain: int = 5,
    prefix: str = "hair",
) -> list[list[str]]:
    """
    A bone chain along each spline of legacy curve objects, or each curve of hair (``Curves``)
    objects: bones ``<prefix>_<chain>_<bone>``, evenly spaced, from the curve's first point.

    :return: The chains' bone names, root first.
    :raises TypeError: For a non-armature, or objects that are not curves.
    :raises ValueError: For an unknown parent, ``bones_per_chain`` < 1, a curve of fewer than
        two distinct points, or names already in use. Nothing is added then.
    """
    _armature(armature_obj)
    lines = [line for obj in curves for line in _curve_polylines(obj)]
    for line in lines:
        if len(line) < 2 or sum((b - a).length for a, b in itertools.pairwise(line)) < 1e-6:
            raise ValueError("every curve needs at least two distinct points")
    if parent not in _armature(armature_obj).bones:
        raise ValueError(f"{armature_obj.name!r} has no bone {parent!r}")
    prefixes = _check_names(armature_obj, prefix, len(lines), bones_per_chain)
    clean = [[p for i, p in enumerate(line) if i == 0 or (p - line[i - 1]).length > 1e-6] for line in lines]
    return [add_chain(armature_obj, name, line, parent, segments=bones_per_chain)
            for name, line in zip(prefixes, clean, strict=True)]


def _islands(count: int, edges: npt.NDArray[np.int32]) -> list[npt.NDArray[np.int64]]:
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
    labels = np.array([find(v) for v in range(count)])
    return [np.flatnonzero(labels == label) for label in np.unique(labels)]


def _geodesic(source: int, co: Array, neighbours: dict[int, list[int]]) -> dict[int, float]:
    dist = {source: 0.0}
    heap = [(0.0, source)]
    while heap:
        d, v = heapq.heappop(heap)
        if d > dist[v]:
            continue
        for n in neighbours[v]:
            nd = d + float(np.linalg.norm(co[n] - co[v]))
            if nd < dist.get(n, np.inf):
                dist[n] = nd
                heapq.heappush(heap, (nd, n))
    return dist


def chains_from_strips(
    armature_obj: bpy.types.Object,
    mesh_obj: bpy.types.Object,
    parent: str,
    *,
    root_hint: Vector | Sequence[float],
    bones_per_chain: int = 5,
    prefix: str = "hair",
    island_min_verts: int = 8,
) -> list[list[str]]:
    """
    A bone chain along each island of a hair-card (or ribbon) mesh, skinned to it.

    Each island's root is its vertex nearest ``root_hint`` (world space); vertices are
    parametrized by their distance from it along the mesh's edges, and the chain runs through
    the centroids of equal steps of that parameter. Island vertices are weighted to the chain
    alone, linearly between neighbouring bones' midpoints by their parameter.

    :param island_min_verts: Smaller islands are left alone.
    :return: The chains' bone names, root first, in island order.
    :raises TypeError: For a non-armature or non-mesh.
    :raises ValueError: For an unknown parent, ``bones_per_chain`` < 1, no island large enough,
        or names already in use. Nothing is added then.
    """
    data = _armature(armature_obj)
    if not isinstance(mesh_obj.data, bpy.types.Mesh):
        raise TypeError(f"{mesh_obj.name!r} is not a mesh object (type {mesh_obj.type})")
    mesh = mesh_obj.data
    if parent not in data.bones:
        raise ValueError(f"{armature_obj.name!r} has no bone {parent!r}")
    hint = np.array(root_hint.to_tuple() if isinstance(root_hint, Vector) else tuple(root_hint), dtype=np.float64)
    count = len(mesh.vertices)
    local = np.zeros(count * 3)
    mesh.vertices.foreach_get("co", local)
    m = np.array(mesh_obj.matrix_world)
    co = local.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
    edges = np.zeros(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)
    islands = [i for i in _islands(count, edges) if len(i) >= island_min_verts]
    if not islands:
        raise ValueError(f"{mesh_obj.name!r} has no island of at least {island_min_verts} vertices")
    prefixes = _check_names(armature_obj, prefix, len(islands), bones_per_chain)

    neighbours: dict[int, list[int]] = {v: [] for v in range(count)}
    for a, b in edges.tolist():
        neighbours[a].append(b)
        neighbours[b].append(a)
    plans: list[tuple[npt.NDArray[np.int64], Array, list[Vector]]] = []
    steps = max(2 * bones_per_chain, 4)
    for island in islands:
        root = int(island[np.argmin(np.linalg.norm(co[island] - hint, axis=1))])
        dist = _geodesic(root, co, neighbours)
        d = np.array([dist[int(v)] for v in island])
        if d.max() <= 1e-9:
            raise ValueError(f"an island of {mesh_obj.name!r} has no length")
        t = d / d.max()
        points: list[Vector] = []
        for j in range(steps + 1):
            window = np.abs(t - j / steps) <= 0.5 / steps
            if window.any():
                points.append(Vector(co[island[window]].mean(axis=0).tolist()))
        points = [p for i, p in enumerate(points) if i == 0 or (p - points[i - 1]).length > 1e-6]
        if len(points) < 2:
            raise ValueError(f"an island of {mesh_obj.name!r} is too short for a chain")
        plans.append((island, t, points))

    chains = [add_chain(armature_obj, name, points, parent, segments=bones_per_chain)
              for name, (_island, _t, points) in zip(prefixes, plans, strict=True)]
    deform = {b.name for b in data.bones if b.use_deform}
    others = [g for g in mesh_obj.vertex_groups if g.name in deform]
    for chain, (island, t, _points) in zip(chains, plans, strict=True):
        members = island.tolist()
        for group in others:
            group.remove(members)
        groups = [mesh_obj.vertex_groups.get(b) or mesh_obj.vertex_groups.new(name=b) for b in chain]
        # Hat functions centred on the bones' midpoints along the chain.
        s = np.clip(t * bones_per_chain - 0.5, 0.0, bones_per_chain - 1.0)
        lower = np.minimum(np.floor(s).astype(int), bones_per_chain - 1)
        frac = s - lower
        for v, k, f in zip(members, lower.tolist(), frac.tolist(), strict=True):
            groups[k].add([v], 1.0 - f, 'REPLACE')
            if f > 0.0:
                groups[k + 1].add([v], f, 'REPLACE')
    attach(mesh_obj, armature_obj)
    return chains
