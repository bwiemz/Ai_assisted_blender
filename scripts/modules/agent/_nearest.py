# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""The nearest points of a surface to many points at once (``mathutils``' BVH trees are asked one at a time)."""

from __future__ import annotations

__all__ = ("Nearest", "Surface", "barycentric")

import math
from dataclasses import dataclass

import _agent
import bpy
import numpy as np
import numpy.typing as npt

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class Nearest:
    """For each point: the ``triangle`` its nearest surface point is on (-1 for none), that point's
    ``location`` (the point itself for none) and its ``distance`` (infinite for none)."""

    triangle: Ints
    location: Floats
    distance: Floats


class Surface:
    """Triangles (corner indices into ``positions``, n x 3) to ask for the points nearest others."""

    def __init__(self, positions: npt.NDArray[np.floating], triangles: npt.NDArray[np.integer],
                 faces: Ints | None = None) -> None:
        self.positions: Floats = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
        self.triangles: Ints = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
        #: The mesh face each triangle is of (the triangle itself without a mesh).
        self.faces: Ints = np.arange(len(self.triangles)) if faces is None else faces
        self._tree: object = _agent.surface_tree(self.positions.astype(np.float32).ravel(),
                                                 self.triangles.astype(np.int32).ravel())

    @classmethod
    def of(cls, mesh: bpy.types.Mesh, positions: npt.NDArray[np.floating] | None = None) -> Surface:
        """``mesh``'s surface, its vertices at ``positions`` when given (another space, a shape key)."""
        mesh.calc_loop_triangles()
        count = len(mesh.loop_triangles)
        triangles, faces = np.empty(count * 3, dtype=np.int32), np.empty(count, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", triangles)
        mesh.loop_triangles.foreach_get("polygon_index", faces)
        if positions is None:
            positions = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
            mesh.vertices.foreach_get("co", positions)
        return cls(positions, triangles, faces.astype(np.int64))

    @classmethod
    def evaluated(cls, obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph) -> Surface | None:
        """``obj``'s surface with its modifiers, in its own space; None when it has no faces."""
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            return cls.of(mesh) if mesh is not None and len(mesh.polygons) else None
        finally:
            evaluated.to_mesh_clear()

    def nearest(self, points: npt.NDArray[np.floating], *, reach: float = math.inf,
                ways: npt.NDArray[np.floating] | None = None) -> Nearest:
        """The surface's nearest point to each of ``points`` (n x 3) nearer than ``reach``; with
        ``ways`` (n x 3), only on triangles whose normal does not point against the point's way."""
        triangle, location, distance = _agent.surface_nearest(
            self._tree, np.ascontiguousarray(points, dtype=np.float32).ravel(), reach=reach,
            ways=None if ways is None else np.ascontiguousarray(ways, dtype=np.float32).ravel())
        return Nearest(np.frombuffer(triangle, dtype=np.int32).astype(np.int64),
                       np.frombuffer(location, dtype=np.float32).reshape(-1, 3).astype(np.float64),
                       np.frombuffer(distance, dtype=np.float32).astype(np.float64))

    def cast(self, origins: npt.NDArray[np.floating], directions: npt.NDArray[np.floating], *,
             reach: float = math.inf) -> tuple[Ints, Floats]:
        """The first triangle each ray (n x 3 each) hits, from either side, nearer than ``reach``
        (-1 for none), and how far along the ray it is (infinite for none)."""
        triangle, distance = _agent.surface_cast(
            self._tree, np.ascontiguousarray(origins, dtype=np.float32).ravel(),
            np.ascontiguousarray(directions, dtype=np.float32).ravel(), reach=reach)
        return (np.frombuffer(triangle, dtype=np.int32).astype(np.int64),
                np.frombuffer(distance, dtype=np.float32).astype(np.float64))

    def normals(self, triangle: Ints) -> Floats:
        """The unit normals of the triangles with these indices (zero for one without area)."""
        a, b, c = (self.positions[self.triangles[triangle, k]] for k in range(3))
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal, axis=1, keepdims=True)
        return np.divide(normal, length, out=np.zeros_like(normal), where=length > 0.0)

    def weights(self, hits: Nearest) -> tuple[Ints, Floats]:
        """The vertices of the triangle each hit is on (n x 3) and their weights there (n x 3)."""
        corners = self.triangles[hits.triangle]
        a, b, c = (self.positions[corners[:, k]] for k in range(3))
        return corners, barycentric(hits.location, a, b, c)


def barycentric(point: Floats, a: Floats, b: Floats, c: Floats) -> Floats:
    """
    The weights of the triangles' corners at ``point`` (all n x 3): 0 to 1, summing to 1. On a
    triangle without area all of it goes to ``a``.
    """
    v0, v1, v2 = b - a, c - a, point - a
    d00, d01, d11 = (np.einsum("ij,ij->i", u, v) for u, v in ((v0, v0), (v0, v1), (v1, v1)))
    d20, d21 = np.einsum("ij,ij->i", v2, v0), np.einsum("ij,ij->i", v2, v1)
    area = d00 * d11 - d01 * d01
    flat = area <= 1e-12 * d00 * d11
    area = np.where(flat, 1.0, area)
    v, w = np.where(flat, 0.0, (d11 * d20 - d01 * d21) / area), np.where(flat, 0.0, (d00 * d21 - d01 * d20) / area)
    weights = np.clip(np.stack((1.0 - v - w, v, w), axis=1), 0.0, 1.0)
    return weights / weights.sum(axis=1, keepdims=True)
