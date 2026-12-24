# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Per-vertex measures of a mesh's shape, for the polish operators and their masks. Each reads the
mesh's own data in mesh space (the basis shape key's positions, on a mesh with keys) and returns
one value per vertex:

- :func:`curvature`: mean curvature (1/m), from the cotangent Laplacian; positive where the
  surface is convex (a sphere of radius r: 1/r), 0 on the mesh's open boundary;
- :func:`cavity`: signed concavity, -1 to 1: the mean sine of the angle at which the vertex's
  neighbours rise above its tangent plane (positive in a recess, negative on a ridge);
- :func:`ao`: ambient occlusion, 0 to 1 (1 open): the share of cosine-weighted rays over the
  vertex's normal that leave the mesh;
- :func:`dihedral`: the sharpest bend, in degrees, between the two faces of any edge at the
  vertex (0 where the surface is flat).

The ``mean_curvature``, ``concavity`` and ``bends`` functions compute the same from arrays, so an
operator can measure positions it has not written yet.
"""

from __future__ import annotations

__all__ = ("ao", "bends", "cavity", "concavity", "curvature", "dihedral", "mean_curvature", "positions",
           "vertex_normals")

from typing import Any

import bpy
import numpy as np
import numpy.typing as npt

from .._nearest import Surface
from .._numbers import shown, whole

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]

_RAYS = 1 << 20  # ambient occlusion casts at most about this many rays at a time


def _mesh(obj: object) -> bpy.types.Mesh:
    if not isinstance(obj, bpy.types.Object) or not isinstance(obj.data, bpy.types.Mesh):
        raise TypeError(f"obj must be a mesh object, not {shown(obj)}")
    return obj.data


def _ints(collection: Any, prop: str, count: int, width: int = 1) -> Ints:
    found = np.zeros(count * width, dtype=np.int32)
    collection.foreach_get(prop, found)
    return found.astype(np.int64).reshape(-1, width) if width > 1 else found.astype(np.int64)


def positions(mesh: bpy.types.Mesh) -> Floats:
    """Every vertex's position (the basis shape key's, when the mesh has keys: it is what is drawn from)."""
    co = np.zeros(len(mesh.vertices) * 3, dtype=np.float32)
    keys = mesh.shape_keys
    (keys.reference_key.data if keys is not None else mesh.vertices).foreach_get("co", co)
    return co.reshape(-1, 3).astype(np.float64)


def _triangles(mesh: bpy.types.Mesh) -> Ints:
    mesh.calc_loop_triangles()
    return _ints(mesh.loop_triangles, "vertices", len(mesh.loop_triangles), 3)


def vertex_normals(co: Floats, tris: Ints) -> Floats:
    """Each vertex's normal: its triangles' normals weighted by area (zero for a vertex without one)."""
    a, b, c = (co[tris[:, i]] for i in range(3))
    face = np.cross(b - a, c - a)
    found = np.zeros_like(co)
    for i in range(3):
        np.add.at(found, tris[:, i], face)
    length = np.linalg.norm(found, axis=1)
    return found / np.where(length > 0.0, length, 1.0)[:, None]


def _open_vertices(count: int, tris: Ints) -> npt.NDArray[np.bool_]:
    """The vertices on an edge only one triangle uses: the mesh's open boundary."""
    pairs = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    unique, uses = np.unique(pairs, axis=0, return_counts=True)
    found = np.zeros(count, dtype=np.bool_)
    found[unique[uses == 1].ravel()] = True
    return found


def mean_curvature(co: Floats, tris: Ints) -> Floats:
    """
    Mean curvature at each vertex of the triangles ``tris`` over positions ``co``: the cotangent
    Laplacian over a third of each triangle's area, along the vertex normal (convex positive; 0
    on the open boundary and at a vertex without area).
    """
    double = np.linalg.norm(np.cross(co[tris[:, 1]] - co[tris[:, 0]], co[tris[:, 2]] - co[tris[:, 0]]), axis=1)
    usable = double > 1e-30
    laplace = np.zeros_like(co)
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        at, left, right = tris[:, i], tris[:, j], tris[:, k]
        e1, e2 = co[left] - co[at], co[right] - co[at]
        cot = np.where(usable, np.einsum("ij,ij->i", e1, e2) / np.where(usable, double, 1.0), 0.0)
        across = 0.5 * cot[:, None] * (co[right] - co[left])  # the angle at ``at`` weighs the edge facing it
        np.add.at(laplace, left, across)
        np.add.at(laplace, right, -across)
    area = np.zeros(len(co))
    for i in range(3):
        np.add.at(area, tris[:, i], double / 6.0)
    laplace /= np.where(area > 0.0, area, np.inf)[:, None]
    found = -0.5 * np.einsum("ij,ij->i", laplace, vertex_normals(co, tris))
    found[_open_vertices(len(co), tris)] = 0.0
    return found


def concavity(co: Floats, edges: Ints, normals: Floats) -> Floats:
    """
    Signed concavity at each vertex: the mean, over its edges, of the sine of the angle the edge
    rises above the vertex's tangent plane (positive in a recess; 0 without edges).
    """
    first, second = edges[:, 0], edges[:, 1]
    along = co[second] - co[first]
    length = np.linalg.norm(along, axis=1)
    unit = along / np.where(length > 0.0, length, 1.0)[:, None]
    total = np.zeros(len(co))
    np.add.at(total, first, np.einsum("ij,ij->i", normals[first], unit))
    np.add.at(total, second, -np.einsum("ij,ij->i", normals[second], unit))
    count = np.bincount(edges.ravel(), minlength=len(co)).astype(np.float64)
    return np.clip(total / np.maximum(count, 1.0), -1.0, 1.0)


def bends(co: Floats, face_sizes: Ints, corner_verts: Ints, corner_edges: Ints, edge_count: int) -> Floats:
    """
    Each vertex's sharpest bend, in degrees: the angle between the normals of the two faces of
    any of its edges (an edge with one face, or more than two, or with a face of no area, which
    has no normal, does not count).
    """
    faces = np.repeat(np.arange(len(face_sizes), dtype=np.int64), face_sizes)
    starts = np.r_[0, np.cumsum(face_sizes)[:-1]]
    following = np.arange(len(corner_verts), dtype=np.int64) + 1
    ends = starts + face_sizes
    following[ends - 1] = starts  # each face's last corner is followed by its first
    newell = np.zeros((len(face_sizes), 3))
    np.add.at(newell, faces, np.cross(co[corner_verts], co[corner_verts[following]]))
    length = np.linalg.norm(newell, axis=1)
    normal = newell / np.where(length > 0.0, length, 1.0)[:, None]
    order = np.argsort(corner_edges, kind="stable")
    edges, by_edge = corner_edges[order], faces[order]
    first = np.flatnonzero(np.r_[True, edges[1:] != edges[:-1]])
    uses = np.diff(np.r_[first, len(edges)])
    two = first[uses == 2]
    two = two[(length[by_edge[two]] > 0.0) & (length[by_edge[two + 1]] > 0.0)]
    cosine = np.clip(np.einsum("ij,ij->i", normal[by_edge[two]], normal[by_edge[two + 1]]), -1.0, 1.0)
    edge_bend = np.zeros(edge_count)
    edge_bend[edges[two]] = np.degrees(np.arccos(cosine))
    found = np.zeros(len(co))
    corner_bend = edge_bend[corner_edges]
    np.maximum.at(found, corner_verts, corner_bend)
    np.maximum.at(found, corner_verts[following], corner_bend)  # a corner's edge runs to the next corner's vertex
    return found


def curvature(obj: bpy.types.Object) -> Floats:
    """
    Mean curvature (1/m, mesh space) at each vertex of mesh object ``obj``: convex positive (a
    sphere of radius r: 1/r), 0 on the open boundary.
    """
    mesh = _mesh(obj)
    return mean_curvature(positions(mesh), _triangles(mesh))


def cavity(obj: bpy.types.Object) -> Floats:
    """Signed concavity, -1 to 1, at each vertex of mesh object ``obj`` (positive in a recess)."""
    mesh = _mesh(obj)
    co = positions(mesh)
    edges = _ints(mesh.edges, "vertices", len(mesh.edges), 2)
    return concavity(co, edges, vertex_normals(co, _triangles(mesh)))


def dihedral(obj: bpy.types.Object) -> Floats:
    """The sharpest bend, in degrees, between the faces of any edge at each vertex of mesh object ``obj``."""
    mesh = _mesh(obj)
    return bends(positions(mesh), _ints(mesh.polygons, "loop_total", len(mesh.polygons)),
                 _ints(mesh.loops, "vertex_index", len(mesh.loops)), _ints(mesh.loops, "edge_index", len(mesh.loops)),
                 len(mesh.edges))


def ao(obj: bpy.types.Object, samples: int = 32, seed: int = 0,
       vertices: npt.NDArray[np.bool_] | None = None) -> Floats:
    """
    Ambient occlusion, 0 to 1 (1: nothing in the way), at each vertex of mesh object ``obj``:
    the share of ``samples`` cosine-weighted rays over the vertex's normal that leave the mesh,
    reaching as far as its bounding box's diagonal. The same rays for the same ``seed``. A vertex
    without a normal reads 1.

    :param vertices: Measure only these (a mask over the vertices; the rest read 1), the whole
        mesh still in the way.
    :raises ValueError: For ``samples`` outside 1-1024, a negative ``seed`` or a ``vertices`` mask
        of the wrong length.
    """
    mesh = _mesh(obj)
    count = whole(samples, "samples", low=1, high=1024)
    seeded = whole(seed, "seed", low=0)
    co = positions(mesh)
    if vertices is not None and np.shape(vertices) != (len(co),):
        raise ValueError(f"vertices must be a mask of the {len(co)} vertices, not of shape {np.shape(vertices)}")
    tris = _triangles(mesh)
    found = np.ones(len(co))
    if not len(co) or not len(tris):
        return found
    normals = vertex_normals(co, tris)
    reach = float(np.linalg.norm(np.ptp(co, axis=0)))
    if reach <= 0.0:
        return found
    rng = np.random.default_rng(seeded)
    first, second = rng.random(count), rng.random(count)
    radius, turn = np.sqrt(first), 2.0 * np.pi * second
    local = np.stack([radius * np.cos(turn), radius * np.sin(turn), np.sqrt(1.0 - first)], axis=1)
    helper = np.where(np.abs(normals[:, [0]]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    tangent = np.cross(normals, helper)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1), 1e-30)[:, None]
    bitangent = np.cross(normals, tangent)
    surface = Surface(co, tris)
    nudge = 1e-5 * reach
    measured = np.linalg.norm(normals, axis=1) > 0.0
    if vertices is not None:
        measured &= np.asarray(vertices, dtype=np.bool_)
    chosen = np.flatnonzero(measured)
    step = max(1, _RAYS // count)
    for at in range(0, len(chosen), step):  # so many rays at a time: they take memory
        some = chosen[at:at + step]
        rays = local @ np.stack([tangent[some], bitangent[some], normals[some]], axis=1)  # vertex, ray, xyz
        starts = np.repeat(co[some] + nudge * normals[some], count, axis=0)
        hit = surface.cast(starts, rays.reshape(-1, 3), reach=reach)[0] >= 0
        found[some] = 1.0 - hit.reshape(-1, count).mean(axis=1)
    return found
