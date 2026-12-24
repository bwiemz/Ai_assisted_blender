# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The shape operators, registered in ``agent.polish.OPERATORS`` on import. Each moves only the
part's own vertices (those no other part's face uses), in mesh space; ``s`` is the part's size,
the largest side of its bounding box, and Z is up.

- ``adjust_proportion_lattice``: a 3x3x3 lattice on the part's bounds, deformed and applied (a
  trivariate quadratic Bezier, so an undeformed lattice changes nothing): ``scale_x``,
  ``scale_y``, ``scale_z`` about its centre; ``taper`` narrows it towards its top; ``bulge``
  widens (or narrows) its middle;
- ``part_translate``: moved by ``dx``, ``dy``, ``dz`` (fractions of ``s``);
- ``part_rotate``: turned by ``rx``, ``ry``, ``rz`` degrees (XYZ order) about its centroid;
- ``part_scale``: scaled by ``factor`` about its centroid, along ``axis`` or ``ALL``;
- ``smooth_lumps``: ``iterations`` of Taubin smoothing along the normals only (tangential
  positions kept, so it neither slides nor shrinks the part), at ``strength``, moving only the
  vertices whose curvature, over the part's 98th percentile, is at most ``curvature_max``;
- ``sharpen_creases``: the part's flat sides are fitted as planes; each vertex between two sides
  bent at least ``angle`` apart goes back onto its nearer side, or onto the sides' crease when
  about as near to both, where the edges are marked sharp and creased ``crease``; the ring next
  to a crease then slides ``pull`` of the way towards it;
- ``inflate``: moved along its normals by ``amount`` (a fraction of ``s``);
- ``relax_topology``: ``iterations`` of tangential relaxing, each vertex put back onto the
  part's surface as it was (its nearest point);
- ``symmetrize_part``: the ``side`` half of the part copied onto the other, mirrored across
  the mesh's ``axis`` = 0 plane, for each vertex whose mirrored partner lies within
  ``tolerance`` (m); vertices within it of the plane go onto it.
"""

from __future__ import annotations

__all__ = ()

import math
from collections.abc import Mapping
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Euler, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from ._core import Operator, Param, Region, register
from ._masks import mean_curvature

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]

#: Taubin's two steps: shrink by lambda, then grow by mu (a low-pass filter without shrinkage).
_TAUBIN = (0.5, -0.53)
#: How far each relaxing pass moves a vertex towards its neighbours' mean.
_RELAX = 0.5
#: A vertex whose part faces' normals all lie within this many degrees of their mean is flat.
_FLAT_DEGREES = 3.0
#: Sides bent further apart than this (degrees) are near opposite (a thin fin): no crease is fitted.
_OPPOSITE = 160.0
#: Three sides meet at a point only when their normals' determinant is at least this (not a prism's sides).
_CORNER = 0.2
#: A vertex goes onto two sides' crease when the farther is at most this much farther (relative).
_LINE_RATIO = 0.25
#: A sharpened vertex moves at most this many times the part's mean edge length; farther, it stays
#: (a melt shortens the edges near a crease, so their own length is no measure).
_MOST_MOVE = 4.0


def _moving(region: Region, op: str) -> Ints:
    """The vertices the operator may move, else an error: a part made only of seams has none."""
    found = np.flatnonzero(region.movable)
    if not len(found):
        raise ValueError(f"{op}: every vertex of part {region.part!r} is shared with another part's faces, so none "
                         "may move")
    return found


def _lattice(obj: bpy.types.Object, region: Region, params: Mapping[str, Any]) -> None:
    _ = obj
    moving = _moving(region, "adjust_proportion_lattice")
    points = region.co[region.verts]
    low, high = points.min(axis=0), points.max(axis=0)
    centre = (low + high) / 2.0
    span = high - low
    span = np.where(span > 1e-12 * max(float(span.max()), 1e-12), span, 1.0)  # a flat axis: t = 0, nothing moves
    steps = np.array([0.0, 0.5, 1.0])
    grid = low + span * np.stack(np.meshgrid(steps, steps, steps, indexing="ij"), axis=-1)  # (3, 3, 3, xyz)
    control = centre + (grid - centre) * np.array([params["scale_x"], params["scale_y"], params["scale_z"]])
    for layer in range(3):  # the layers up Z: the top tapers, the middle bulges
        squeeze = (1.0 - float(params["taper"]) * layer / 2.0) * (1.0 + (float(params["bulge"]) if layer == 1 else 0.0))
        control[:, :, layer, :2] = centre[:2] + (control[:, :, layer, :2] - centre[:2]) * squeeze
    t = (region.co[moving] - low) / span
    basis = np.stack([(1.0 - t) ** 2, 2.0 * t * (1.0 - t), t**2], axis=-1)  # (n, axis, 3)
    region.co[moving] = np.einsum("ni,nj,nk,ijkd->nd", basis[:, 0], basis[:, 1], basis[:, 2], control)
    region.write()


def _translate(obj: bpy.types.Object, region: Region, params: Mapping[str, Any]) -> None:
    _ = obj
    moving = _moving(region, "part_translate")
    region.co[moving] += np.array([params["dx"], params["dy"], params["dz"]], dtype=np.float64) * region.size
    region.write()


def _rotate(obj: bpy.types.Object, region: Region, params: Mapping[str, Any]) -> None:
    _ = obj
    moving = _moving(region, "part_rotate")
    turn = Euler([math.radians(float(params[k])) for k in ("rx", "ry", "rz")], 'XYZ').to_matrix()
    matrix = np.array([[turn[row][column] for column in range(3)] for row in range(3)], dtype=np.float64)
    region.co[moving] = region.centroid + (region.co[moving] - region.centroid) @ matrix.T
    region.write()


def _scale(obj: bpy.types.Object, region: Region, params: Mapping[str, Any]) -> None:
    _ = obj
    moving = _moving(region, "part_scale")
    factors = np.ones(3)
    if params["axis"] == "ALL":
        factors[:] = params["factor"]
    else:
        factors["XYZ".index(str(params["axis"]))] = params["factor"]
    region.co[moving] = region.centroid + (region.co[moving] - region.centroid) * factors
    region.write()


def _smooth_lumps(obj: bpy.types.Object, region: Region, params: Mapping[str, Any]) -> None:
    _ = obj
    moving = _moving(region, "smooth_lumps")
    limit = float(params["curvature_max"])
    if limit < 1.0:
        bend = np.abs(mean_curvature(region.co, region.tris))
        scale = float(np.percentile(bend[region.verts], 98.0))
        relative = np.clip(bend / scale, 0.0, 1.0) if scale > 0.0 else np.zeros(len(bend))
        moving = moving[relative[moving] <= limit]
        if not len(moving):
            raise ValueError(f"smooth_lumps: no vertex of part {region.part!r} that may move has a curvature at most "
                             f"curvature_max {limit:g}")
    strength = float(params["strength"])
    for _pass in range(int(params["iterations"])):
        for weight in _TAUBIN:
            normals = region.normals()[moving]
            step = region.neighbour_mean()[moving] - region.co[moving]
            region.co[moving] += weight * strength * np.einsum("ij,ij->i", step, normals)[:, None] * normals
    region.write()


def _inflate(obj: bpy.types.Object, region: Region, params: Mapping[str, Any]) -> None:
    _ = obj
    moving = _moving(region, "inflate")
    region.co[moving] += float(params["amount"]) * region.size * region.normals()[moving]
    region.write()


def _relax(obj: bpy.types.Object, region: Region, params: Mapping[str, Any]) -> None:
    _ = obj
    moving = _moving(region, "relax_topology")
    surface = region.tris[region.in_part[region.tri_faces]]
    tree = BVHTree.FromPolygons(region.co.tolist(), surface.tolist())
    for _pass in range(int(params["iterations"])):
        normals = region.normals()
        step = region.neighbour_mean() - region.co
        step -= np.einsum("ij,ij->i", step, normals)[:, None] * normals
        region.co[moving] += _RELAX * step[moving]
        for vertex in moving:
            nearest = tree.find_nearest(Vector(cast(Any, region.co[vertex])))[0]
            if nearest is not None:
                region.co[vertex] = (nearest[0], nearest[1], nearest[2])
    region.write()


def _symmetrize(obj: bpy.types.Object, region: Region, params: Mapping[str, Any]) -> None:
    _ = obj
    _ = _moving(region, "symmetrize_part")
    axis = "XYZ".index(str(params["axis"]))
    tolerance = float(params["tolerance"])
    sign = 1.0 if params["side"] == "POSITIVE" else -1.0
    ours = np.flatnonzero(region.verts)
    along = sign * region.co[ours, axis]
    sources = ours[along > tolerance]
    targets = ours[(along < -tolerance) & region.movable[ours]]
    middle = ours[(np.abs(along) <= tolerance) & region.movable[ours]]
    flip = np.ones(3)
    flip[axis] = -1.0
    tree = KDTree(len(sources))
    for index, vertex in enumerate(sources):
        tree.insert((region.co[vertex] * flip).tolist(), index)
    tree.balance()
    paired = 0
    for vertex in targets:
        _found, index, distance = tree.find(region.co[vertex].tolist())
        if index is not None and distance is not None and distance <= tolerance:
            region.co[vertex] = region.co[sources[index]] * flip
            paired += 1
    if not paired and not len(middle):
        raise ValueError(f"symmetrize_part: no vertex of part {region.part!r} that may move has a mirrored partner, or "
                         f"lies on the {params['axis']} = 0 plane, within tolerance {tolerance:g}")
    region.co[middle, axis] = 0.0
    region.write()


# -- sharpen_creases ---------------------------------------------------------------------------------------------


def _face_normals(region: Region) -> Floats:
    """Each face's normal times twice its area (Newell's method, so n-gons count right)."""
    sizes, verts = region.face_sizes, region.corner_verts
    starts = np.r_[0, np.cumsum(sizes)[:-1]].astype(np.int64)
    following = np.arange(len(verts), dtype=np.int64) + 1
    following[starts + sizes - 1] = starts
    found = np.zeros((len(sizes), 3))
    np.add.at(found, region.corner_faces, np.cross(region.co[verts], region.co[verts[following]]))
    return found


def _edge_faces(region: Region) -> tuple[Ints, Ints, Ints]:
    """The edges two faces share: each one's index and its two faces."""
    order = np.argsort(region.corner_edges, kind="stable")
    edges, faces = region.corner_edges[order], region.corner_faces[order]
    first = np.flatnonzero(np.r_[True, edges[1:] != edges[:-1]])
    two = first[np.diff(np.r_[first, len(edges)]) == 2]
    return edges[two], faces[two], faces[two + 1]


def _components(count: int, links: Ints) -> Ints:
    """Each of ``count`` items' connected component through ``links`` (pairs), numbered from 0."""
    label = np.arange(count, dtype=np.int64)
    while True:  # each item takes the least label it is linked to, until none changes
        held = label.copy()
        np.minimum.at(label, links[:, 0], label[links[:, 1]])
        np.minimum.at(label, links[:, 1], label[links[:, 0]])
        label = label[label]
        if np.array_equal(label, held):
            break
    return np.unique(label, return_inverse=True)[1].astype(np.int64)


def _flat_sides(region: Region, flat: Bools, normal: Floats) -> Ints:
    """Each flat face's side (faces joined across edges with normals within the flat limit), else -1."""
    _edges, first, second = _edge_faces(region)
    near = np.einsum("ij,ij->i", normal[first], normal[second]) >= math.cos(math.radians(_FLAT_DEGREES))
    joined = flat[first] & flat[second] & near
    label = _components(len(flat), np.stack([first[joined], second[joined]], axis=1))
    found = np.full(len(flat), -1, dtype=np.int64)
    found[flat] = np.unique(label[flat], return_inverse=True)[1]
    return found


def _ranges(starts: Ints, counts: Ints) -> Ints:
    """The indices ``start .. start + count - 1`` of each (start, count), one after another."""
    total = int(counts.sum())
    if not total:
        return np.zeros(0, dtype=np.int64)
    shift = np.repeat(starts - np.r_[0, np.cumsum(counts)[:-1]], counts)
    return (shift + np.arange(total, dtype=np.int64)).astype(np.int64)


def _onto(point: Floats, normals: Floats, offsets: Floats) -> Floats:
    """The point nearest ``point`` on every plane ``normals[i] . x = offsets[i]`` (a plane, line or point)."""
    return point - normals.T @ np.linalg.solve(normals @ normals.T, normals @ point - offsets)


def _edge_attribute(mesh: bpy.types.Mesh, name: str, kind: str) -> Any:
    attribute = mesh.attributes.get(name)
    if attribute is None:
        return cast(Any, mesh.attributes).new(name, kind, 'EDGE')
    if attribute.domain != 'EDGE' or attribute.data_type != kind:
        raise ValueError(f"{name} on {mesh.name!r} must be a {kind} edge attribute, not {attribute.data_type} on "
                         f"{attribute.domain}")
    return attribute


def _sharpen_creases(obj: bpy.types.Object, region: Region, params: Mapping[str, Any]) -> None:
    _ = obj
    _ = _moving(region, "sharpen_creases")
    mesh = region.mesh
    sharp = _edge_attribute(mesh, "sharp_edge", 'BOOLEAN')
    creased = _edge_attribute(mesh, "crease_edge", 'FLOAT')
    limit = math.cos(math.radians(float(params["angle"])))
    co = region.co
    newell = _face_normals(region)
    area = np.linalg.norm(newell, axis=1)
    normal = newell / np.where(area > 0.0, area, 1.0)[:, None]
    # A vertex is in the band when its part faces bend: it is fitted to the flat sides around it.
    ours = region.in_part[region.corner_faces]
    corner_verts, corner_faces = region.corner_verts[ours], region.corner_faces[ours]
    mean = np.zeros_like(co)
    np.add.at(mean, corner_verts, normal[corner_faces])
    mean /= np.maximum(np.linalg.norm(mean, axis=1), 1e-30)[:, None]
    least = np.ones(len(co))
    np.minimum.at(least, corner_verts, np.einsum("ij,ij->i", normal[corner_faces], mean[corner_verts]))
    band = region.verts & (least < math.cos(math.radians(_FLAT_DEGREES)))
    bent = np.zeros(len(normal), dtype=np.bool_)
    np.logical_or.at(bent, region.corner_faces, band[region.corner_verts])
    side = _flat_sides(region, region.in_part & ~bent & (area > 0.0), normal)
    sides = int(side.max()) + 1
    nothing = (f"sharpen_creases: part {region.part!r} has no crease between flat sides bent at least "
               f"{float(params['angle']):g} degrees apart")
    if sides < 2:
        raise ValueError(nothing)
    planes = np.zeros((sides, 3))
    np.add.at(planes, side[side >= 0], newell[side >= 0])
    planes /= np.linalg.norm(planes, axis=1)[:, None]
    flat_corner = side[region.corner_faces] >= 0
    pairs = np.unique(np.stack([side[region.corner_faces[flat_corner]], region.corner_verts[flat_corner]], axis=1),
                      axis=0)
    offsets = np.bincount(pairs[:, 0], weights=np.einsum("ij,ij->i", planes[pairs[:, 0]], co[pairs[:, 1]]),
                          minlength=sides) / np.bincount(pairs[:, 0], minlength=sides)
    # Each connected stretch of the band is fitted to the flat sides bordering it. Kept sparse, as
    # (vertex, side) and (stretch, side) pairs: a vertex lies on a few sides and a stretch borders
    # a few, where vertices x sides would be hundreds of MiB on a plate of studs.
    local = np.flatnonzero(region.verts)
    where = np.full(len(co), -1, dtype=np.int64)
    where[local] = np.arange(len(local))
    links = where[region.part_edges]
    in_band = band[local]
    stretch = _components(len(local), links[in_band[links[:, 0]] & in_band[links[:, 1]]])
    member = pairs[np.lexsort((pairs[:, 0], where[pairs[:, 1]]))]  # (side, vertex) by local vertex, then side
    member_start = np.searchsorted(where[member[:, 1]], np.arange(len(local) + 1))
    bordering: list[Ints] = [np.zeros((0, 2), dtype=np.int64)]
    for inside, outside in ((links[:, 0], links[:, 1]), (links[:, 1], links[:, 0])):
        crossing = in_band[inside] & ~in_band[outside]
        out, held = outside[crossing], stretch[inside[crossing]]
        counts = member_start[out + 1] - member_start[out]
        bordering.append(np.stack([np.repeat(held, counts), member[_ranges(member_start[out], counts), 0]], axis=1))
    borders = np.unique(np.concatenate(bordering), axis=0)  # (stretch, side), by stretch then side
    border_start = np.searchsorted(borders[:, 0], np.arange(int(stretch.max()) + 2))
    spacing = float(np.linalg.norm(co[local[links[:, 0]]] - co[local[links[:, 1]]], axis=1).mean())
    movers = np.flatnonzero(in_band & region.movable[local])
    counts = border_start[stretch[movers] + 1] - border_start[stretch[movers]]
    near_sides = borders[_ranges(border_start[stretch[movers]], counts), 1]
    gap = np.abs(np.einsum("ij,ij->i", co[local[np.repeat(movers, counts)]], planes[near_sides]) - offsets[near_sides])
    first = np.r_[0, np.cumsum(counts)].astype(np.int64)
    opposite = math.cos(math.radians(_OPPOSITE))
    targets: dict[int, Floats] = {}
    chosen: dict[int, frozenset[int]] = {}
    for k, at in enumerate(movers.tolist()):
        begin, end = int(first[k]), int(first[k + 1])
        if end - begin < 2:
            continue
        rank = np.argsort(gap[begin:end], kind="stable")
        order, row = near_sides[begin:end][rank], gap[begin:end][rank]
        cosines = planes[order] @ planes[order].T
        crease = (cosines <= limit) & (cosines >= opposite)
        if not crease.any():
            continue  # between sides bent less than ``angle`` (or near opposite): not a crease
        picked = [0]
        for candidate in range(1, len(order)):
            if len(picked) == 3:
                break
            near = row[candidate] - row[picked[0]] <= _LINE_RATIO * row[candidate]
            if near and all(crease[candidate, p] for p in picked) \
                    and (len(picked) < 2 or abs(float(np.linalg.det(planes[order[[*picked, candidate]]]))) > _CORNER):
                picked.append(candidate)
        on = order[picked]
        target = _onto(co[local[at]], planes[on], offsets[on])
        if float(np.linalg.norm(target - co[local[at]])) <= _MOST_MOVE * spacing:
            targets[at] = target
            chosen[at] = frozenset(int(side) for side in on)
    if not targets:
        raise ValueError(nothing)
    for at, target in targets.items():
        co[local[at]] = target
    on_line = np.zeros(len(local), dtype=np.bool_)
    on_line[[at for at, picked in chosen.items() if len(picked) >= 2]] = True
    pull = float(params["pull"])
    if pull > 0.0 and on_line.any():
        single = np.zeros(len(local), dtype=np.bool_)
        single[[at for at, picked in chosen.items() if len(picked) == 1]] = True
        total, count = np.zeros((len(local), 3)), np.zeros(len(local))
        for start, end in ((links[:, 0], links[:, 1]), (links[:, 1], links[:, 0])):
            next_to = on_line[start] & single[end]
            np.add.at(total, end[next_to], co[local[start[next_to]]])
            np.add.at(count, end[next_to], 1.0)
        near = count > 0.0
        co[local[near]] += pull * (total[near] / count[near][:, None] - co[local[near]])
    region.write()
    used = np.unique(region.corner_edges[region.in_part[region.corner_faces]])
    ends = where[region.edges[used]]
    crease_edges = [int(edge) for edge, (a, b) in zip(used, ends, strict=True)
                    if on_line[a] and on_line[b] and len(chosen[int(a)] & chosen[int(b)]) >= 2]
    if crease_edges:
        marks = np.zeros(len(mesh.edges), dtype=np.bool_)
        sharp.data.foreach_get("value", marks)
        marks[crease_edges] = True
        sharp.data.foreach_set("value", marks)
        weights = np.zeros(len(mesh.edges), dtype=np.float32)
        creased.data.foreach_get("value", weights)
        weights[crease_edges] = float(params["crease"])
        creased.data.foreach_set("value", weights)
        mesh.update()


_SIZE = "size"
for _operator in (
    Operator("adjust_proportion_lattice", ("proportion_drift", "silhouette_drift"), (
        Param("scale_x", 0.8, 1.25, 1.0, "factor", stronger="both"),
        Param("scale_y", 0.8, 1.25, 1.0, "factor", stronger="both"),
        Param("scale_z", 0.8, 1.25, 1.0, "factor", stronger="both"),
        Param("taper", 0.0, 0.3, 0.0, "fraction"),
        Param("bulge", -0.2, 0.2, 0.0, "fraction", stronger="both"),
    ), "GEOMETRY", _lattice),
    Operator("part_translate", ("proportion_drift", "silhouette_drift"), tuple(
        Param(name, -0.15, 0.15, 0.0, _SIZE, stronger="both") for name in ("dx", "dy", "dz")), "GEOMETRY", _translate),
    Operator("part_rotate", ("silhouette_drift",), tuple(
        Param(name, -15.0, 15.0, 0.0, "deg", stronger="both") for name in ("rx", "ry", "rz")), "GEOMETRY", _rotate),
    Operator("part_scale", ("proportion_drift", "silhouette_drift"), (
        Param("factor", 0.8, 1.25, 1.0, "factor", stronger="both"),
        Param("axis", 0.0, 0.0, "ALL", "choice", choices=("X", "Y", "Z", "ALL"), stronger="none"),
    ), "GEOMETRY", _scale),
    Operator("smooth_lumps", ("lumpy",), (
        Param("iterations", 1, 20, 3, "count"),
        Param("strength", 0.1, 1.0, 0.5, "fraction"),
        Param("curvature_max", 0.0, 1.0, 1.0, "fraction", stronger="none"),
    ), "GEOMETRY", _smooth_lumps),
    Operator("sharpen_creases", ("melted_edges",), (
        Param("angle", 20.0, 80.0, 40.0, "deg", stronger="low"),
        Param("crease", 0.0, 1.0, 1.0, "fraction", stronger="none"),
        Param("pull", 0.0, 0.5, 0.0, "fraction"),
    ), "GEOMETRY", _sharpen_creases),
    Operator("inflate", ("proportion_drift", "silhouette_drift"), (
        Param("amount", -0.02, 0.02, 0.0, _SIZE, stronger="both"),
    ), "GEOMETRY", _inflate),
    Operator("relax_topology", ("bad_topology",), (
        Param("iterations", 1, 10, 2, "count"),
    ), "GEOMETRY", _relax),
    Operator("symmetrize_part", ("silhouette_drift",), (
        Param("axis", 0.0, 0.0, "X", "choice", choices=("X",), stronger="none"),
        Param("side", 0.0, 0.0, "POSITIVE", "choice", choices=("POSITIVE", "NEGATIVE"), stronger="none"),
        Param("tolerance", 1e-4, 1e-2, 1e-3, "m"),
    ), "GEOMETRY", _symmetrize),
):
    _ = register(_operator)
