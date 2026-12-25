# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
A part as smooth sides that meet at creases, from its arrays alone:

- :class:`Shape`: the part's faces, their normals, and which meet at which edge;
- :func:`filtered` and :func:`split`: the sides of a rough part: its face normals smoothed among
  faces that already nearly agree, so noise goes and creases stay, then the faces joined wherever
  those agree;
- :func:`bending`, :func:`basins` and :func:`divide`: the sides of a part whose edges are rounded:
  each spreads from where the surface bends least up to where it bends most, its old crease;
- :class:`Patches`: each side as overlapping local fits (a plane, or a quadric where that fits
  clearly better);
- :func:`settle`: vertices moved onto their sides: onto the surface inside one, onto the line or
  point where two or more meet;
- :func:`unevenness`: how far each face is turned from the side it lies on.

A quadric follows a cylinder, a sphere or a saddle, so designed roundness is no roughness; a side
is never fitted across a crease, so smoothing one does not melt its edges.
"""

from __future__ import annotations

__all__ = ("Patches", "Shape", "basins", "bending", "components", "divide", "filtered", "ranges", "settle",
           "split", "unevenness")

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]

#: The fewest points a quadric is fitted to; with fewer, a plane.
_QUADRIC_POINTS = 10
#: The points a patch takes in, past its radius if need be, when its side has them.
_ENOUGH = 14
#: A quadric replaces the plane only when it leaves less than this share of its variance.
_CLEARLY_BETTER = 0.6
#: The patches that a point's place on its side is blended from.
_BLENDED = 4
#: Two sides' normals nearer than about 11 degrees are one constraint, not a crease (1 - cos).
_SAME_SIDE = 0.02
#: Two faces bent further apart than this (degrees) always meet at a crease, however noisy the part.
_SHARP = 45.0
#: ``unevenness``'s sides: how nearly faces agree and turn (degrees), and the patches' radius over the part's size.
_EVEN_SPREAD, _EVEN_CREASE, _EVEN_RADIUS = 10.0, 25.0, 0.06
#: Distances computed at a time (they take memory).
_CHUNK = 1 << 22


def _sum(index: Ints, values: Floats, count: int) -> Floats:
    """The rows of ``values`` added up by ``index``."""
    return np.stack([np.bincount(index, values[:, axis], count) for axis in range(values.shape[1])], axis=1)


def _unit(vectors: Floats) -> Floats:
    length = np.linalg.norm(vectors, axis=1)
    return vectors / np.where(length > 1e-30, length, 1.0)[:, None]


def ranges(starts: Ints, counts: Ints) -> Ints:
    """The indices ``start .. start + count - 1`` of each (start, count), one after another."""
    total = int(counts.sum())
    if not total:
        return np.zeros(0, dtype=np.int64)
    shift = np.repeat(starts - np.r_[0, np.cumsum(counts)[:-1]], counts)
    return (shift + np.arange(total, dtype=np.int64)).astype(np.int64)


def components(count: int, links: Ints) -> Ints:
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


@dataclass
class Shape:
    """
    The part's faces (numbered among themselves, in face order) at positions ``co``.

    ``corner_faces`` and ``corner_verts`` are the part's corners; ``joins`` its edges with two of
    its faces, as (edge, face, face); ``size`` its largest side.
    """

    co: Floats
    faces: Ints  # the mesh's index of each of the part's faces
    corner_faces: Ints
    corner_verts: Ints
    joins: Ints
    normals: Floats
    areas: Floats
    centres: Floats
    size: float

    @classmethod
    def of(cls, co: Floats, face_sizes: Ints, corner_verts: Ints, corner_edges: Ints, in_part: Bools) -> Shape:
        """The faces ``in_part`` of a mesh given as arrays."""
        face_of = np.repeat(np.arange(len(face_sizes), dtype=np.int64), face_sizes)
        ours = in_part[face_of]
        faces = np.flatnonzero(in_part).astype(np.int64)
        number = np.full(len(face_sizes), -1, dtype=np.int64)
        number[faces] = np.arange(len(faces))
        corner_faces, verts, corner_edge = number[face_of[ours]], corner_verts[ours], corner_edges[ours]
        order = np.argsort(corner_edge, kind="stable")
        edges, sides = corner_edge[order], corner_faces[order]
        first = np.flatnonzero(np.r_[True, edges[1:] != edges[:-1]]) if len(edges) else np.zeros(0, dtype=np.int64)
        two = first[np.diff(np.r_[first, len(edges)]) == 2]
        joins = np.stack([edges[two], sides[two], sides[two + 1]], axis=1).astype(np.int64)
        joins = joins[joins[:, 1] != joins[:, 2]]
        points = co[np.unique(verts)] if len(verts) else np.zeros((1, 3))
        made = cls(co, faces, corner_faces, verts, joins, np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3)),
                   float(np.ptp(points, axis=0).max()))
        made.move(co)
        return made

    def move(self, co: Floats) -> None:
        """Take the vertices at ``co``: the normals, areas and centres are measured again."""
        self.co = co
        count = len(self.faces)
        starts = np.flatnonzero(np.r_[True, self.corner_faces[1:] != self.corner_faces[:-1]])
        following = np.arange(len(self.corner_verts), dtype=np.int64) + 1
        following[np.r_[starts[1:], len(self.corner_verts)] - 1] = starts
        newell = _sum(self.corner_faces, np.cross(co[self.corner_verts], co[self.corner_verts[following]]), count)
        length = np.linalg.norm(newell, axis=1)
        self.areas = 0.5 * length
        self.normals = _unit(newell)
        sizes = np.maximum(np.bincount(self.corner_faces, minlength=count), 1)
        self.centres = _sum(self.corner_faces, co[self.corner_verts], count) / sizes[:, None]

    def bends(self, normals: Floats | None = None) -> Floats:
        """The angle, in degrees, between the two faces of each of ``joins``."""
        used = self.normals if normals is None else normals
        cosine = np.einsum("ij,ij->i", used[self.joins[:, 1]], used[self.joins[:, 2]])
        return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))

    def around(self) -> tuple[Ints, Ints]:
        """Every ordered pair of faces that share a vertex."""
        order = np.argsort(self.corner_verts, kind="stable")
        verts, faces = self.corner_verts[order], self.corner_faces[order]
        starts = np.flatnonzero(np.r_[True, verts[1:] != verts[:-1]])
        counts = np.diff(np.r_[starts, len(verts)])
        each = np.repeat(counts, counts)
        first = np.repeat(faces, each)
        second = faces[ranges(np.repeat(starts, counts), each)]
        apart = first != second
        keys = np.unique(first[apart] * len(self.faces) + second[apart])
        return keys // len(self.faces), keys % len(self.faces)


def filtered(shape: Shape, *, spread: float = 20.0, passes: int = 8) -> Floats:
    """
    The faces' normals after ``passes`` of bilateral smoothing: each takes the mean of its own and
    of the faces round it, weighted by their area, nearness and how nearly they agree (``spread``,
    degrees), so roughness evens out and a crease stays one. Faces turned more than twice
    ``spread`` apart as they are never count for each other.
    """
    first, second = shape.around()
    alike = np.einsum("ij,ij->i", shape.normals[first], shape.normals[second]) > np.cos(np.radians(2.0 * spread))
    first, second = first[alike], second[alike]
    normals = shape.normals.copy()
    if not len(first):
        return normals
    apart = np.linalg.norm(shape.centres[first] - shape.centres[second], axis=1)
    reach = max(float(apart.mean()), 1e-30)
    near = np.exp(-(apart / reach) ** 2 / 2.0) * shape.areas[second]
    width = 2.0 * np.sin(np.radians(spread) / 2.0)
    for _pass in range(passes):
        agree = np.exp(-((normals[first] - normals[second]) ** 2).sum(axis=1) / (2.0 * width**2))
        normals = _unit(_sum(first, (near * agree)[:, None] * normals[second], len(normals))
                        + normals * shape.areas[:, None])
    return normals


def split(shape: Shape, normals: Floats, crease: float) -> Ints:
    """
    Each face's side: faces joined across every edge where ``normals`` (:func:`filtered`) turn less
    than ``crease`` degrees, unless the faces themselves turn sharply there.
    """
    smooth = (shape.bends(normals) < crease) & (shape.bends() < _SHARP)
    return components(len(shape.faces), shape.joins[smooth][:, 1:])


def bending(shape: Shape, passes: int = 2) -> Floats:
    """
    How much the surface bends at each face, in degrees from face to face (RMS over its edges),
    evened out over ``passes`` of the faces round it. A rounded edge bends most along its middle,
    where its crease was; a side bends least away from its edges.
    """
    count = len(shape.faces)
    squared = shape.bends() ** 2
    joins = shape.joins[:, 1:].ravel()
    total = np.bincount(joins, np.repeat(squared, 2), count)
    found = np.sqrt(total / np.maximum(np.bincount(joins, minlength=count), 1))
    first, second = shape.around()
    mass = np.bincount(first, shape.areas[second], count) + shape.areas
    for _pass in range(passes):
        found = (np.bincount(first, shape.areas[second] * found[second], count) + shape.areas * found) \
            / np.maximum(mass, 1e-30)
    return found


class Patches:
    """
    The sides ``side`` (each face's) as local fits over their ``core`` faces: patches ``radius``
    across (mesh units) half a radius apart, each fitted to the side's vertices in it whose faces
    are turned less than ``turn`` degrees from its middle's.

    ``centres``, ``normals``, ``sides``, ``points`` (how many each is fitted to), ``reach`` (how
    far they spread, RMS) and ``rough`` hold one row per patch: ``rough`` is what the fit leaves
    over that spread, a slope (0.01: 1 mm over 10 cm), NaN with too few points to tell.
    """

    def __init__(self, shape: Shape, side: Ints, core: Bools, *, radius: float, turn: float = 25.0) -> None:
        self.shape: Shape = shape
        self.radius: float = radius
        self.turn: float = turn
        ours = core[shape.corner_faces] & (shape.areas[shape.corner_faces] > 0.0)
        faces, verts = shape.corner_faces[ours], shape.corner_verts[ours]
        count = len(shape.co)
        keys, of = np.unique(side[faces] * count + verts, return_inverse=True)
        self._side: Ints = keys // count  # by side, as np.unique sorts
        self._at: Floats = shape.co[keys % count]
        self._normal: Floats = _unit(_sum(of, shape.normals[faces] * shape.areas[faces][:, None], len(keys)))
        picked = self._sample()
        self.centres: Floats = self._at[picked]
        self.sides: Ints = self._side[picked]
        total = len(picked)
        self.normals: Floats = self._normal[picked]
        self.points: Ints = np.zeros(total, dtype=np.int64)
        self.reach: Floats = np.zeros(total)
        self.rough: Floats = np.full(total, np.nan)
        self._origin: Floats = self.centres.copy()
        self._frame: Floats = np.zeros((total, 3, 3))  # rows: along, across, out
        self._shape: Floats = np.zeros((total, 6))
        self._start: Ints = np.searchsorted(self.sides, np.arange((int(side.max()) if len(side) else -1) + 2))
        start = np.searchsorted(self._side, np.arange(len(self._start)))
        for index in np.unique(self.sides).tolist():
            mine = np.arange(int(self._start[index]), int(self._start[index + 1]))
            theirs = np.arange(int(start[index]), int(start[index + 1]))
            step = max(1, _CHUNK // max(len(theirs), 1))
            for low in range(0, len(mine), step):
                self._fit(mine[low:low + step], theirs)

    def _sample(self) -> Ints:
        """A vertex about every half radius along each side, by side."""
        if not len(self._side):
            return np.zeros(0, dtype=np.int64)
        cells = np.floor(self._at / max(self.radius * 0.5, 1e-30)).astype(np.int64)
        cells -= cells.min(axis=0)
        table = np.concatenate([self._side[:, None], cells], axis=1)
        _cells, of = np.unique(table, axis=0, return_inverse=True)
        of = of.reshape(-1)
        size = np.bincount(of)
        middle = _sum(of, self._at, len(size)) / size[:, None]
        off = np.linalg.norm(self._at - middle[of], axis=1)
        order = np.lexsort((off, of))
        return np.sort(order[np.r_[True, of[order][1:] != of[order][:-1]]]).astype(np.int64)

    def _fit(self, patches: Ints, points: Ints) -> None:
        """Fit ``patches`` to ``points`` (rows of the side's vertices)."""
        at, normal = self._at[points], self._normal[points]
        apart = ((self.centres[patches][:, None, :] - at[None, :, :]) ** 2).sum(axis=2)
        apart[self.normals[patches] @ normal.T < np.cos(np.radians(self.turn))] = np.inf
        enough = min(_ENOUGH, len(points))
        limit = np.maximum(np.partition(apart, enough - 1, axis=1)[:, enough - 1], self.radius**2)
        limit = np.where(np.isfinite(limit), limit, np.finfo(np.float64).max)
        patch, point = np.nonzero(apart <= limit[:, None])
        total = len(patches)
        many = np.bincount(patch, minlength=total)
        wide = np.sqrt(np.bincount(patch, apart[patch, point], total) / np.maximum(many, 1))
        weight = np.exp(-apart[patch, point] / (2.0 * np.maximum(self.radius, 1.2 * wide)[patch] ** 2))
        mass = np.maximum(np.bincount(patch, weight, total), 1e-30)
        origin = _sum(patch, at[point] * weight[:, None], total) / mass[:, None]
        out = _unit(_sum(patch, normal[point] * weight[:, None], total))
        helper = np.where(np.abs(out[:, [0]]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
        along = _unit(np.cross(out, helper))
        frame = np.stack([along, np.cross(out, along), out], axis=1)
        local = np.einsum("nij,nj->ni", frame[patch], at[point] - origin[patch])
        spread = np.maximum(np.sqrt(np.bincount(patch, (local**2).sum(axis=1), total) / np.maximum(many, 1)), 1e-30)
        x, y, z = (local / spread[patch][:, None]).T
        terms = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=1)
        square = np.stack([np.stack([np.bincount(patch, weight * terms[:, i] * terms[:, j], total)
                                     for j in range(6)], axis=1) for i in range(6)], axis=1) / mass[:, None, None]
        right = np.stack([np.bincount(patch, weight * terms[:, i] * z, total) for i in range(6)],
                         axis=1) / mass[:, None]
        plane = np.zeros((total, 6))
        plane[:, :3] = np.linalg.solve(square[:, :3, :3] + 1e-9 * np.eye(3), right[:, :3, None])[:, :, 0]
        quadric = np.linalg.solve(square + 1e-5 * np.eye(6), right[:, :, None])[:, :, 0]

        def left(found: Floats, free: int) -> Floats:
            missed = z - np.einsum("ij,ij->i", terms, found[patch])
            return np.bincount(patch, weight * missed**2, total) / mass * many / np.maximum(many - free, 1)

        flat, curved = left(plane, 3), left(quadric, 6)
        better = (many >= _QUADRIC_POINTS) & (curved < _CLEARLY_BETTER * flat)
        self._origin[patches], self._frame[patches] = origin, frame
        self._shape[patches] = np.where(better[:, None], quadric, plane)
        self.points[patches], self.reach[patches] = many, spread
        rough = np.sqrt(np.where(better, curved, flat))
        self.rough[patches] = np.where(many >= 4, rough, np.nan)

    def _tangents(self, patches: Ints, points: Floats) -> tuple[Floats, Floats]:
        """Each point's place on its patch (straight out of the patch's plane) and the normal there."""
        frame, spread = self._frame[patches], self.reach[patches]
        x, y, _z = (np.einsum("nij,nj->ni", frame, points - self._origin[patches]) / spread[:, None]).T
        c = self._shape[patches]
        height = c[:, 0] + c[:, 1] * x + c[:, 2] * y + c[:, 3] * x * x + c[:, 4] * x * y + c[:, 5] * y * y
        local = np.stack([x, y, height], axis=1) * spread[:, None]
        slope = np.stack([-(c[:, 1] + 2.0 * c[:, 3] * x + c[:, 4] * y), -(c[:, 2] + c[:, 4] * x + 2.0 * c[:, 5] * y),
                          np.ones_like(x)], axis=1)
        return (self._origin[patches] + np.einsum("nji,nj->ni", frame, local),
                _unit(np.einsum("nji,nj->ni", frame, slope)))

    def _blend(self, points: Floats, sides: Ints, normals: Floats | None) -> Iterator[tuple[Ints, Floats, Floats,
                                                                                          Floats]]:
        """
        For the ``points`` a few at a time, each on its side ``sides``: their rows, and for each of
        the patches nearest them, facing their way (``normals``; None: any way), its share, how
        far out of it the point is (signed) and its normal there. A side without patches is left out.
        """
        order = np.argsort(sides, kind="stable")
        ranked = sides[order]
        for index in np.unique(sides).tolist():
            low, high = int(self._start[index]), int(self._start[index + 1])
            if low == high:
                continue
            mine = order[np.searchsorted(ranked, index):np.searchsorted(ranked, index, side="right")]
            step = max(1, _CHUNK // (high - low))
            for first in range(0, len(mine), step):
                some = mine[first:first + step]
                apart = ((points[some][:, None, :] - self.centres[None, low:high, :]) ** 2).sum(axis=2)
                if normals is not None:
                    away = normals[some] @ self.normals[low:high].T < np.cos(np.radians(2.0 * self.turn))
                    apart[away] += 1e6 * self.shape.size**2
                nearest = min(_BLENDED, high - low)
                rank = np.argpartition(apart, nearest - 1, axis=1)[:, :nearest]
                held = np.take_along_axis(apart, rank, axis=1)
                share = np.exp(-(held - held.min(axis=1, keepdims=True)) / (2.0 * (0.5 * self.radius) ** 2))
                share /= share.sum(axis=1, keepdims=True)
                at = np.repeat(points[some], nearest, axis=0)
                place, out = self._tangents((rank + low).ravel(), at)
                off = np.einsum("ij,ij->i", place - at, out)
                yield some, share, off.reshape(-1, nearest), out.reshape(-1, nearest, 3)

    def pull(self, points: Floats, sides: Ints, normals: Floats | None) -> tuple[Floats, Floats]:
        """
        What draws each of ``points`` onto its side ``sides``, blended from the patches nearest it
        that face its way (``normals``; None: any): the matrix ``n n^T`` and vector
        ``n (n . step)`` of a least-squares step, both zero for a side without patches.
        """
        square, right = np.zeros((len(points), 3, 3)), np.zeros((len(points), 3))
        for some, share, off, out in self._blend(points, sides, normals):
            square[some] = np.einsum("nk,nki,nkj->nij", share, out, out)
            right[some] = np.einsum("nk,nk,nki->ni", share, off, out)
        return square, right

    def gap(self, points: Floats, sides: Ints) -> Floats:
        """How far each of ``points`` is from its side ``sides``' surface (infinite for a side without patches)."""
        found = np.full(len(points), np.inf)
        for some, share, off, _out in self._blend(points, sides, None):
            found[some] = np.abs((share * off).sum(axis=1))
        return found

    def facing(self, points: Floats, sides: Ints, normals: Floats) -> Floats:
        """The way its side ``sides`` faces at each of ``points`` that face ``normals`` (that, without patches)."""
        found = normals.copy()
        for some, share, _off, out in self._blend(points, sides, normals):
            found[some] = _unit(np.einsum("nk,nki->ni", share, out))
        return found


def settle(shape: Shape, side: Ints, patches: Patches, moving: Bools, *, limit: float, facing: bool = True) -> Floats:
    """
    The vertices with those ``moving`` (one per vertex) on their sides: each goes the shortest way
    onto every side its faces belong to at once, so one inside a side goes onto its surface and
    one between two onto their crease. One that would go further than ``limit`` stays. ``facing``:
    use only the patches facing as the vertex's own faces do (not across a rounded edge, where
    those are turned away from their side).
    """
    count = len(shape.co)
    ours = moving[shape.corner_verts] & (shape.areas[shape.corner_faces] > 0.0)
    faces, verts = shape.corner_faces[ours], shape.corner_verts[ours]
    each = int(side.max()) + 1 if len(side) else 1
    keys, of = np.unique(verts * each + side[faces], return_inverse=True)
    if not len(keys):
        return shape.co.copy()
    vertex, on = keys // each, keys % each
    normals = _unit(_sum(of, shape.normals[faces] * shape.areas[faces][:, None], len(keys))) if facing else None
    square, right = patches.pull(shape.co[vertex], on, normals)
    whole = np.stack([_sum(vertex, square[:, axis], count) for axis in range(3)], axis=1)
    values, vectors = np.linalg.eigh(whole)
    inverse = np.where(values > _SAME_SIDE, 1.0 / np.maximum(values, _SAME_SIDE), 0.0)
    step = np.einsum("nij,nj,nkj,nk->ni", vectors, inverse, vectors, _sum(vertex, right, count))
    step[(np.linalg.norm(step, axis=1) > limit) | ~moving] = 0.0
    return shape.co + step


def basins(shape: Shape, bent: Floats, *, crease: float, flat: float, least: float) -> tuple[Ints, Bools]:
    """
    The sides of a part whose edges are rounded, with the faces that show where each side was.

    A side is a low point of ``bent`` (:func:`bending`): from every face the way down leads to
    the flattest face about, and the faces that lead to the same one, or to neighbours turned less
    than ``crease`` degrees apart, are one side. So a narrow side (a tread, the end of a wall) is
    found though no face of it is flat. A side's core is its faces that bend less than ``flat``,
    or without any the flattest of it; one of a core smaller than ``least`` of the part's area is
    given to its neighbours.

    :return: Each face's side, and whether it is in the core.
    """
    count = len(shape.faces)
    joins = shape.joins[:, 1:]
    first, second = np.concatenate([joins[:, 0], joins[:, 1]]), np.concatenate([joins[:, 1], joins[:, 0]])
    every = np.arange(count, dtype=np.int64)
    lower = np.concatenate([first, every]), np.concatenate([second, every])  # itself, when no neighbour is lower
    order = np.lexsort((lower[1], bent[lower[1]], lower[0]))
    down = lower[1][order][np.r_[True, lower[0][order][1:] != lower[0][order][:-1]]]
    while not np.array_equal(down[down], down):
        down = down[down]
    label = np.unique(down, return_inverse=True)[1].astype(np.int64)
    core = np.ones(count, dtype=np.bool_)
    for _pass in range(6):  # sides joined face further apart than their neighbours did, so ask again
        each = int(label.max()) + 1
        lowest = np.full(each, np.inf)
        np.minimum.at(lowest, label, bent)
        core = bent <= np.maximum(flat, lowest[label] + 0.25 * flat)
        facing = _unit(_sum(label, shape.normals * (shape.areas * core)[:, None], each))
        pairs = np.stack([label[joins[:, 0]], label[joins[:, 1]]], axis=1)
        pairs = np.unique(np.sort(pairs[pairs[:, 0] != pairs[:, 1]], axis=1), axis=0)
        near = np.einsum("ij,ij->i", facing[pairs[:, 0]], facing[pairs[:, 1]]) > np.cos(np.radians(crease))
        if not near.any():
            break
        label = components(each, pairs[near])[label]
    each = int(label.max()) + 1
    core &= (np.bincount(label, shape.areas * core, each) >= least * shape.areas.sum())[label]
    return label, core


def divide(shape: Shape, side: Ints, patches: Patches, core: Bools, *, passes: int = 12) -> Ints:
    """
    The faces outside ``core`` given to the side nearest them, of their own and their neighbours':
    from any start the border between two sides moves onto the line where both are as far, which
    is where their crease was before it was rounded.
    """
    found = side.copy()
    joins = shape.joins[:, 1:]
    from_, to = np.concatenate([joins[:, 0], joins[:, 1]]), np.concatenate([joins[:, 1], joins[:, 0]])
    each = int(side.max()) + 1 if len(side) else 1
    keys_known, gaps_known = np.zeros(0, dtype=np.int64), np.zeros(0)
    for _pass in range(passes):
        border = (found[from_] != found[to]) & ~core[to]
        if not border.any():
            break
        face = np.concatenate([to[border], to[border]])
        given = np.concatenate([found[from_[border]], found[to[border]]])
        keys = np.unique(face * each + given)
        new = np.setdiff1d(keys, keys_known, assume_unique=True)
        if len(new):
            keys_known = np.concatenate([keys_known, new])
            gaps_known = np.concatenate([gaps_known, patches.gap(shape.centres[new // each], new % each)])
            order = np.argsort(keys_known)
            keys_known, gaps_known = keys_known[order], gaps_known[order]
        gap = gaps_known[np.searchsorted(keys_known, keys)]
        order = np.lexsort((gap, keys // each))
        faces = keys[order] // each
        first = order[np.r_[True, faces[1:] != faces[:-1]]]
        taken = found.copy()
        taken[keys[first] // each] = keys[first] % each
        if np.array_equal(taken, found):
            break
        found = taken
    return found


def unevenness(shape: Shape) -> Floats:
    """
    How far, in degrees, each face is turned from the smooth side it lies on: nearly nothing on a
    sound part, flat, round or creased; more where a surface is lumpy, where an edge is rounded off
    unevenly and where faces are folded. Its mean over the part's area says how uneven it is.
    """
    side = split(shape, filtered(shape, spread=_EVEN_SPREAD), _EVEN_CREASE)
    patches = Patches(shape, side, np.ones(len(shape.faces), dtype=np.bool_), radius=_EVEN_RADIUS * shape.size)
    facing = patches.facing(shape.centres, side, shape.normals)
    off = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", facing, shape.normals), -1.0, 1.0)))
    return np.where(shape.areas > 0.0, off, 0.0)
