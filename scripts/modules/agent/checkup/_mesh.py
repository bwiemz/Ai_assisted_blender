# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""One mesh looked at closely: which of its faces, edges and points are what is wrong."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import bpy
import numpy as np
import numpy.typing as npt
from mathutils.bvhtree import BVHTree

from .._hung import points as drawn_points
from .._links import components

__all__ = ("MESH_CHECKS", "Found", "Surface")

Array = npt.NDArray[Any]

#: Faces that turn less than this against each other are parts of one curve.
_CURVED = math.radians(35.0)
#: Faces that turn more than this against each other meet in a corner.
_CORNER = math.radians(50.0)
#: A gap this small a share of its surface, with the surface going on round it, is a hole; any other is where
#: the surface ends. The smallest are sure to be mistakes.
_HOLE = 0.02
_SURE = 0.006


#: Odd numbers that spread what is multiplied by them over 64 bits.
_MIX = np.array([0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9], dtype=np.uint64)


def _sums(group: Array, values: Array, count: int) -> Array:
    """The sum of the vectors of each of ``count`` groups."""
    return np.column_stack([np.bincount(group, weights=values[:, i], minlength=count) for i in range(3)])


@dataclass
class Found:
    """What a check found on a mesh: how many, and which ``VERT``, ``EDGE`` or ``FACE`` elements."""

    code: str
    count: int
    kind: str = ""
    which: Array = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    data: dict[str, Any] = field(default_factory=dict)


class Surface:
    """A mesh as arrays, with what several checks ask worked out once."""

    def __init__(self, mesh: bpy.types.Mesh, openings: Iterable[int] = ()) -> None:
        """
        :param openings: Vertices on the rims of openings that are meant, however small: a face's mouth.
        """
        self.mesh: bpy.types.Mesh = mesh
        self.meant: Array = np.array(list(openings), dtype=np.int64)
        self.verts: int = len(mesh.vertices)
        self.co: Array = self._read(mesh.vertices, "co", 3, np.float32).astype(np.float64)
        self.edges: Array = self._read(mesh.edges, "vertices", 2, np.int32)
        self.corner_vert: Array = self._read(mesh.loops, "vertex_index", 1, np.int32)
        self.corner_edge: Array = self._read(mesh.loops, "edge_index", 1, np.int32)
        self.start: Array = self._read(mesh.polygons, "loop_start", 1, np.int32)
        self.total: Array = self._read(mesh.polygons, "loop_total", 1, np.int32)
        self.normal: Array = self._read(mesh.polygons, "normal", 3, np.float32).astype(np.float64)
        self.area: Array = self._read(mesh.polygons, "area", 1, np.float32).astype(np.float64)
        self.faces: int = len(self.start)
        self.corner_face: Array = np.repeat(np.arange(self.faces), self.total)

    @staticmethod
    def _read(items: Any, name: str, width: int, kind: Any) -> Array:
        values = np.empty(len(items) * width, dtype=kind)
        items.foreach_get(name, values)
        return values.reshape(-1, width) if width > 1 else values

    @cached_property
    def corner_next(self) -> Array:
        """The vertex after each corner's, round its face."""
        after = np.arange(len(self.corner_vert)) + 1
        after[self.start + self.total - 1] = self.start
        return self.corner_vert[after]

    @cached_property
    def size(self) -> float:
        """The length of its bounding box's diagonal."""
        return float(np.linalg.norm(np.ptp(self.co, axis=0))) if self.verts else 0.0

    @cached_property
    def used(self) -> Array:
        """How many faces each edge has."""
        return np.bincount(self.corner_edge, minlength=len(self.edges))

    @cached_property
    def place(self) -> Array:
        """A number for where each vertex is: the same for those on the same spot."""
        step = max(self.size * 1e-6, 1e-7)
        rounded = np.round(self.co / step).astype(np.int64).astype(np.uint64)
        return np.unique((rounded * _MIX[:3]).sum(axis=1), return_inverse=True)[1].reshape(-1)

    def _line(self, corners: Array) -> Array:
        """A number for where the edge after each of these corners is, whichever way it goes."""
        a, b = self.place[self.corner_vert[corners]], self.place[self.corner_next[corners]]
        return np.minimum(a, b) * max(self.verts, 1) + np.maximum(a, b)

    @cached_property
    def part(self) -> Array:
        """The connected part each face is of, parts that only touch being joined."""
        label = components(int(self.place.max()) + 1 if self.verts else 0,
                           np.column_stack((self.place[self.edges[:, 0]], self.place[self.edges[:, 1]])))
        of = label[self.place[self.corner_vert[self.start]]] if self.faces else np.empty(0, dtype=np.int64)
        return np.unique(of, return_inverse=True)[1].reshape(-1)

    @cached_property
    def part_area(self) -> Array:
        return np.bincount(self.part, weights=self.area)

    @cached_property
    def open(self) -> Array:
        """The corners whose edge has no other face, nor one on the same spot."""
        rim = np.flatnonzero(self.used[self.corner_edge] == 1)
        rim = rim[~np.isin(self.corner_face[rim], self.copies)] if len(rim) else rim
        if not len(rim):
            return rim
        _, which, times = np.unique(self._line(rim), return_inverse=True, return_counts=True)
        return rim[(times[which] == 1) & (self.place[self.corner_vert[rim]] != self.place[self.corner_next[rim]])]

    @cached_property
    def rims(self) -> tuple[Array, Array, Array]:
        """
        Each open corner's rim (they meet end to end), and for each rim its area as a share of its part's, and how
        far the surface round it goes on in its plane: 1 round a hole in a wall, 0 at the end of a pipe.
        """
        corners = self.open
        a, b = self.place[self.corner_vert[corners]], self.place[self.corner_next[corners]]
        points, ends = np.unique(np.concatenate((a, b)), return_inverse=True)
        ends = ends.reshape(-1)
        n = len(corners)
        label = components(len(points), np.column_stack((ends[:n], ends[n:])))[ends[:n]]
        rim = np.unique(label, return_inverse=True)[1].reshape(-1)
        count = int(rim.max()) + 1 if n else 0
        p, q = self.co[self.corner_vert[corners]], self.co[self.corner_next[corners]]
        middle = _sums(rim, p, count) / np.maximum(np.bincount(rim, minlength=count), 1)[:, None]
        # Its corners all go the same way round, so their triangles add up to its area without being in order.
        vector = _sums(rim, np.cross(p - middle[rim], q - middle[rim]), count) * 0.5
        length = np.linalg.norm(q - p, axis=1)
        around = np.bincount(rim, weights=length, minlength=count)
        size = np.linalg.norm(vector, axis=1)
        along = np.abs(np.einsum("ij,ij->i", self.normal[self.corner_face[corners]], vector[rim])) * length
        level = np.bincount(rim, weights=along, minlength=count) / np.maximum(size * around, 1e-30)
        of = np.zeros(count, dtype=np.int64)
        of[rim] = self.part[self.corner_face[corners]]
        return rim, np.maximum(size, around ** 2 / 60.0) / np.maximum(self.part_area[of], 1e-30), level

    @cached_property
    def pairs(self) -> tuple[Array, Array, Array]:
        """The edges with just two faces, and the two corners along each."""
        order = np.argsort(self.corner_edge, kind="stable")
        first = np.searchsorted(self.corner_edge[order], np.flatnonzero(self.used == 2))
        return np.flatnonzero(self.used == 2), order[first], order[first + 1]

    @cached_property
    def bend(self) -> Array:
        """How far the two faces of each of ``pairs`` turn against each other, in radians."""
        _, a, b = self.pairs
        dot = np.einsum("ij,ij->i", self.normal[self.corner_face[a]], self.normal[self.corner_face[b]])
        return np.arccos(np.clip(dot, -1.0, 1.0))

    @cached_property
    def smooth(self) -> Array:
        return self._flags("sharp_face", self.faces) == 0

    @cached_property
    def sharp(self) -> Array:
        return self._flags("sharp_edge", len(self.edges)) != 0

    def _flags(self, name: str, count: int) -> Array:
        values = np.zeros(count, dtype=np.bool_)
        attribute = self.mesh.attributes.get(name)
        if attribute is not None and len(attribute.data) == count:
            attribute.data.foreach_get("value", values)  # pyright: ignore[reportAttributeAccessIssue]
        return values

    @cached_property
    def turned(self) -> tuple[Array, list[tuple[Array, Array, Array, bool]]]:
        """
        The faces that look the other way than those they are joined to, and the shells that look inwards all over:
        for each its faces, its lowest and highest corner, and whether it is closed.
        """
        _, a, b = self.pairs
        # Joined faces agree when they go along their shared edge in opposite directions.
        same = self.corner_vert[a] == self.corner_vert[b]
        fa, fb = self.corner_face[a], self.corner_face[b]
        n = self.faces
        # Two of each face, itself and turned over: what agrees is linked to the same, what does not to the other.
        links = np.concatenate((np.column_stack((fa + n * same, fb)), np.column_stack((fa + n * ~same, fb + n))))
        label = components(2 * n, links)
        up, down = label[:n], label[n:]
        whole = up != down  # else it has only one side, like a Moebius strip
        flip = up > down
        shell = np.unique(np.minimum(up, down), return_inverse=True)[1].reshape(-1)
        side = np.where(flip, -1.0, 1.0)
        count = int(shell.max()) + 1 if n else 0
        middle, low, high = self._shells(shell, count)
        volume = np.bincount(shell, weights=side * self._wedges(middle[shell]), minlength=count)
        area = np.bincount(shell, weights=self.area, minlength=count)
        rim = np.bincount(shell[self.corner_face[self.open]], minlength=count)
        gap = np.zeros(count)
        if len(self.open):
            which, share, _ = self.rims
            of = np.zeros(len(share), dtype=np.int64)
            of[which] = shell[self.corner_face[self.open]]
            gap = np.bincount(of, weights=share, minlength=count)
        clear = np.abs(volume) > np.where(rim == 0, 1e-7, 0.012) * area ** 1.5
        outward = np.where(volume >= 0.0, 1.0, -1.0)
        # An open sheet has no outside: there the few are wrong and not the many.
        votes = np.bincount(shell, weights=side * self.area, minlength=count)
        outward = np.where(clear & (gap < 0.25), outward, np.where(votes >= 0.0, 1.0, -1.0))
        agreed = np.abs(votes) > 0.999 * area
        # What a hollow thing has inside looks into the hollow.
        for i in np.flatnonzero((outward < 0.0) & clear & (rim == 0) & agreed):
            holds = (low < low[i]).all(axis=1) & (high > high[i]).all(axis=1) & (rim == 0)
            if (holds & (np.abs(volume) > np.abs(volume[i]))).any():
                outward[i] = -outward[i]
        wrong = whole & (side * outward[shell] < 0.0) & (self.area > 0.0)
        wrong[self.copies] = False
        within = np.flatnonzero(agreed & (np.bincount(shell, weights=wrong * self.area, minlength=count) > 0.5 * area))
        return np.flatnonzero(wrong & ~np.isin(shell, within)), [
            (np.flatnonzero(wrong & (shell == i)), low[i], high[i], bool(rim[i] == 0)) for i in within]

    def _shells(self, shell: Array, count: int) -> tuple[Array, Array, Array]:
        """The middle and the bounds of each of ``count`` shells of faces."""
        points, of = self.co[self.corner_vert], shell[self.corner_face]
        low, high = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
        np.minimum.at(low, of, points)
        np.maximum.at(high, of, points)
        return (low + high) / 2.0, low, high

    def _wedges(self, middle: Array) -> Array:
        """The volume between each face and a point, with its sign."""
        corner = self.co[self.corner_vert[self.start]] - middle if self.faces else np.empty((0, 3))
        return np.einsum("ij,ij->i", corner, self.normal) * self.area / 3.0

    # What is wrong, one check each.

    def loose(self) -> Found | None:
        held = np.zeros(self.verts, dtype=np.bool_)
        held[self.corner_vert] = True
        loose = np.flatnonzero(~held)
        wires = np.flatnonzero(self.used == 0)
        return Found("LOOSE", max(len(loose), len(wires)), "VERT", np.union1d(loose, self.edges[wires].ravel()))

    def zero_area(self) -> Found:
        thin = np.flatnonzero(self.area <= (self.size * 1e-6) ** 2)
        return Found("ZERO_AREA", len(thin), "FACE", thin)

    @cached_property
    def copies(self) -> Array:
        """The faces on the same corners as one before them, facing the same way."""
        # Two that face each other are where closed parts touch, or both sides of a leaf.
        corners = (self.place[self.corner_vert].astype(np.uint64) + np.uint64(1)) * _MIX[0]
        corners ^= corners >> np.uint64(29)
        corners *= _MIX[1]
        mixed = np.add.reduceat(corners ^ (corners >> np.uint64(32)), self.start) if self.faces else corners
        order = np.argsort(mixed, kind="stable")
        same = np.flatnonzero(mixed[order][1:] == mixed[order][:-1])
        a, b = order[same], order[same + 1]
        alike = np.einsum("ij,ij->i", self.normal[a], self.normal[b]) > 0.5
        return np.unique(b[alike & (self.total[a] == self.total[b]) & (self.area[b] > 0.0)])

    def doubled_faces(self) -> Found:
        return Found("DOUBLED_FACES", len(self.copies), "FACE", self.copies)

    def not_joined(self) -> Found:
        rim = np.flatnonzero(self.used[self.corner_edge] == 1)
        _, which, times = np.unique(self._line(rim), return_inverse=True, return_counts=True)
        apart = self.place[self.corner_vert[rim]] != self.place[self.corner_next[rim]]
        there = rim[(times[which] == 2) & apart & ~np.isin(self.corner_face[rim], self.copies)]
        return Found("NOT_JOINED", len(there) // 2, "EDGE", np.unique(self.corner_edge[there]))

    @cached_property
    def walls(self) -> Array:
        """The faces inside a shape: at all their edges two other faces meet."""
        most = np.ones(self.faces, dtype=np.bool_)
        most[self.corner_face[self.used[self.corner_edge] < 3]] = False
        return np.flatnonzero(most)

    def inside_faces(self) -> Found:
        return Found("INSIDE_FACES", len(self.walls), "FACE", self.walls)

    def branching(self) -> Found:
        many = np.flatnonzero(self.used > 2)
        if len(self.walls):  # those go with them
            many = np.setdiff1d(many, self.corner_edge[np.isin(self.corner_face, self.walls)])
        return Found("BRANCHING", len(many), "EDGE", many)

    def _holes(self) -> Array:
        """Which rims are holes."""
        rim, share, level = self.rims
        chosen = (share < _HOLE) & (level > 0.6)
        if len(self.meant) and len(rim):
            chosen[rim[np.isin(self.corner_vert[self.open], self.meant)]] = False
        return chosen

    def _of_rims(self, chosen: Array) -> Array:
        return np.unique(self.corner_edge[self.open[chosen[self.rims[0]]]])

    def holes(self) -> Found:
        chosen = self._holes()
        rim, share, _ = self.rims
        # In what is open elsewhere too, such as a sheet of water, a gap may be meant.
        part = np.zeros(len(share), dtype=np.int64)
        part[rim] = self.part[self.corner_face[self.open]]
        closed = ~np.isin(part[chosen], part[~chosen])
        return Found("HOLES", int(chosen.sum()), "EDGE", self._of_rims(chosen),
                     {"safe": bool((closed & (share[chosen] < _SURE)).all())})

    def openings(self) -> Found:
        """Every rim that is no hole: what keeps it from being a solid."""
        chosen = ~self._holes()
        return Found("OPEN", int(chosen.sum()), "EDGE", self._of_rims(chosen),
                     {"sheet": bool((self.rims[1][chosen] > 0.5).any())})

    def inside_out(self) -> Found:
        some, shells = self.turned
        hung = drawn_points(self.mesh)
        if hung is not None:  # what is drawn on a face: a mouth's inside is there to be looked into
            shells = [shell for shell in shells if not hung[self.corner_vert[self.start[shell[0]]]].all()]
        which = np.sort(np.concatenate([some, *(faces for faces, _, _, _ in shells)]))
        # An open one that looks inwards all over may be a room.
        return Found("INSIDE_OUT", len(which), "FACE", which,
                     {"safe": all(closed for _, _, _, closed in shells), "some": some, "shells": shells})

    def stray(self) -> Found:
        area = self.part_area
        if len(area) < 2 or area.max() < 0.5 * area.sum():
            return Found("STRAY", 0)
        small = np.flatnonzero(area < 0.004 * area.sum())
        rest = np.flatnonzero(~np.isin(self.part, small))
        if not len(small) or len(small) > 2000 or len(rest) > 500_000:
            return Found("STRAY", 0)
        corners = [self.corner_vert[a:a + n].tolist() for a, n in zip(self.start[rest], self.total[rest], strict=True)]
        tree = BVHTree.FromPolygons(self.co.tolist(), corners)
        far: list[int] = []
        for i in small:
            own = self.co[np.unique(self.corner_vert[self.part[self.corner_face] == i])]
            reach = float(np.linalg.norm(np.ptp(own, axis=0)))
            if tree.find_nearest(own.mean(axis=0), reach + 0.03 * self.size)[0] is None:
                far.append(int(i))
        return Found("STRAY", len(far), "FACE", np.flatnonzero(np.isin(self.part, far)))

    def blurred_corners(self) -> Found:
        if self.mesh.has_custom_normals:  # it was said how each corner shades
            return Found("BLURRED_CORNERS", 0)
        edges, a, b = self.pairs
        smooth = self.smooth[self.corner_face[a]] & self.smooth[self.corner_face[b]]
        bad = edges[smooth & ~self.sharp[edges] & (self.bend > _CORNER) & (self.bend < math.pi - 0.02)]
        length = np.linalg.norm(self.co[self.edges[bad, 0]] - self.co[self.edges[bad, 1]], axis=1).sum()
        # A fold in a face or a cloth is meant: only long corners between large sides are not.
        share = self.area[self.corner_face[np.isin(self.corner_edge, bad)]]
        large = len(bad) > 0 and share.mean() > 0.004 * self.area.sum() and length > 0.5 * self.size
        return Found("BLURRED_CORNERS", len(bad) if large else 0, "EDGE", bad)

    def faceted(self) -> Found:
        edges, a, b = self.pairs
        flat = ~self.smooth[self.corner_face[a]] & ~self.smooth[self.corner_face[b]]
        curved = flat & (self.bend > 0.01) & (self.bend < _CURVED)
        enough = self.faces >= 300 and curved.sum() > 0.6 * len(edges) and not self.smooth.any()
        return Found("FACETED", int(curved.sum()) if enough else 0)

    def unused_slots(self) -> Found:
        slots = self._read(self.mesh.polygons, "material_index", 1, np.int32)
        unused = [i for i in range(len(self.mesh.materials)) if i not in np.unique(slots)]
        return Found("UNUSED_SLOTS", len(unused) if len(self.mesh.materials) > 1 else 0, data={"slots": unused})


#: How each check of a mesh is made.
MESH_CHECKS: dict[str, Any] = {
    "LOOSE": Surface.loose, "ZERO_AREA": Surface.zero_area, "DOUBLED_FACES": Surface.doubled_faces,
    "NOT_JOINED": Surface.not_joined, "INSIDE_FACES": Surface.inside_faces, "BRANCHING": Surface.branching,
    "HOLES": Surface.holes, "OPEN": Surface.openings, "INSIDE_OUT": Surface.inside_out, "STRAY": Surface.stray,
    "BLURRED_CORNERS": Surface.blurred_corners, "FACETED": Surface.faceted, "UNUSED_SLOTS": Surface.unused_slots,
}
