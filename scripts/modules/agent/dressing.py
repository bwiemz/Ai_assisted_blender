# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Set dressing: where props can go among mesh objects (``candidates``: table tops, the floor along
walls, room corners, walls at hand height and ceilings, Poisson-disc spaced, in world space),
props put there by rules (``place``: counts or densities, clusters, alignment, linked duplicates
that overlap nothing), and moss, dirt, wet and snow masks (``blend_mask``) written as colour
attributes for ``texture.layers``' ``VERTEX_COLOR`` masks.

Typical use::

    tops = agent.dressing.candidates([room, table], "TOP")
    agent.dressing.place({"cup": cup}, tops, [{"prop": "cup", "count": 6, "align": "RANDOM_YAW"}])
    agent.dressing.blend_mask(rock, "MOSS")  # a "blend_moss" attribute; its R channel is the weight
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain, product
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Vector, kdtree
from mathutils.bvhtree import BVHTree

from ._links import components as _components
from ._numbers import number, real, shown, whole
from ._surface import world_matrix
from .shapes.core import choice, flag

__all__ = ("ALIGNS", "KINDS", "MASK_KINDS", "Candidate", "blend_mask", "candidates", "place")

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]

#: Where ``candidates`` looks: upward faces over the floor, the floor along walls, the floor in
#: inside corners, walls at hand height, and downward faces high over the floor.
KINDS = ("TOP", "FLOOR_WALL", "CORNER", "WALL", "CEILING")
#: How ``place`` turns a prop: along the surface's frame, upright with its front (-Y) away from
#: the wall, or along the surface turned about its normal at random.
ALIGNS = ("SURFACE", "WALL", "RANDOM_YAW")
#: The masks ``blend_mask`` writes.
MASK_KINDS = ("MOSS", "DIRT", "WET", "SNOW")

_UP = 0.9  # a face whose normal's z is at least this faces up (25 degrees), at most minus this down
_SIDE = 0.1  # a face whose normal's z is within this of 0 is a wall
_LEVEL = 0.05  # metres: upward faces this near the floor are the floor
_ROOM = 0.3  # metres free a TOP needs above it and a WALL in front of it
_WALL_HEIGHT = 1.0  # metres: walls are vertical surfaces at least this tall
_HAND = 1.2  # metres over the floor: WALL candidates' height
_CEILING = 2.0  # metres over the floor: CEILING candidates are at least this high
_CORNER = math.cos(math.radians(30.0))  # two walls whose directions part by more than 30 degrees meet in a corner
_DARTS = 3.0  # random points thrown per spacing squared of surface (per spacing of a wall's line)
_MOST_DARTS = 2_000_000
_MOST_PROPS = 100_000
_MOST_SIZE = 1e6  # metres
_GAP = 0.002  # metres: boxes nearer than this touch without overlapping
_MOST_REACH = 10.0  # metres: the farthest from a wall FLOOR_WALL and CORNER candidates go
_DEPTH = 8  # collections showing collections: how deep a prop's bounds look
_AROUND = tuple(product((-1, 0, 1), repeat=3))  # a grid cell and its neighbours
_BACKED = ("FLOOR_WALL", "CORNER")  # candidates whose props stand against what is behind them
_LOOK = 0.05  # metres over the floor: where a prop by a wall looks back for it
_STEPS = 16  # steps out, across a prop's depth, to clear a corner's other wall
_HALVES = 8  # then halvings back toward it
_OUT = ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0))  # up and across
_LEVEL_WITH = 1e-4  # metres: faces this near a ray's hit lie level with the one it met
_RAYS = 12  # occlusion rays per vertex
_LIFT = 1e-4  # metres: rays start this far off the surface
_CREVICE = 1.0  # metres: the farthest MOSS, DIRT and WET look for crevices unless told
_ON = 1e-4  # metres: a point this little behind a face is on it (the BVH's float32 points)
_SLACK = 0.01  # metres a ray back to a FLOOR_WALL candidate's wall looks past its wall_distance
_LEAST_NOISE = 1e-4  # metres: blend_mask's least noise feature (0 is none)
_VECTORS = ("position", "normal", "tangent")
_ACROSS = 0.25  # metres: rays at most this far apart look for the wall behind a prop backed against it
_MOST_ACROSS = 32  # and at most this many
_INSET = 0.02  # metres: from this far inside the prop's back
_BACKING = 0.1  # metres: they meet the wall this near behind it
_EDGE = 0.01  # metres: the outer ones this far in from its sides


@dataclass(frozen=True)
class Candidate:
    """
    A place a prop can go, in world space: on the surface of ``object`` (its name), ``normal``
    out of the surface, ``tangent`` along it (along the wall for walls and the floor beside them,
    such that normal x tangent points up a wall or away from it), of ``kind`` (one of ``KINDS``).
    ``area`` is the surface area in square metres it stands for: the area searched, shared among
    the candidates found on it (``place``'s densities count by it). ``wall_distance``, on
    FLOOR_WALL and CORNER candidates from ``candidates``, is how near a wall they were found: on a
    FLOOR_WALL one ``place`` looks back for the wall that far (None: past the prop's reach and
    10 m more).
    """

    position: tuple[float, float, float]
    normal: tuple[float, float, float]
    tangent: tuple[float, float, float]
    object: str
    kind: str
    area: float = 0.0
    wall_distance: float | None = None


# -- Gathering surfaces ----------------------------------------------------------------------------


def _objects(value: object) -> list[bpy.types.Object]:
    if isinstance(value, bpy.types.Object):
        given: list[object] = [value]
    elif isinstance(value, bpy.types.Collection):
        given = [obj for obj in value.all_objects if obj.type == 'MESH']
    elif isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise TypeError(f"objects must be a mesh object, a collection or a list of mesh objects, not {shown(value)}")
    else:
        given = list(value)
    found: list[bpy.types.Object] = []
    for item in given:
        obj = bpy.data.objects.get(item) if isinstance(item, str) else item
        if not isinstance(obj, bpy.types.Object) or obj.type != 'MESH':
            raise TypeError(f"objects must hold mesh objects (or their names), not {shown(item)}")
        if obj not in found:
            found.append(obj)
    if not found:
        raise ValueError("objects holds no mesh objects")
    return found


@dataclass
class _Surfaces:
    """World triangles of the objects: corners (T, 3, 3), unit normals, areas, owners, kinds of face."""

    corners: Floats
    normals: Floats
    areas: Floats
    owner: Ints
    names: list[str]
    facing: Ints  # 1 up, -1 down, 2 a wall (tall enough), 0 none (or on a surface under min_area)

    def tree(self, keep: npt.NDArray[np.bool_] | None = None) -> BVHTree | None:
        tris = self.corners if keep is None else self.corners[keep]
        if not len(tris):
            return None
        return BVHTree.FromPolygons(tris.reshape(-1, 3).tolist(), np.arange(len(tris) * 3).reshape(-1, 3).tolist(),
                                    all_triangles=True)


def _surfaces(objs: Sequence[bpy.types.Object], min_area: float) -> _Surfaces:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    parts: list[tuple[Floats, Floats, Ints]] = []
    for obj in objs:
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        assert mesh is not None  # a mesh object always gives one
        try:
            co = np.zeros(len(mesh.vertices) * 3)
            mesh.vertices.foreach_get("co", co)
            mesh.calc_loop_triangles()
            tris = np.zeros(len(mesh.loop_triangles) * 3, dtype=np.int64)
            mesh.loop_triangles.foreach_get("vertices", tris)
            faces = np.zeros(len(mesh.loop_triangles), dtype=np.int64)
            mesh.loop_triangles.foreach_get("polygon_index", faces)
            corner_edges = np.zeros(len(mesh.loops), dtype=np.int64)
            mesh.loops.foreach_get("edge_index", corner_edges)
            totals = np.zeros(len(mesh.polygons), dtype=np.int64)
            mesh.polygons.foreach_get("loop_total", totals)
            starts = np.zeros(len(mesh.polygons), dtype=np.int64)
            mesh.polygons.foreach_get("loop_start", starts)
        finally:
            evaluated.to_mesh_clear()
        matrix = np.array(evaluated.matrix_world, dtype=np.float64)
        world = co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
        corners = world[tris.reshape(-1, 3)]
        area_vectors = 0.5 * np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        if np.linalg.det(matrix[:3, :3]) < 0.0:  # a mirroring transform: the winding no longer faces out
            area_vectors = -area_vectors
        polygons = len(totals)
        face_vectors = np.zeros((polygons, 3))
        np.add.at(face_vectors, faces, area_vectors)
        face_areas = np.linalg.norm(face_vectors, axis=1)
        nz = face_vectors[:, 2] / np.maximum(face_areas, 1e-300)
        facing = np.where(face_areas <= 1e-12, 0, np.where(nz >= _UP, 1, np.where(nz <= -_UP, -1,
                                                                                  np.where(np.abs(nz) <= _SIDE, 2, 0))))
        # Surfaces: faces of one facing joined across shared edges; small ones give nothing.
        corner_faces = np.zeros(len(corner_edges), dtype=np.int64)
        corner_faces[np.repeat(starts, totals) + _offsets(totals)] = np.repeat(np.arange(polygons), totals)
        order = np.argsort(corner_edges, kind="stable")
        same = corner_edges[order][1:] == corner_edges[order][:-1]
        a, b = corner_faces[order][:-1][same], corner_faces[order][1:][same]
        joined = (facing[a] == facing[b]) & (facing[a] != 0)
        labels = _components(polygons, np.column_stack((a[joined], b[joined])))
        surface_area = np.bincount(labels, weights=face_areas, minlength=polygons)
        low, high = np.full(polygons, np.inf), np.full(polygons, -np.inf)
        np.minimum.at(low, labels[faces], corners[:, :, 2].min(axis=1))
        np.maximum.at(high, labels[faces], corners[:, :, 2].max(axis=1))
        keep = (surface_area[labels] >= min_area) & ((facing != 2) | (high[labels] - low[labels] >= _WALL_HEIGHT))
        facing = np.where(keep, facing, 0)
        tri_areas = np.linalg.norm(area_vectors, axis=1)
        normals = area_vectors / np.maximum(tri_areas, 1e-300)[:, None]
        parts.append((corners, np.c_[normals, tri_areas], facing[faces]))
    names = [obj.name for obj in objs]
    return _Surfaces(
        corners=np.concatenate([p[0] for p in parts]).reshape(-1, 3, 3),
        normals=np.concatenate([p[1][:, :3] for p in parts]).reshape(-1, 3),
        areas=np.concatenate([p[1][:, 3] for p in parts]),
        owner=np.concatenate([np.full(len(p[0]), k, dtype=np.int64) for k, p in enumerate(parts)]),
        names=names,
        facing=np.concatenate([p[2] for p in parts]).astype(np.int64),
    )


def _offsets(totals: Ints) -> Ints:
    """0, 1, ... within each run of ``totals``."""
    if not len(totals):
        return np.zeros(0, dtype=np.int64)
    ends = np.cumsum(totals)
    return np.arange(int(ends[-1])) - np.repeat(ends - totals, totals)


# -- Candidates ------------------------------------------------------------------------------------


def _darts(corners: Floats, areas: Floats, count: int, rng: np.random.Generator) -> tuple[Floats, Ints]:
    """``count`` random points on the triangles, by area: (points, triangle of each)."""
    which = rng.choice(len(corners), size=count, p=areas / areas.sum())
    r1, r2 = np.sqrt(rng.random(count)), rng.random(count)
    tri = corners[which]
    points = (1.0 - r1)[:, None] * tri[:, 0] + (r1 * (1.0 - r2))[:, None] * tri[:, 1] + (r1 * r2)[:, None] * tri[:, 2]
    return points, which


def _crossings(corners: Floats, height: float) -> tuple[Floats, Floats, Ints]:
    """Where triangles cross the plane z = height: segments' starts, ends and triangles."""
    starts: list[Floats] = []
    ends: list[Floats] = []
    which: list[int] = []
    for k, tri in enumerate(corners):
        found: list[Floats] = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            zi, zj = float(tri[i, 2]), float(tri[j, 2])
            if (zi - height) * (zj - height) <= 0.0 and zi != zj:
                found.append(tri[i] + (tri[j] - tri[i]) * ((height - zi) / (zj - zi)))
        if len(found) >= 2:
            pairs = [(p, q) for n, p in enumerate(found) for q in found[n + 1:]]
            p, q = max(pairs, key=lambda pq: float(np.linalg.norm(pq[1] - pq[0])))
            if float(np.linalg.norm(q - p)) > 1e-9:
                starts.append(p)
                ends.append(q)
                which.append(k)
    if not which:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, dtype=np.int64)
    return np.array(starts), np.array(ends), np.array(which, dtype=np.int64)


def _spaced(points: Floats, spacing: float) -> Ints:
    """
    Indices of the points kept by dart throwing in order: each stays unless one already kept is
    nearer than ``spacing``. A grid of cells ``spacing`` across lists the kept points in each, so a
    test looks at the 3 x 3 x 3 cells around.
    """
    if not len(points):
        return np.zeros(0, dtype=np.int64)
    cells = np.floor((points - points.min(axis=0)) / spacing).astype(np.int64) + 1
    ny, nz = int(cells[:, 1].max()) + 2, int(cells[:, 2].max()) + 2
    keys = ((cells[:, 0] * ny + cells[:, 1]) * nz + cells[:, 2]).tolist()
    around = [(dx * ny + dy) * nz + dz for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
    limit = spacing * spacing
    xs, ys, zs = points[:, 0].tolist(), points[:, 1].tolist(), points[:, 2].tolist()
    grid: dict[int, list[int]] = {}
    kept: list[int] = []
    for index, key in enumerate(keys):
        x, y, z = xs[index], ys[index], zs[index]
        clear = True
        for offset in around:
            near = grid.get(key + offset)
            if near is not None:
                for other in near:
                    if (xs[other] - x) ** 2 + (ys[other] - y) ** 2 + (zs[other] - z) ** 2 < limit:
                        clear = False
                        break
                if not clear:
                    break
        if clear:
            grid.setdefault(key, []).append(index)
            kept.append(index)
    return np.array(kept, dtype=np.int64)


def _horizontal(vectors: Floats) -> Floats:
    flat = vectors.copy()
    flat[:, 2] = 0.0
    return flat / np.maximum(np.linalg.norm(flat, axis=1), 1e-12)[:, None]


def _along(normals: Floats) -> Floats:
    """A tangent per normal: world X laid into the surface (world Y where X is the normal)."""
    axis = np.where((np.abs(normals[:, 0]) > 0.9)[:, None], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0])
    tangent = axis - normals * np.sum(axis * normals, axis=1)[:, None]
    return tangent / np.linalg.norm(tangent, axis=1)[:, None]


def candidates(objects: bpy.types.Object | bpy.types.Collection | Sequence[bpy.types.Object | str], kind: str, *,
               floor_z: float | None = None, min_area: float = 0.04, spacing: float = 0.3,
               wall_distance: float = 0.3, seed: int = 0) -> list[Candidate]:
    """
    Places for props on the objects' surfaces (evaluated, in world space), Poisson-disc spaced:
    no two nearer than ``spacing``. Faces count as up within 25 degrees of +Z, down within 25 of
    -Z and as walls within 6 degrees of vertical; faces of a kind joined by edges make a surface,
    and surfaces under ``min_area`` (walls under 1 m tall) are left out. The floor is at
    ``floor_z``, else the lowest upward face. Only mesh objects are read: collection instances
    (``kit.assemble``'s cells) are not, so make them real first
    (``bpy.ops.object.duplicates_make_real``). By ``kind``:

    - ``TOP``: upward faces over the floor with 0.3 m free above.
    - ``FLOOR_WALL``: the floor within ``wall_distance`` of a wall; the tangent runs along the
      wall and normal x tangent points away from it.
    - ``CORNER``: the floor within ``wall_distance`` of two walls whose directions part by over
      30 degrees (inside corners); normal x tangent points out of the corner.
    - ``WALL``: walls 1.2 m over the floor with 0.3 m free in front; normal x tangent points up.
    - ``CEILING``: downward faces at least 2 m over the floor.

    :param objects: Mesh objects (or their names), or a collection of them.
    :param kind: One of ``KINDS``.
    :param floor_z: The floor's height in metres; None finds it.
    :param min_area: The least surface area in square metres to look on.
    :param spacing: The least distance in metres between candidates.
    :param wall_distance: How near a wall, in metres (at most 10), FLOOR_WALL and CORNER
        candidates are.
    :param seed: Random seed: the same seed and objects give the same candidates.
    :return: The candidates, in no particular order.
    :raises TypeError: For objects that are not mesh objects, or arguments of the wrong type.
    :raises ValueError: For an unknown kind, values out of range, or a spacing so small for the
        surfaces that over 2,000,000 points would be tried.
    """
    objs = _objects(objects)
    look = cast(str, choice(kind, "kind", KINDS))
    floor_at = None if floor_z is None else number(floor_z, "floor_z", low=-_MOST_SIZE, high=_MOST_SIZE)
    least = number(min_area, "min_area", low=0.0, high=_MOST_SIZE)
    step = number(spacing, "spacing", low=0.0, high=_MOST_SIZE, above=True)
    reach = number(wall_distance, "wall_distance", low=0.0, high=_MOST_REACH, above=True)
    rng = np.random.default_rng(whole(seed, "seed", low=0))
    found = _surfaces(objs, least)
    centres_z = found.corners[:, :, 2].mean(axis=1)
    up, down, wall = found.facing == 1, found.facing == -1, found.facing == 2
    if floor_at is None:
        floor_at = float(centres_z[up].min()) if up.any() else float(found.corners[:, :, 2].min()) \
            if len(found.corners) else 0.0
    if look == "TOP":
        chosen = up & (centres_z > floor_at + _LEVEL)
    elif look in ("FLOOR_WALL", "CORNER"):
        chosen = up & (np.abs(centres_z - floor_at) <= _LEVEL)
    elif look == "CEILING":
        chosen = down & (centres_z >= floor_at + _CEILING)
    else:
        chosen = wall
    if look == "WALL":
        starts, ends, tris = _crossings(found.corners[chosen], floor_at + _HAND)
        lengths = np.linalg.norm(ends - starts, axis=1)
        total = float(lengths.sum())
        count = _darts_for(total, step, 1)
        searched = float(found.areas[np.flatnonzero(chosen)[tris]].sum()) if len(tris) else 0.0
        if count:
            pick = rng.choice(len(tris), size=count, p=lengths / total)
            t = rng.random(count)
            points = starts[pick] + (ends[pick] - starts[pick]) * t[:, None]
            which = np.flatnonzero(chosen)[tris[pick]]
        else:
            points, which = np.zeros((0, 3)), np.zeros(0, dtype=np.int64)
    else:
        searched = float(found.areas[chosen].sum())
        count = _darts_for(searched, step, 2)
        if count:
            points, picked = _darts(found.corners[chosen], found.areas[chosen], count, rng)
            which = np.flatnonzero(chosen)[picked]
        else:
            points, which = np.zeros((0, 3)), np.zeros(0, dtype=np.int64)
    normals = found.normals[which]
    tangents = _along(normals) if len(which) else np.zeros((0, 3))
    thrown = len(points)
    keep = np.ones(thrown, dtype=np.bool_)
    if look in ("TOP", "WALL") and thrown:
        tree = found.tree()
        assert tree is not None
        ahead = np.tile([0.0, 0.0, 1.0], (thrown, 1)) if look == "TOP" else normals
        for k in range(thrown):
            start = Vector(points[k] + ahead[k] * _LIFT)
            hit, *_rest = tree.ray_cast(start, Vector(ahead[k]), _ROOM)
            keep[k] = hit is None
        if look == "WALL":
            tangents = np.cross([0.0, 0.0, 1.0], normals)
            tangents /= np.maximum(np.linalg.norm(tangents, axis=1), 1e-12)[:, None]
    elif look in ("FLOOR_WALL", "CORNER") and thrown:
        walls = found.tree(wall)
        away = np.zeros((thrown, 3))
        keep[:] = False
        if walls is not None:
            wall_normals = found.normals[wall]
            for k in range(thrown):
                direction = _wall_direction(walls, wall_normals, points[k], reach, look == "CORNER")
                if direction is not None:
                    keep[k] = True
                    away[k] = direction
        tangents = np.cross(away, normals)
        tangents /= np.maximum(np.linalg.norm(tangents, axis=1), 1e-12)[:, None]
    passed = np.flatnonzero(keep)
    spaced = passed[_spaced(points[passed], step)]
    share = searched * (len(passed) / thrown) / len(spaced) if len(spaced) else 0.0
    backing = reach if look in _BACKED else None
    return [Candidate(position=_triple(points[k]), normal=_triple(normals[k]), tangent=_triple(tangents[k]),
                      object=found.names[int(found.owner[which[k]])], kind=look, area=share,
                      wall_distance=backing) for k in spaced]


def _darts_for(amount: float, spacing: float, power: int) -> int:
    """Points to try over ``amount`` metres (``power`` 1) or square metres (2) at ``spacing``."""
    if amount <= 0.0:
        return 0
    count = _DARTS * amount
    for _ in range(power):
        count /= spacing  # one at a time: spacing squared can be 0
    if not count <= _MOST_DARTS:  # also infinity
        raise ValueError(f"spacing: {spacing:g} m over these surfaces would try {count:.3g} points, over "
                         f"{_MOST_DARTS}; use a larger spacing or fewer objects")
    return math.ceil(count)


def _triple(values: Floats) -> tuple[float, float, float]:
    return float(values[0]), float(values[1]), float(values[2])


def _wall_direction(walls: BVHTree, normals: Floats, point: Floats, reach: float, corner: bool) -> Floats | None:
    """
    The horizontal direction away from the wall within ``reach`` of ``point``; for a corner, out
    of a corner of two walls facing it (a foot square to each, their directions over 30 degrees
    apart). None where there is none, or where the point is behind the wall face nearest it:
    inside a wall, as a floor running under the walls is.
    """
    if not corner:
        near, _normal, index, _distance = walls.find_nearest(point.tolist(), reach)
        if near is None:  # nothing within reach
            return None
        offset = point - np.array(near)
        offset[2] = 0.0
        if float(offset @ _horizontal(normals[index][None])[0]) < -_ON:
            return None
        return _away(point, np.array(near), normals[index], 0.999)
    hits = walls.find_nearest_range(point.tolist(), reach)
    if len(hits) < 2:
        return None
    near = np.array([(co.x, co.y, co.z) for co, *_rest in hits], dtype=np.float64)
    wall = _horizontal(normals[[hit[2] for hit in hits]])
    offset = point - near
    offset[:, 2] = 0.0
    front = np.sum(offset * wall, axis=1) >= -_ON  # the point is before the face, not behind it
    if not front[int(np.argmin([hit[3] for hit in hits]))]:
        return None  # behind the wall face nearest it: inside the wall
    length = np.linalg.norm(offset, axis=1)
    direction = np.where((length < 1e-9)[:, None], wall, offset / np.maximum(length, 1e-9)[:, None])
    agree = np.sum(direction * wall, axis=1)  # as _away, for all the hits at once
    direction = np.where((np.abs(agree) >= 0.99)[:, None], np.copysign(1.0, agree)[:, None] * wall, direction)
    faced = front & (np.abs(np.sum(direction * wall, axis=1)) > 1.0 - 1e-9)  # square to a wall it faces: a side
    sides = np.unique(np.round(direction[faced], 6), axis=0)  # one per wall direction, not per triangle
    if len(sides) < 2:
        return None
    apart = sides @ sides.T
    bisectors = sides[:, None] + sides[None]
    sizes = np.linalg.norm(bisectors, axis=2)
    ok = np.triu(np.ones(apart.shape, dtype=np.bool_), 1) & (apart <= _CORNER) & (sizes > 1e-9)
    if not ok.any():
        return None
    first, second = np.unravel_index(int(np.argmin(np.where(ok, apart, np.inf))), apart.shape)
    return bisectors[first, second] / sizes[first, second]


def _away(point: Floats, near: Floats, normal: Floats, square: float) -> Floats:
    """
    The horizontal direction from a wall's nearest point to ``point``: the wall's own normal
    (turned toward the point) where the two agree within ``square`` (the BVH's float32 points are
    coarser), else the direction itself; the normal for a point on the wall.
    """
    offset = point - near
    offset[2] = 0.0
    length = float(np.linalg.norm(offset))
    wall = _horizontal(normal[None])[0]
    if length < 1e-9:
        return wall
    direction = offset / length
    agree = float(np.dot(direction, wall))
    return np.copysign(1.0, agree) * wall if abs(agree) >= square else direction


# -- Placing props ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Rule:
    prop: str
    count: int | None
    density: float | None
    kinds: tuple[str, ...]
    cluster: float
    align: str
    scale: tuple[float, float]


_RULE_KEYS = ("prop", "count", "density", "kinds", "cluster", "align", "scale")


def _rule(value: object, k: int, props: Mapping[str, bpy.types.Object]) -> _Rule:
    where = f"rules[{k}]"
    if not isinstance(value, Mapping):
        raise TypeError(f"{where} must be a dict, not {shown(value)}")
    rule = cast(Mapping[object, object], value)
    unknown = [key for key in rule if key not in _RULE_KEYS]
    if unknown:
        raise ValueError(f"{where} has unknown keys {unknown!r}; known are {', '.join(_RULE_KEYS)}")
    prop = rule.get("prop")
    if not isinstance(prop, str) or prop not in props:
        raise ValueError(f"{where}.prop must name one of the props ({', '.join(props)}), not {shown(prop)}")
    if ("count" in rule) == ("density" in rule):
        raise ValueError(f"{where} needs one of count and density, not {'both' if 'count' in rule else 'neither'}")
    count = whole(rule["count"], f"{where}.count", low=0, high=_MOST_PROPS) if "count" in rule else None
    density = number(rule["density"], f"{where}.density", low=0.0, high=1e4) if "density" in rule else None
    kinds_value = rule.get("kinds", KINDS)
    if isinstance(kinds_value, (str, bytes)) or not isinstance(kinds_value, Sequence):
        raise TypeError(f"{where}.kinds must be a list of kinds, not {shown(kinds_value)}")
    kinds = tuple(cast(str, choice(item, f"{where}.kinds", KINDS)) for item in kinds_value)
    cluster = number(rule.get("cluster", 0.0), f"{where}.cluster", low=0.0, high=_MOST_SIZE)
    align = cast(str, choice(rule.get("align", "SURFACE"), f"{where}.align", ALIGNS))
    scale_value = rule.get("scale", (1.0, 1.0))
    if isinstance(scale_value, (str, bytes)) or not isinstance(scale_value, Sequence) \
            or len(scale_value) != 2:
        raise TypeError(f"{where}.scale must be [lowest, highest], not {shown(scale_value)}")
    low, high = (number(item, f"{where}.scale", low=0.0, high=1e4, above=True)
                 for item in scale_value)
    if low > high:
        raise ValueError(f"{where}.scale must go from low to high, not {shown(scale_value)}")
    return _Rule(prop, count, density, kinds, cluster, align, (low, high))


def _props(value: object) -> dict[str, bpy.types.Object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"props must be a dict of names to objects, not {shown(value)}")
    found: dict[str, bpy.types.Object] = {}
    for name, obj in cast(Mapping[object, object], value).items():
        if not isinstance(name, str) or not isinstance(obj, bpy.types.Object):
            raise TypeError(f"props must map names to objects, not {shown(name)}: {shown(obj)}")
        found[name] = obj
    return found


def _spots(value: object) -> list[Candidate]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"candidates must be a list of Candidate, not {shown(value)}")
    spots = list(value)
    for k, spot in enumerate(spots):
        if not isinstance(spot, Candidate):
            raise TypeError(f"candidates must hold Candidate (from candidates()), not {shown(spot)}")
        for name in _VECTORS:
            given = cast(object, getattr(spot, name))
            if isinstance(given, (str, bytes)) or not isinstance(given, (Sequence, np.ndarray)) or len(given) != 3 \
                    or not all(real(item) for item in cast(Sequence[object], given)):
                raise TypeError(f"candidates[{k}].{name} must be 3 numbers, not {shown(given)}")
        if not real(spot.area) or (spot.wall_distance is not None and not real(spot.wall_distance)):
            raise TypeError(f"candidates[{k}]: area and wall_distance must be numbers")
        if spot.kind not in KINDS:
            raise ValueError(f"candidates[{k}].kind must be one of {', '.join(KINDS)}, not {shown(spot.kind)}")
    found = cast(list[Candidate], spots)
    try:
        values = np.array([(*spot.position, *spot.normal, *spot.tangent) for spot in found],
                          dtype=np.float64).reshape(-1, 9)
        sizes = np.array([(spot.area, 1.0 if spot.wall_distance is None else spot.wall_distance) for spot in found],
                         dtype=np.float64).reshape(-1, 2)
    except OverflowError:
        raise ValueError("candidates: a number is too large for a float") from None
    bad = np.argwhere(~(np.abs(values) <= _MOST_SIZE))  # nan fails every comparison
    if len(bad):
        k, j = (int(i) for i in bad[0])
        raise ValueError(f"candidates[{k}].{_VECTORS[j // 3]} must be finite and within {_MOST_SIZE:g} m, not "
                         f"{shown(getattr(found[k], _VECTORS[j // 3]))}")
    wrong = np.flatnonzero(~((sizes[:, 0] >= 0.0) & (sizes[:, 0] <= _MOST_SIZE**2) & (sizes[:, 1] > 0.0)
                             & (sizes[:, 1] <= _MOST_REACH)))
    if len(wrong):
        k = int(wrong[0])
        raise ValueError(f"candidates[{k}]: area must be from 0 to {_MOST_SIZE**2:g} and wall_distance over 0 and at "
                         f"most {_MOST_REACH:g}, not {shown(found[k].area)} and {shown(found[k].wall_distance)}")
    return found


@dataclass(frozen=True)
class _Box:
    centre: Floats
    axes: Floats  # rows: unit axes
    half: Floats


def _overlap(a: _Box, b: _Box) -> bool:
    """Whether two oriented boxes overlap (separating axis test: face axes first, cross axes as needed)."""
    between = b.centre - a.centre
    for axis in chain(a.axes, b.axes, (np.cross(x, y) for x in a.axes for y in b.axes)):
        size = float(np.linalg.norm(axis))
        if size < 1e-9:
            continue
        unit = axis / size
        reach = float(np.sum(a.half * np.abs(a.axes @ unit)) + np.sum(b.half * np.abs(b.axes @ unit)))
        if abs(float(between @ unit)) > reach:
            return False
    return True


def _bounds(obj: bpy.types.Object, depth: int = 0) -> Floats:
    """
    The 8 corners of what an object shows, in its own space: its ``bound_box``, or for an empty
    showing a collection, the box around the collection's objects (and what they show in turn).
    """
    group = obj.instance_collection if obj.instance_type == 'COLLECTION' else None
    if group is not None and depth < _DEPTH:
        offset = np.array(group.instance_offset, dtype=np.float64)
        found: list[Floats] = []
        for part in group.all_objects:
            matrix = np.array(part.matrix_world, dtype=np.float64)
            found.append(_bounds(part, depth + 1) @ matrix[:3, :3].T + matrix[:3, 3] - offset)
        if found:
            low, high = np.concatenate(found).min(axis=0), np.concatenate(found).max(axis=0)
            return np.array([(x, y, z) for x in (low[0], high[0]) for y in (low[1], high[1])
                             for z in (low[2], high[2])])
    return np.array([tuple(corner) for corner in obj.bound_box], dtype=np.float64)


class _Boxes:
    """The boxes placed so far, binned in a grid of cells as wide as the two widest, to test a box against its neighbours."""

    def __init__(self, widest: float) -> None:
        self.cell: float = max(2.0 * widest, 1e-3)
        self.bins: dict[tuple[int, int, int], list[_Box]] = {}

    def _key(self, centre: Floats) -> tuple[int, int, int]:
        x, y, z = (int(value) for value in np.floor(centre / self.cell))
        return x, y, z

    def add(self, box: _Box) -> None:
        self.bins.setdefault(self._key(box.centre), []).append(box)

    def hits(self, box: _Box) -> bool:
        x, y, z = self._key(box.centre)
        radius = float(np.linalg.norm(box.half))
        for dx, dy, dz in _AROUND:
            for other in self.bins.get((x + dx, y + dy, z + dz), ()):
                apart = float(np.linalg.norm(other.centre - box.centre))
                if apart <= radius + float(np.linalg.norm(other.half)) and _overlap(box, other):
                    return True
        return False


class _Scene:
    """
    The scene's visible meshes, instances included, but the props' (and what they show), in world
    space (a mirrored one's triangles wound back, so their normals keep facing out): triangles and
    points to test boxes against.
    """

    def __init__(self, leave_out: Iterable[bpy.types.Object], low: Floats, high: Floats) -> None:
        """Reads what lies (by its bounds) in the box from ``low`` to ``high``."""
        skip = set(leave_out)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        points: list[Floats] = []
        tris: list[Ints] = []
        total = 0
        shapes: dict[int, tuple[Floats, Ints]] = {}  # one read per mesh, however many show it
        for instance in depsgraph.object_instances:
            evaluated = instance.object
            if evaluated is None or evaluated.type != 'MESH':
                continue
            parent = instance.parent if instance.is_instance else None
            owner = (parent if parent is not None else evaluated).original
            if owner is None or owner in skip or evaluated.original in skip or not owner.visible_get():
                continue
            matrix = np.array(instance.matrix_world, dtype=np.float64)
            bounds = np.array([tuple(corner) for corner in evaluated.bound_box]) @ matrix[:3, :3].T + matrix[:3, 3]
            if (bounds.max(axis=0) < low).any() or (bounds.min(axis=0) > high).any():
                continue  # far from where props go
            data = evaluated.data
            key = data.as_pointer() if data is not None else evaluated.as_pointer()
            shape = shapes.get(key)
            if shape is None:
                mesh = evaluated.to_mesh()
                assert mesh is not None  # a mesh object always gives one
                try:
                    co = np.zeros(len(mesh.vertices) * 3)
                    mesh.vertices.foreach_get("co", co)
                    mesh.calc_loop_triangles()
                    corner = np.zeros(len(mesh.loop_triangles) * 3, dtype=np.int64)
                    mesh.loop_triangles.foreach_get("vertices", corner)
                finally:
                    evaluated.to_mesh_clear()
                shape = shapes[key] = (co.reshape(-1, 3), corner.reshape(-1, 3))
            co_local, corner_local = shape
            if np.linalg.det(matrix[:3, :3]) < 0.0:  # mirrored: wound the other way, so normals still face out
                corner_local = corner_local[:, ::-1]
            points.append(co_local @ matrix[:3, :3].T + matrix[:3, 3])
            tris.append(corner_local + total)
            total += len(co_local)
        self.points: Floats = np.concatenate(points) if points else np.zeros((0, 3))
        triangles = np.concatenate(tris) if tris else np.zeros((0, 3), dtype=np.int64)
        self.tree: BVHTree | None = BVHTree.FromPolygons(self.points.tolist(), triangles.tolist(), all_triangles=True) \
            if len(triangles) else None
        self.near: kdtree.KDTree | None = None
        if len(self.points):
            self.near = kdtree.KDTree(len(self.points))
            for k, point in enumerate(self.points.tolist()):
                self.near.insert(point, k)
            self.near.balance()

    def hits(self, box: _Box) -> bool:
        signs = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)
        corners = box.centre + (signs * box.half) @ box.axes
        quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        if self.tree is not None and self.tree.overlap(BVHTree.FromPolygons(corners.tolist(), quads)):
            return True
        if self.near is not None:
            for co, _index, _distance in self.near.find_range(box.centre.tolist(), float(np.linalg.norm(box.half))):
                local = box.axes @ (np.array(co) - box.centre)
                if (np.abs(local) < box.half).all():
                    return True
        return self.inside(box.centre)

    def inside(self, point: Floats) -> bool:
        """
        Whether a point is inside a closed mesh (a pillar, a wall): every ray from it, up and four
        ways across, leaves through the back of a face (or meets faces level with one, such as a
        pillar's top under the ceiling). Not down: a floor often lies level with the mesh's base.
        A room whose faces face in, or a lone plane overhead, is not around it.
        """
        if self.tree is None:
            return False
        start = Vector(point.tolist())
        for direction in _OUT:
            ahead = Vector(direction)
            hit, _normal, _index, _distance = self.tree.ray_cast(start, ahead)
            if hit is None or not any(float(normal.dot(ahead)) > 0.0 for _co, normal, _face, _apart
                                      in self.tree.find_nearest_range(hit, _LEVEL_WITH)):
                return False
        return True


def _moved(box: _Box, move: Floats) -> _Box:
    return _Box(centre=box.centre + move, axes=box.axes, half=box.half)


def _against(scene: _Scene, box: _Box, offsets: Floats, spot: Candidate, check: bool) -> Floats | None:
    """
    The move (a world vector along normal x tangent, out of the wall or corner) that stands a prop
    on a FLOOR_WALL or CORNER candidate against what is behind it, as a ray from the candidate
    (``_LOOK`` over it, or half the prop's height if less) back finds it: on a FLOOR_WALL candidate
    with a ``wall_distance``, that far (and ``_SLACK``), None when nothing is there (an opening is
    behind it, not its wall); else past the prop's own reach plus ``_MOST_REACH``, no move when
    nothing is. With ``check``, a prop that still meets the
    scene there (a corner's other wall) moves out further (``_out``). None when no step clears it,
    when the ray meets a face's back (the candidate is inside a wall), or when the wall (on a
    CORNER, either wall) does not run behind the prop's whole width (``_backed``): it would stand
    in or over a doorway. ``offsets`` are the prop's bound corners from where it stands.
    """
    normal = np.array(spot.normal)
    away = np.cross(normal, np.array(spot.tangent))
    size = float(np.linalg.norm(away))
    if scene.tree is None or size < 1e-9:
        return np.zeros(3)
    away /= size
    behind = float((offsets @ -away).max())
    lift = min(_LOOK, float(np.ptp(offsets @ normal)) / 2.0)
    start = Vector((np.array(spot.position) + normal * lift).tolist())
    wall = spot.wall_distance if spot.kind == "FLOOR_WALL" else None
    reach = max(behind, 0.0) + _MOST_REACH if wall is None else wall + _SLACK
    hit, facing, _index, distance = scene.tree.ray_cast(start, Vector((-away).tolist()), reach)
    if hit is None or facing is None or distance is None:
        return np.zeros(3) if wall is None else None
    if float(np.dot(np.array(facing), away)) < 0.0:  # met a face's back: the candidate is inside a wall
        return None
    shift = behind - distance + 2.0 * _GAP  # its back 4 mm off the wall: _out's test box stands 2 mm off
    move = _out(scene, box, offsets, normal, away, shift) if check else away * shift
    sides = [away] if spot.kind == "FLOOR_WALL" else _sides(np.array(facing), normal, away)
    if move is None or sides is None:
        return None
    base = np.array(spot.position) + normal * lift + move
    return move if all(_backed(scene, base, offsets, normal, side) for side in sides) else None


def _out(scene: _Scene, box: _Box, offsets: Floats, normal: Floats, away: Floats, shift: float) -> Floats | None:
    """
    ``away * shift``, or, where the prop's ``box`` moved that far still meets the scene, the
    nearest move along ``away`` that clears it: in ``_STEPS`` steps across the prop's depth, then
    back by halves. None when no step clears it.
    """
    probe = _Box(centre=box.centre, axes=box.axes,  # as big as the prop and 2 mm more, but not into the floor
                 half=box.half + 2.0 * _GAP * (1.0 - np.abs(box.axes @ normal)))
    if not scene.hits(_moved(probe, away * shift)):
        return away * shift
    step = max(float(np.ptp(offsets @ away)), _GAP) / _STEPS
    clear: float | None = None
    for k in range(1, _STEPS + 1):
        if not scene.hits(_moved(probe, away * (shift + k * step))):
            clear = shift + k * step
            break
    if clear is None:
        return None
    blocked = clear - step
    for _ in range(_HALVES):
        middle = (blocked + clear) / 2.0
        if scene.hits(_moved(probe, away * middle)):
            blocked = middle
        else:
            clear = middle
    return away * clear


def _sides(facing: Floats, normal: Floats, away: Floats) -> list[Floats] | None:
    """
    A corner's two walls' directions out of it: that of the face its ray back met (``facing``),
    laid along the floor, and that one mirrored about ``away`` (their bisector). None where that
    face does not face out of the corner.
    """
    wall = facing - normal * float(facing @ normal)
    size = float(np.linalg.norm(wall))
    if size < 1e-9 or float(wall @ away) <= 1e-6 * size:
        return None
    wall /= size
    return [wall, 2.0 * float(wall @ away) * away - wall]


def _backed(scene: _Scene, base: Floats, offsets: Floats, normal: Floats, side: Floats) -> bool:
    """
    Whether a wall runs behind a prop all across its width: rays ``_ACROSS`` apart or less
    (``_MOST_ACROSS`` at most, ``_EDGE`` in from its sides) start ``_INSET`` inside the prop's back
    and go toward the wall whose direction out is ``side``, at ``base`` 's height (``offsets`` are
    the prop's bound corners from ``base``); each must meet a face's front within ``_BACKING``
    behind the prop. A doorway, a wall's end or a recess deeper than that behind it is a miss.
    """
    tree = scene.tree
    assert tree is not None
    along = np.cross(side, normal)
    along /= max(float(np.linalg.norm(along)), 1e-12)
    span = offsets @ along
    width = float(np.ptp(span))
    edge = min(_EDGE, width / 4.0)
    back = float((offsets @ -side).max())
    toward = Vector((-side).tolist())
    for step in np.linspace(float(span.min()) + edge, float(span.max()) - edge,
                            min(_MOST_ACROSS, max(2, math.ceil(width / _ACROSS) + 1))):
        start = Vector((base + along * float(step) - side * (back - _INSET)).tolist())
        hit, facing, _index, _distance = tree.ray_cast(start, toward, _INSET + _BACKING)
        if hit is None or facing is None or float(np.dot(np.array(facing), side)) <= 0.0:
            return False
    return True


def _frame(spot: Candidate, align: str, yaw: float) -> Floats:
    """The prop's axes (columns X, Y, Z) on a candidate."""
    normal, tangent = np.array(spot.normal), np.array(spot.tangent)
    side = np.cross(normal, tangent)
    if align == "SURFACE":
        x, z = tangent, normal
    elif align == "RANDOM_YAW":
        x, z = tangent * math.cos(yaw) + side * math.sin(yaw), normal
    else:
        z = np.array([0.0, 0.0, 1.0])
        front = normal if spot.kind == "WALL" else side
        front = front - z * float(front @ z)
        if float(np.linalg.norm(front)) < 1e-6:
            front = tangent - z * float(tangent @ z)
        front /= float(np.linalg.norm(front))
        x = np.cross(-front, z)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def place(props: Mapping[str, bpy.types.Object], candidates: Sequence[Candidate],
          rules: Sequence[Mapping[str, Any]], *, seed: int = 0, avoid_overlap: bool = True,
          collection: bpy.types.Collection | None = None) -> list[bpy.types.Object]:
    """
    Puts props on candidates by rules, in order: linked duplicates of the props (sharing their
    data, keeping their own rotation and scale), each on a different candidate with the bottom of
    its bounds on the surface. A rule is a dict:

    - ``prop``: a key of ``props``;
    - ``count`` (whole) or ``density`` (props per square metre of the candidates' ``area``);
    - ``kinds``: the candidate kinds it uses (default all);
    - ``cluster``: a radius in metres; when over 0 each prop goes, while any is left, on a
      candidate that near the first prop of its cluster, else starts a new cluster (default 0);
    - ``align``: one of ``ALIGNS`` (default ``SURFACE``): SURFACE puts +Z along the normal and
      +X along the tangent; WALL stands the prop upright with its front (-Y) out of a wall, away
      from the wall beside it on the floor, or along normal x tangent elsewhere; RANDOM_YAW is
      SURFACE turned about the normal at random;
    - ``scale``: [lowest, highest] uniform scale, picked at random (default [1, 1]).

    On FLOOR_WALL and CORNER candidates a prop then slides along normal x tangent (out of its
    wall or corner) to stand against what is behind it: a ray from the candidate, 5 cm over it,
    finds that within a FLOOR_WALL candidate's ``wall_distance`` (nothing found: an opening is
    behind it, and it places nothing), else within the prop's reach and 10 m more (nothing found:
    it stays on the candidate).
    Against a wall it needs the wall behind its whole width, and in a corner both walls (rays at
    most 25 cm apart across it, each meeting a wall within 10 cm behind it), so none stands in or
    over a doorway or past a wall's end; a candidate whose ray meets the back of a face (inside a
    wall) places nothing either.
    With ``avoid_overlap`` a prop there that still meets the scene (a corner's other wall) moves
    out further, by at most its own depth, to clear it.

    With ``avoid_overlap`` a prop whose oriented bounding box (2 mm in from each face) overlaps
    one already placed, or the scene's visible meshes and instances (the props' own objects left
    out; only those within 10 m and twice the widest prop of the candidates are read), or stands
    inside a closed one (every ray from it, up and across, leaves through the back of a face), is
    not put there; it tries the rule's next candidate, so a rule can place fewer
    than it asks. A rule's ``density`` may ask for at most 100,000 props.

    :param props: Names to objects (any type; bounds from ``bound_box``, or for an empty showing a
        collection, from the collection's objects). A copy keeps the prop's world rotation and
        scale (a parent's included), and shares its animation: a prop whose transform is animated
        takes every copy back to the prop's own place on playback.
    :param candidates: Candidates from ``candidates``.
    :param rules: The rules, as above.
    :param seed: Random seed: the same seed, scene and arguments give the same layout.
    :param avoid_overlap: Refuse placements that overlap.
    :param collection: Where the props go, not one linked from a library; None is the active
        collection.
    :return: The new objects, in the order placed.
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: For a rule naming an unknown prop, kind or align, with both or neither of
        count and density, a density asking for over 100,000 props, or values out of range. A
        failure leaves the scene as it was.
    """
    protos = _props(props)
    spots = _spots(candidates)
    given_rules = cast(object, rules)  # typed loosely: MCP callers send anything
    if isinstance(given_rules, (str, bytes)) or not isinstance(given_rules, Sequence):
        raise TypeError(f"rules must be a list of dicts, not {shown(given_rules)}")
    plans = [_rule(rule, k, protos) for k, rule in enumerate(given_rules)]
    rng = np.random.default_rng(whole(seed, "seed", low=0))
    avoid = flag(avoid_overlap, "avoid_overlap")
    given_collection = cast(object, collection)  # typed loosely: MCP callers send anything
    if given_collection is not None and not isinstance(given_collection, bpy.types.Collection):
        raise TypeError(f"collection must be a collection or None, not {shown(given_collection)}")
    target = given_collection if given_collection is not None else bpy.context.collection
    if target.library is not None:
        raise ValueError(f"collection: {target.name!r} is linked from {target.library.filepath!r} and cannot take "
                         "objects; give a collection of this file")
    eligible = [np.array([spot.kind in plan.kinds for spot in spots], dtype=np.bool_) for plan in plans]
    wanted: list[int] = []
    for k, (plan, ok) in enumerate(zip(plans, eligible, strict=True)):
        if plan.density is None:
            wanted.append(cast(int, plan.count))
            continue
        area = sum(spot.area for spot, keep in zip(spots, ok, strict=True) if keep)
        asked = plan.density * area
        if not asked <= _MOST_PROPS:
            raise ValueError(f"rules[{k}].density: {plan.density:g} a square metre over the candidates' "
                             f"{area:.6g} m^2 asks for {asked:.6g} props, over {_MOST_PROPS}")
        wanted.append(round(asked))
    shapes = [(world_matrix(protos[plan.prop])[:3, :3], _bounds(protos[plan.prop])) for plan in plans]
    widest = max((float(np.linalg.norm((local.max(axis=0) - local.min(axis=0)) / 2.0 * np.linalg.norm(own, axis=0)))
                  * plan.scale[1] for plan, (own, local) in zip(plans, shapes, strict=True)), default=0.0)
    backed = np.array([spot.kind in _BACKED for spot in spots], dtype=np.bool_)
    at = np.array([spot.position for spot in spots], dtype=np.float64).reshape(-1, 3)
    margin = 2.0 * widest + _MOST_REACH + 1.0  # what a prop or a ray back to a wall can reach
    low, high = (at.min(axis=0) - margin, at.max(axis=0) + margin) if len(at) else (np.full(3, np.inf),
                                                                                    np.full(3, -np.inf))
    scene = _Scene(protos.values(), low, high) if avoid or any(bool((ok & backed).any()) for ok in eligible) \
        else None
    near = kdtree.KDTree(len(spots))
    for k, point in enumerate(at.tolist()):
        near.insert(point, k)
    near.balance()
    used = np.zeros(len(spots), dtype=np.bool_)
    boxes = _Boxes(widest)
    placed: list[bpy.types.Object] = []
    try:
        for plan, ok, count, (own, local) in zip(plans, eligible, wanted, shapes, strict=True):
            proto = protos[plan.prop]
            order = rng.permutation(np.flatnonzero(ok)).tolist()
            tried = np.zeros(len(spots), dtype=np.bool_)
            pool: list[int] = []  # the cluster's candidates not yet tried
            made = 0
            cursor = 0
            while made < count:
                index: int | None = None
                while pool and index is None:  # the next in the cluster, at random
                    k = int(rng.integers(len(pool)))
                    pool[k], pool[-1] = pool[-1], pool[k]
                    pick = pool.pop()
                    if not used[pick] and not tried[pick]:
                        index = pick
                starts = index is None  # a candidate from the rule's order: it starts a cluster
                if index is None:
                    while cursor < len(order) and (used[order[cursor]] or tried[order[cursor]]):
                        cursor += 1
                    if cursor == len(order):
                        break
                    index = int(order[cursor])
                tried[index] = True
                spot = spots[index]
                yaw = float(rng.random()) * 2.0 * math.pi
                size = float(rng.uniform(plan.scale[0], plan.scale[1]))
                linear = _frame(spot, plan.align, yaw) @ (own * size)
                offsets = local @ linear.T
                normal = np.array(spot.normal)
                origin = np.array(spot.position) - normal * float((offsets @ normal).min())
                lengths = np.linalg.norm(linear, axis=0)
                low, high = local.min(axis=0), local.max(axis=0)
                box = _Box(centre=origin + linear @ ((low + high) / 2.0),
                           axes=(linear / np.maximum(lengths, 1e-12)).T,
                           half=np.maximum((high - low) / 2.0 * lengths - _GAP, 0.0))
                if scene is not None and spot.kind in _BACKED:
                    move = _against(scene, box, offsets, spot, avoid)
                    if move is None:
                        continue
                    origin = origin + move
                    box = _moved(box, move)
                if avoid and scene is not None and (boxes.hits(box) or scene.hits(box)):
                    continue
                obj = cast(bpy.types.Object, proto.copy())
                placed.append(obj)  # taken away again if anything after fails
                obj.parent = None
                full = np.eye(4)
                full[:3, :3], full[:3, 3] = linear, origin
                obj.matrix_world = Matrix(full.tolist())
                target.objects.link(obj)
                boxes.add(box)
                used[index] = True
                made += 1
                if plan.cluster > 0.0 and starts:
                    pool = [i for _co, i, _d in near.find_range(spot.position, plan.cluster)
                            if ok[i] and not used[i] and not tried[i]]
    except BaseException:
        for obj in placed:
            bpy.data.objects.remove(obj)
        raise
    return placed


# -- Blend masks -----------------------------------------------------------------------------------


def _hemisphere(count: int) -> Floats:
    """``count`` cosine-weighted directions about +Z (a Fibonacci spiral)."""
    k = np.arange(count) + 0.5
    radius = np.sqrt(k / count)
    turn = k * math.pi * (3.0 - math.sqrt(5.0))
    return np.column_stack([radius * np.cos(turn), radius * np.sin(turn), np.sqrt(1.0 - k / count)])


def _open(tree: BVHTree, points: Floats, normals: Floats, reach: float, lift: float) -> Floats:
    """The share of rays over each point's hemisphere that leave within ``reach`` (1 open, 0 shut in)."""
    rays = _hemisphere(_RAYS)
    helper = np.where((np.abs(normals[:, 2]) < 0.9)[:, None], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])
    first = np.cross(helper, normals)
    first /= np.linalg.norm(first, axis=1)[:, None]
    second = np.cross(normals, first)
    out = np.zeros(len(points))
    for k in range(len(points)):
        start = Vector(points[k] + normals[k] * lift)
        directions = rays[:, :1] * first[k] + rays[:, 1:2] * second[k] + rays[:, 2:] * normals[k]
        free = 0
        for direction in directions.tolist():
            hit, *_rest = tree.ray_cast(start, Vector(direction), reach)
            free += hit is None
        out[k] = free / _RAYS
    return out


def _noise(points: Floats, scale: float, seed: int) -> Floats:
    """Smooth value noise in 0..1 with features about ``scale`` metres across."""
    table = np.random.default_rng(seed).random(4096)
    q = points / scale
    base = np.floor(q).astype(np.int64)
    f = q - base
    f = f * f * (3.0 - 2.0 * f)
    out = np.zeros(len(points))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                cell = base + (dx, dy, dz)
                key = (cell[:, 0] * 73856093) ^ (cell[:, 1] * 19349663) ^ (cell[:, 2] * 83492791)
                weight = (f[:, 0] if dx else 1.0 - f[:, 0]) * (f[:, 1] if dy else 1.0 - f[:, 1]) \
                    * (f[:, 2] if dz else 1.0 - f[:, 2])
                out += weight * table[key & 4095]
    return out


def _smoothstep(low: float, high: float, x: Floats) -> Floats:
    t = np.clip((x - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def blend_mask(obj: bpy.types.Object, kind: str, *, attribute: str | None = None, up_bias: float = 0.6,
               ao: bool = True, curvature: bool = True, noise_scale: float = 0.5, ao_distance: float | None = None,
               seed: int = 0) -> str:
    """
    Writes a mask for moss, dirt, wet or snow as a point colour attribute (FLOAT_COLOR; the weight
    in R, G and B, alpha 1) on the object's mesh, for ``texture.layers``' ``VERTEX_COLOR`` masks.
    Weights come from the mesh in world space (modifiers not applied):

    - ``MOSS``: faces turned up, and crevices;
    - ``SNOW``: faces turned up and open to the sky above them;
    - ``DIRT``: crevices (shut in, from ambient occlusion) and hollows (from curvature);
    - ``WET``: the lowest quarter of the object's height, and hollows.

    Up-facing weight rises from 0 where the normal's z is ``1 - up_bias`` to 1 straight up. With
    ``noise_scale`` over 0, value noise of features that size (metres) breaks up the mask's edges;
    the weight then goes through a smoothstep from 0.2 to 0.8. Occlusion looks for the object's
    own faces only, within ``ao_distance``. A mesh shared by several objects gets the one mask,
    from this object's placement.

    The mask lives on vertices: across a face it blends its corners' weights, so a large face (a
    room's floor of one quad) shows one smooth ramp, not dirt gathering along its walls. Give such
    faces vertices to hold detail first (subdivide or remesh them, about one per noise feature).

    :param obj: A mesh object.
    :param kind: One of ``MASK_KINDS``.
    :param attribute: The attribute's name; None is ``blend_<kind>`` in lower case. One of that
        name is replaced.
    :param up_bias: How far from straight up a face still gets some, from 0 (only straight up,
        nearly) to 2 (any face not straight down).
    :param ao: Use ambient occlusion (12 rays a vertex) for crevices and shelter.
    :param curvature: Use curvature: hollows for DIRT and WET, less on sharp ridges for MOSS.
    :param noise_scale: Noise feature size in metres, at least 0.1 mm; 0 is none.
    :param ao_distance: How far occlusion looks, in metres. None is a quarter of the bounding
        box's diagonal, at most 1 m for MOSS, DIRT and WET, whose crevices are near (dirt gathers
        along a room's walls, not across its floor); SNOW's shelter looks the whole quarter.
    :param seed: The noise's random seed.
    :return: The attribute's name.
    :raises TypeError: For an object that is not a mesh object, or arguments of the wrong type.
    :raises ValueError: For an object in Edit Mode, an unknown kind, a mesh without vertices, or
        values out of range.
    """
    given = cast(object, obj)  # typed loosely: MCP callers send anything
    if not isinstance(given, bpy.types.Object) or given.type != 'MESH':
        raise TypeError(f"obj must be a mesh object, not {shown(given)}")
    mesh = cast(bpy.types.Mesh, given.data)
    if given.mode == 'EDIT' or mesh.is_editmode:  # its mesh holds stale data until Edit Mode ends
        raise ValueError(f"obj: {given.name!r} is in Edit Mode; leave it (bpy.ops.object.mode_set(mode='OBJECT')) "
                         f"first")
    look = cast(str, choice(kind, "kind", MASK_KINDS))
    given_name = cast(object, attribute)
    if given_name is not None and (not isinstance(given_name, str) or not given_name):
        raise TypeError(f"attribute must be a non-empty string or None, not {shown(given_name)}")
    name = given_name if isinstance(given_name, str) else f"blend_{look.lower()}"
    bias = number(up_bias, "up_bias", low=0.0, high=2.0, above=True)
    occlusion = flag(ao, "ao")
    bends = flag(curvature, "curvature")
    feature = number(noise_scale, "noise_scale", low=0.0, high=_MOST_SIZE)
    if 0.0 < feature < _LEAST_NOISE:
        raise ValueError(f"noise_scale must be 0 (none) or at least {_LEAST_NOISE:g} m, not {feature:g}")
    look_at = None if ao_distance is None else number(ao_distance, "ao_distance", low=0.0, high=_MOST_SIZE, above=True)
    noise_seed = whole(seed, "seed", low=0)
    if not len(mesh.vertices):
        raise ValueError(f"obj: {obj.name!r} has no vertices")
    matrix = world_matrix(obj)
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    points = co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
    local_normals = np.zeros(len(mesh.vertices) * 3)
    mesh.vertex_normals.foreach_get("vector", local_normals)
    normals = local_normals.reshape(-1, 3) @ np.linalg.inv(matrix[:3, :3])  # by the inverse transpose
    normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-12)[:, None]
    low, high = points.min(axis=0), points.max(axis=0)
    diagonal = max(float(np.linalg.norm(high - low)), 1e-6)
    up = np.clip((normals[:, 2] - (1.0 - bias)) / bias, 0.0, 1.0)
    shut = np.zeros(len(points))
    if occlusion:
        mesh.calc_loop_triangles()
        tris = np.zeros(len(mesh.loop_triangles) * 3, dtype=np.int64)
        mesh.loop_triangles.foreach_get("vertices", tris)
        if len(tris):
            tree = BVHTree.FromPolygons(points.tolist(), tris.reshape(-1, 3).tolist(), all_triangles=True)
            if look_at is None:
                look_at = 0.25 * diagonal if look == "SNOW" else min(0.25 * diagonal, _CREVICE)
            shut = 1.0 - _open(tree, points, normals, look_at, _LIFT * diagonal)
    hollow, ridge = np.zeros(len(points)), np.zeros(len(points))
    if bends and len(mesh.edges):
        ends = np.zeros(len(mesh.edges) * 2, dtype=np.int64)
        mesh.edges.foreach_get("vertices", ends)
        a, b = ends[0::2], ends[1::2]
        step = points[b] - points[a]
        step /= np.maximum(np.linalg.norm(step, axis=1), 1e-12)[:, None]
        bend = np.zeros(len(points))
        np.add.at(bend, a, np.sum(normals[a] * step, axis=1))
        np.add.at(bend, b, -np.sum(normals[b] * step, axis=1))
        bend /= np.maximum(np.bincount(np.concatenate([a, b]), minlength=len(points)), 1)
        hollow, ridge = np.clip(2.0 * bend, 0.0, 1.0), np.clip(-2.0 * bend, 0.0, 1.0)
    if look == "MOSS":
        weight = np.maximum(up * (1.0 - 0.5 * ridge), 0.6 * shut)
    elif look == "SNOW":
        weight = up * (1.0 - shut)
    elif look == "DIRT":
        weight = np.clip(1.5 * shut + hollow, 0.0, 1.0)
    else:
        height = max(float(high[2] - low[2]), 1e-6)
        weight = np.clip(1.0 - (points[:, 2] - low[2]) / (0.25 * height) + 0.5 * hollow, 0.0, 1.0)
    if feature > 0.0:
        weight = weight + (_noise(points, feature, noise_seed) - 0.5) * 0.4
    weight = _smoothstep(0.2, 0.8, weight)
    rgba = np.ones((len(points), 4), dtype=np.float32)
    rgba[:, :3] = weight[:, None]
    existing = mesh.attributes.get(name)
    if existing is not None and (existing.domain != 'POINT' or existing.data_type != 'FLOAT_COLOR'):
        mesh.attributes.remove(existing)
        existing = None
    target = existing if existing is not None else mesh.color_attributes.new(name, 'FLOAT_COLOR', 'POINT')
    assert isinstance(target, bpy.types.FloatColorAttribute)
    target.data.foreach_set("color", rgba.ravel())
    mesh.update()
    return name
