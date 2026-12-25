# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Gameplay metadata for a level: where a character can hang (``ledges``), climb (``climbable``),
grapple (``grapple_points``) and vault (``vaults``); tags on objects (``tag``); and all of it
written for an engine in its axes and units (``export_gameplay``).

Every function reads the level as it stands in the world: parented, transformed and
modifier-carrying objects, and collection instances (a kit level) by the geometry they place.
Collision hulls, LOD levels and sockets (``export``'s helpers) are left out, and so are HLOD
proxies and impostor cards, which stand where the meshes they replace do.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ._links import components as _components
from ._numbers import MOST_INT, finite, number, real, shown, whole
from ._result import returns
from .checkpoint import RolledBack, transaction
from .dressing import _bounds  # pyright: ignore[reportPrivateUsage] (the package's bounds of what an object shows)
from .export import EXPORT_SETTINGS, TARGETS, to_engine
from .export._records import record
from .export.layout import (
    _own_mesh,  # pyright: ignore[reportPrivateUsage] (export's rule for what is a mesh)
    _transform,  # pyright: ignore[reportPrivateUsage] (its engine transforms)
    _write,  # pyright: ignore[reportPrivateUsage] (its all-or-nothing writes)
)

__all__ = (
    "GAMEPLAY_FORMAT",
    "KINDS",
    "RECORD",
    "climbable",
    "export_gameplay",
    "grapple_points",
    "ledges",
    "tag",
    "vaults",
)

#: ``export_gameplay``'s "format".
GAMEPLAY_FORMAT = "AGENT_GAMEPLAY"
#: What ``tag`` marks an object as.
KINDS: tuple[str, ...] = ("INTERACTABLE", "NAV_BLOCKER", "COVER", "SPAWN", "TRIGGER")
#: The object record ``tag`` leaves: {"kind", "data"}.
RECORD = "agent_gameplay"

_WALKABLE = math.cos(math.radians(35.0))  # a face whose normal is this close to up can be walked on
_LEVEL = math.sin(math.radians(10.0))  # an edge rising less than this per metre is level
_BEND = math.cos(math.radians(20.0))  # rim edges turning less than this from one to the next continue it
_BOW = 0.03  # metres a straight run of rim edges may stray from the rim (a curve is cut into runs)
# Rims meeting at a sharper turn than 45° make a corner; a regular octagon's turns of 45° exactly do not,
# whichever way the float noise of its 32-bit vertices falls.
_TURN = math.cos(math.radians(45.0)) - 1e-6
_STEP = 0.5  # metres between ray tests along an edge
_REACH = 30.0  # metres round a grapple point its ground points are drawn from
#: Metres: a length this near a limit meets it (32-bit vertices' noise: a 1.3 m wall on a 0.7 m deck
#: rises 1.3000001).
_EVEN = 1e-4
# Where the ray tests start from an edge, in metres: 5 cm out over the drop, 10 cm in over the top, 1 cm below
# the edge, and a little along it. Levels are drawn to the centimetre, so none is a whole number of them: a ray
# that ran along a wall would meet it or miss it as rounding has it, on one computer so and on another not.
_OUT = 0.0513
_IN = 0.0983
_BELOW = 0.0107
_ASIDE = 0.0019
_POLE_WIDTH = 1.0  # a piece at most this wide (metres) ...
_POLE_HEIGHT = 2.0  # ... and at least this tall is a pole
#: Level directions a degree apart, in which a pole's width is measured.
_ACROSS = np.stack((np.cos(np.radians(np.arange(180.0))), np.sin(np.radians(np.arange(180.0)))))
_VAULT_WIDTH = 0.4  # a vault is at least this wide (metres)
_NESTING = 8  # collection instances followed this deep
_THROUGH = 64  # steep surfaces a ray down passes through looking for the ground
_RESERVED = ("sharp_face",)  # Blender's own face booleans (and every name starting with ".")
_DEPTH = 8  # nesting of a tag's data
_KEY_BYTES = 63  # the longest name Blender keeps for a custom property

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
_UP = np.array((0.0, 0.0, 1.0))


@dataclass
class _Piece:
    """One placed mesh in world space: an object's, or one a collection instance places."""

    owner: str  # the object the level holds (a collection instance's own name)
    mesh: bpy.types.Mesh | None  # the original mesh (``climbable`` marks it), None when evaluated
    co: Floats  # (V, 3)
    edges: Ints  # (E, 2) vertex pairs
    edge_faces: Ints  # (E, 2) the two faces of each edge with exactly two, else -1
    edge_loops: Ints  # (E, 2) the corners of those faces on the edge (as edge_faces), else -1
    loop_vert: Ints  # (L,) each face corner's vertex
    following: Ints  # (L,) the corner after it round its face
    winding: float  # -1.0 under a mirror (corners then run clockwise round each normal), else 1.0
    normals: Floats  # (F, 3) unit (zero for a face with no area)
    centres: Floats  # (F, 3)
    low: Floats  # (F,) each face's lowest z
    high: Floats  # (F,) and highest
    tris: Ints  # (T, 3)
    tri_faces: Ints  # (T,)


def _objects(value: object) -> list[bpy.types.Object]:
    """The objects ``value`` names: an object, a collection (all its objects) or a list of
    objects or their names; sorted by name."""
    if isinstance(value, bpy.types.Object):
        items: list[object] = [value]
    elif isinstance(value, bpy.types.Collection):
        items = list(value.all_objects)
    elif isinstance(value, str | bytes) or not isinstance(value, Iterable):
        raise TypeError(f"objects must be an object, a collection or a list of objects (or their names), not "
                        f"{shown(value)}")
    else:
        items = list(value)
    found: dict[str, bpy.types.Object] = {}
    for item in items:
        if isinstance(item, str):
            obj = bpy.data.objects.get(item)
            if obj is None:
                raise ValueError(f"objects names {item!r}, which is no object")
        elif isinstance(item, bpy.types.Object):
            obj = item
        else:
            raise TypeError(f"objects must hold objects or their names, not {shown(item)}")
        _ = found.setdefault(obj.name, obj)
    if not found:
        raise ValueError("objects holds nothing: give the level's objects")
    return [found[name] for name in sorted(found)]


def _read(mesh: bpy.types.Mesh, world: Floats, owner: str, original: bpy.types.Mesh | None) -> _Piece:
    """``mesh`` placed by ``world`` (4 x 4), its faces' normals facing out even under a mirror."""
    count = len(mesh.vertices)
    co = np.zeros(count * 3)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]
    loops = len(mesh.loops)
    loop_vert = np.zeros(loops, dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", loop_vert)
    loop_edge = np.zeros(loops, dtype=np.int64)
    mesh.loops.foreach_get("edge_index", loop_edge)
    faces = len(mesh.polygons)
    starts = np.zeros(faces, dtype=np.int64)
    mesh.polygons.foreach_get("loop_start", starts)
    totals = np.zeros(faces, dtype=np.int64)
    mesh.polygons.foreach_get("loop_total", totals)
    edges = np.zeros(len(mesh.edges) * 2, dtype=np.int64)
    mesh.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)
    mesh.calc_loop_triangles()
    tris = np.zeros(len(mesh.loop_triangles) * 3, dtype=np.int64)
    mesh.loop_triangles.foreach_get("vertices", tris)
    tri_faces = np.zeros(len(mesh.loop_triangles), dtype=np.int64)
    mesh.loop_triangles.foreach_get("polygon_index", tri_faces)
    # Each corner's face, and the corner after it round that face (Newell's normal).
    loop_face = np.repeat(np.arange(faces), totals)
    following = np.arange(loops) + 1
    following[starts + totals - 1] = starts
    here, there = co[loop_vert], co[loop_vert[following]]
    area = np.zeros((faces, 3))
    np.add.at(area, loop_face, np.cross(here, there))
    winding = -1.0 if np.linalg.det(world[:3, :3]) < 0.0 else 1.0
    area *= winding  # a mirror turns the winding inward
    size = np.linalg.norm(area, axis=1)
    normals = np.where(size[:, None] > 1e-12, area / np.maximum(size, 1e-300)[:, None], 0.0)
    centres = np.zeros((faces, 3))
    np.add.at(centres, loop_face, here)
    centres /= np.maximum(totals, 1)[:, None]
    low = np.full(faces, np.inf)
    high = np.full(faces, -np.inf)
    np.minimum.at(low, loop_face, here[:, 2])
    np.maximum.at(high, loop_face, here[:, 2])
    # The two corners (and so faces) on each edge that has exactly two.
    edge_loops = np.full((len(edges), 2), -1, dtype=np.int64)
    edge_faces = np.full((len(edges), 2), -1, dtype=np.int64)
    if loops:
        order = np.argsort(loop_edge, kind="stable")
        counts = np.bincount(loop_edge, minlength=len(edges))
        first = np.searchsorted(loop_edge[order], np.arange(len(edges)))
        two = np.flatnonzero(counts == 2)
        edge_loops[two, 0] = order[first[two]]
        edge_loops[two, 1] = order[first[two] + 1]
        edge_faces[two] = loop_face[edge_loops[two]]
    return _Piece(owner, original, co, edges, edge_faces, edge_loops, loop_vert, following, winding, normals, centres,
                  low, high, tris.reshape(-1, 3), tri_faces)


def _pieces(objects: Sequence[bpy.types.Object], evaluated: bool) -> list[_Piece]:
    """The meshes ``objects`` place, in world space: evaluated (modifiers applied) or, for
    ``climbable``, the original meshes it marks."""
    depsgraph = bpy.context.evaluated_depsgraph_get()  # also brings every matrix_world up to date
    pieces: list[_Piece] = []

    def visit(obj: bpy.types.Object, outer: Floats | None, owner: str, depth: int) -> None:
        own = np.array(obj.matrix_world, dtype=np.float64)
        world = own if outer is None else outer @ own
        collection = obj.instance_collection
        if obj.instance_type == 'COLLECTION' and collection is not None:
            if depth >= _NESTING:
                return
            offset = np.identity(4)
            offset[:3, 3] = -np.array(collection.instance_offset, dtype=np.float64)
            for child in sorted(collection.all_objects, key=lambda o: o.name):
                visit(child, world @ offset, owner, depth + 1)
            return
        if not _own_mesh(obj):
            return
        if not evaluated:
            mesh = cast(bpy.types.Mesh, obj.data)
            pieces.append(_read(mesh, world, owner, mesh))
            return
        source = obj.evaluated_get(depsgraph)
        made = source.to_mesh()
        try:
            if made is not None:
                pieces.append(_read(made, world, owner, None))
        finally:
            source.to_mesh_clear()

    for obj in objects:
        visit(obj, None, obj.name, 0)
    return pieces


class _Level:
    """The level's world geometry and a ray tree over all of it."""

    def __init__(self, objects: Sequence[bpy.types.Object]) -> None:
        self.pieces: list[_Piece] = _pieces(objects, True)
        points: list[Floats] = []
        tris: list[Ints] = []
        normals: list[Floats] = []
        offset = 0
        for piece in self.pieces:
            points.append(piece.co)
            tris.append(piece.tris + offset)
            normals.append(piece.normals[piece.tri_faces])
            offset += len(piece.co)
        self.tree: BVHTree | None = None
        self.up: Floats = np.zeros(0)  # each triangle's normal z (its face's, facing out)
        if offset and sum(len(t) for t in tris):
            self.tree = BVHTree.FromPolygons(np.vstack(points).tolist(), np.vstack(tris).tolist(), all_triangles=True)
            self.up = np.concatenate(normals)[:, 2]

    def require(self) -> None:
        if not self.pieces:
            raise ValueError("objects holds no mesh geometry (meshes or collection instances of meshes)")

    def ground(self, point: Floats) -> float | None:
        """The height of the first walkable surface straight below ``point``, through steeper ones
        (a sloping wall, the underside of an overhang); None over nothing."""
        if self.tree is None:
            return None
        start = Vector(point.tolist())
        for _ in range(_THROUGH):
            location, _normal, index, _distance = self.tree.ray_cast(start, Vector((0.0, 0.0, -1.0)))
            if location is None or index is None:
                return None
            # Of a wall's top and the underside of the stone lying on it, which are one, either may be met first.
            if self.up[index] > _WALKABLE or any(self.up[near] > _WALKABLE for _, _, near, _ in
                                                 self.tree.find_nearest_range(location, _EVEN)):
                return float(location[2])
            start = Vector((location[0], location[1], location[2] - 1e-4))
        return None

    def drop(self, point: Floats) -> float:
        """How far below ``point`` the ground lies (``ground``; inf over nothing)."""
        below = self.ground(point)
        return math.inf if below is None else float(point[2]) - below

    def blocked(self, start: Floats, end: Floats) -> bool:
        """Whether a surface lies between ``start`` and ``end``."""
        if self.tree is None:
            return False
        way = end - start
        length = float(np.linalg.norm(way))
        if length <= 1e-9:
            return False
        location, _normal, _index, _distance = self.tree.ray_cast(Vector(start.tolist()), Vector((way / length).tolist()),
                                                                  length)
        return location is not None

    def free_above(self, point: Floats, height: float) -> bool:
        return not self.blocked(point, point + _UP * height)


@dataclass
class _Rim:
    """A run of convex level edges between a walkable top and a steeper side: start to end
    counterclockwise seen from above (the drop on the right), ``out`` level and away from the top."""

    owner: str
    start: Floats
    end: Floats
    out: Floats
    top: Floats  # the walkable top's unit normal
    first: int  # the piece's vertex at the start
    last: int  # and at the end

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.end - self.start))

    def samples(self) -> tuple[Floats, Floats]:
        """Points from start to end at most ``_STEP`` apart, and where to ray test each from: the
        same, but the two ends pulled 1 cm in, so a ray along the face at an end cannot graze it."""
        count = max(2, math.ceil((self.length - _EVEN) / _STEP) + 1)
        points = self.start + np.linspace(0.0, 1.0, count)[:, None] * (self.end - self.start)
        heading = (self.end - self.start) / max(self.length, 1e-12)
        inset = min(0.01 + _ASIDE, 0.25 * self.length)
        probes = points + heading * min(_ASIDE, 0.25 * self.length)
        probes[0] = points[0] + heading * inset
        probes[-1] = points[-1]
        probes[-1] -= heading * inset
        return points, probes


def _bow(co: Floats, starts: Sequence[int], end: int) -> float:
    """How far (level) the vertices ``starts`` stray from the line from the first to ``end``."""
    first, last = co[starts[0], :2], co[end, :2]
    chord = last - first
    size = float(np.linalg.norm(chord))
    if size <= 1e-12:
        return math.inf
    off = co[list(starts[1:]), :2] - first
    return float(np.abs(off[:, 0] * chord[1] - off[:, 1] * chord[0]).max(initial=0.0)) / size


def _rims(piece: _Piece) -> list[_Rim]:
    """``piece``'s rims: convex level edges with a walkable face on one side only, chained round
    the top's outline into straight runs (a corner of 20° or more ends a run, and a curved rim is
    cut into runs straying at most 3 cm from it, not one chord across the roof)."""
    if not len(piece.normals):
        return []
    a, b = piece.edge_faces[:, 0], piece.edge_faces[:, 1]
    manifold = a >= 0
    a, b = np.where(manifold, a, 0), np.where(manifold, b, 0)
    walk_a = piece.normals[a, 2] > _WALKABLE
    walk_b = piece.normals[b, 2] > _WALKABLE
    top, side = np.where(walk_a, a, b), np.where(walk_a, b, a)
    # Each edge the way the top's own corners go round it: counterclockwise about its normal (a
    # mirror's clockwise winding turned back), so the top lies on the left. Unlike a face's vertex
    # average, this holds on a concave n-gon.
    corner = np.maximum(np.where(walk_a, piece.edge_loops[:, 0], piece.edge_loops[:, 1]), 0)
    tail, head = piece.loop_vert[corner], piece.loop_vert[piece.following[corner]]
    if piece.winding < 0.0:
        tail, head = head, tail
    way = piece.co[head] - piece.co[tail]
    length = np.linalg.norm(way, axis=1)
    along = way / np.maximum(length, 1e-12)[:, None]
    # Convex: the side turns down away from the top (their normals' cross product runs along).
    convex = np.einsum("ij,ij->i", np.cross(piece.normals[top], piece.normals[side]), along) > 1e-6
    keep = manifold & (walk_a ^ walk_b) & (length > 1e-9) & (np.abs(along[:, 2]) <= _LEVEL) & convex
    keep &= np.linalg.norm(piece.normals[side], axis=1) > 0.0
    chosen = np.flatnonzero(keep)
    if not len(chosen):
        return []
    level = np.cross(along[chosen], piece.normals[top[chosen]])  # out of the top, across the edge
    level[:, 2] = 0.0
    level /= np.maximum(np.linalg.norm(level, axis=1, keepdims=True), 1e-12)
    directions = along[chosen]
    tails, heads = tail[chosen].tolist(), head[chosen].tolist()
    # Chain each edge to the one starting where it ends, if it turns under 20° (not a corner).
    starting: dict[int, list[int]] = {}
    for i, vertex in enumerate(tails):
        starting.setdefault(vertex, []).append(i)
    following = [-1] * len(chosen)
    taken = [False] * len(chosen)
    for i, vertex in enumerate(heads):
        best, score = -1, _BEND
        for j in starting.get(vertex, ()):
            turn = float(directions[i] @ directions[j])
            if j != i and not taken[j] and turn > score:
                best, score = j, turn
        if best >= 0:
            following[i], taken[best] = best, True
    # Cut each chain into runs that stay within _BOW of their chord.
    runs: list[list[int]] = []
    done = [False] * len(chosen)
    for i in [*(i for i in range(len(chosen)) if not taken[i]), *range(len(chosen))]:  # chain starts, then loops
        run: list[int] = []
        while i >= 0 and not done[i]:
            done[i] = True
            if run and _bow(piece.co, [*(tails[k] for k in run), tails[i]], heads[i]) > _BOW:
                runs.append(run)
                run = []
            run.append(i)
            i = following[i]
        if run:
            runs.append(run)
    rims: list[_Rim] = []
    for run in runs:
        out = level[run].sum(axis=0)
        out /= max(float(np.linalg.norm(out)), 1e-12)
        up = piece.normals[top[chosen[run]]].sum(axis=0)
        up /= max(float(np.linalg.norm(up)), 1e-12)
        start, end = tails[run[0]], heads[run[-1]]
        rims.append(_Rim(piece.owner, piece.co[start].copy(), piece.co[end].copy(), out, up, start, end))
    return rims


def _runs(passed: Sequence[bool]) -> list[tuple[int, int]]:
    """The first and last index of each run of True."""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i, ok in enumerate([*passed, False]):
        if ok and start is None:
            start = i
        elif not ok and start is not None:
            runs.append((start, i - 1))
            start = None
    return runs


def _ledges(level: _Level, min_length: float, min_drop: float, clearance: float) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for piece in level.pieces:
        for rim in _rims(piece):
            points, probes = rim.samples()
            # In over the top, lifted clear of a top that rises away from the edge.
            lift = _IN * max(float(rim.top @ rim.out), 0.0) / max(float(rim.top[2]), 1e-6) + _BELOW
            passed = [level.free_above(p - rim.out * _IN + _UP * lift, clearance)
                      and level.drop(p + rim.out * _OUT - _UP * _BELOW) >= min_drop for p in probes]
            for first, last in _runs(passed):
                start, end = points[first], points[last]
                length = float(np.linalg.norm(end - start))
                if length > 0.0 and length >= min_length - _EVEN:
                    found.append({"start": start.tolist(), "end": end.tolist(), "normal": rim.out.tolist(),
                                  "object": rim.owner})
    return found


def ledges(objects: object, *, min_length: float = 0.5, min_drop: float = 1.5,
           clearance: float = 1.0) -> list[dict[str, Any]]:
    """
    Ledges a character can hang from: convex, level edges (within 10°) where a walkable face (up
    to 35° from level) meets a steeper one below it, with ``clearance`` metres of free space
    above the walkable side and at least ``min_drop`` metres down to the first walkable surface
    below the edge (through a sloping or battered wall's face; or nothing at all). Edges that
    run on with under 20° turn are joined into straight ledges, and a curved rim (a round tower)
    is cut into straight ledges within 3 cm of it. A ledge partly covered or over a short drop is
    cut where it fails, to the nearest half metre (it is tested every 0.5 m by ray casts against
    all of ``objects``).

    :param objects: The level: objects, a collection, or a list of objects or their names.
        Meshes count as they stand in the world (parents, transforms, modifiers) and collection
        instances by the meshes they place; other objects are ignored.
    :param min_length: Shorter ledges are left out (metres, 0 or more).
    :param min_drop: The least drop below a ledge (metres, 0 or more).
    :param clearance: The free height above it (metres, over 0).
    :return: One dict per ledge: "start" and "end" (world [x, y, z], counterclockwise round a
        roof seen from above, so the drop is on the right), "normal" (level, unit, out over the
        drop) and "object" (the name of the object in ``objects`` it belongs to).
    :raises TypeError: For ``objects`` that are not objects or names, or settings not numbers.
    :raises ValueError: For an unknown name, no mesh geometry, or settings out of range.
    """
    shortest = number(min_length, "min_length", low=0.0)
    drop = number(min_drop, "min_drop", low=0.0)
    room = number(clearance, "clearance", low=0.0, above=True)
    level = _Level(_objects(objects))
    level.require()
    return _ledges(level, shortest, drop, room)


def _layer(mesh: bpy.types.Mesh, name: str) -> bpy.types.Attribute | None:
    # Not attributes.get(): fake-bpy-module types it as returning only the default.
    return next((a for a in mesh.attributes if a.name == name), None)


def _attribute(value: object) -> str:
    if not isinstance(value, str) or not value.strip() or value.startswith(".") or value in _RESERVED:
        raise ValueError(f"attribute must name a face attribute of your own (not empty, Blender's own or "
                         f"starting with '.'), not {shown(value)}")
    return value


def climbable(objects: object, *, min_height: float = 2.0, max_overhang: float = 10.0,
              attribute: str = "climbable") -> int:
    """
    Mark climbable faces: a face Boolean ``attribute`` on every mesh of ``objects``, True on
    faces too steep to walk (over 35° from level) that lean out no more than ``max_overhang``
    degrees past vertical, belonging to a wall (such faces joined across shared edges) at least
    ``min_height`` metres tall. The meshes themselves are marked (a collection instance's
    prototypes: a face is marked if any placement makes it climbable), measured in world space.

    :param objects: The level, as ``ledges`` takes it.
    :param min_height: The least height of a wall (metres, 0 or more).
    :param max_overhang: Degrees past vertical a climbable face may lean out, 0 to 90.
    :param attribute: The face attribute to write (made if missing; Booleans already there are
        overwritten).
    :return: How many faces are marked climbable, over all the meshes.
    :raises TypeError: As ``ledges`` for ``objects``; for settings not numbers.
    :raises ValueError: For settings out of range, an attribute name Blender keeps for itself or
        that a mesh already has with another type or domain, or no mesh geometry. Nothing is
        marked then.
    """
    tallest = number(min_height, "min_height", low=0.0)
    lean = number(max_overhang, "max_overhang", low=0.0, high=90.0)
    name = _attribute(attribute)
    pieces = _pieces(_objects(objects), False)
    if not pieces:
        raise ValueError("objects holds no mesh geometry (meshes or collection instances of meshes)")
    lowest_z = -math.sin(math.radians(lean)) - 1e-9
    marks: dict[str, Any] = {}
    meshes: dict[str, bpy.types.Mesh] = {}
    for piece in pieces:
        mesh = piece.mesh
        assert mesh is not None  # original meshes
        nz = piece.normals[:, 2]
        steep = (np.linalg.norm(piece.normals, axis=1) > 0.0) & (nz <= _WALKABLE) & (nz >= lowest_z)
        a, b = piece.edge_faces[:, 0], piece.edge_faces[:, 1]
        joined = (a >= 0) & steep[np.maximum(a, 0)] & steep[np.maximum(b, 0)]
        labels = _components(len(steep), np.column_stack((a[joined], b[joined])))
        low = np.full(len(steep), np.inf)
        high = np.full(len(steep), -np.inf)
        np.minimum.at(low, labels, np.where(steep, piece.low, np.inf))
        np.maximum.at(high, labels, np.where(steep, piece.high, -np.inf))
        tall = steep & ((high - low)[labels] >= tallest - 1e-9)
        meshes[mesh.name] = mesh
        marks[mesh.name] = marks.get(mesh.name, np.zeros(len(steep), dtype=bool)) | tall
    for mesh in meshes.values():
        found = _layer(mesh, name)
        if found is not None and (found.domain != 'FACE' or found.data_type != 'BOOLEAN'):
            raise ValueError(f"attribute {name!r} is already on mesh {mesh.name!r} as {found.data_type} on "
                             f"{found.domain}: name another")
    try:
        with transaction():
            for key, mesh in meshes.items():
                layer = _layer(mesh, name) or mesh.attributes.new(name, 'BOOLEAN', 'FACE')
                assert isinstance(layer, bpy.types.BoolAttribute)  # a face Boolean (checked above)
                layer.data.foreach_set("value", marks[key])
                mesh.update()
    except RolledBack as rolled:
        raise rolled.original from None
    return int(sum(int(mark.sum()) for mark in marks.values()))


def _corners(piece: _Piece, rims: Sequence[_Rim]) -> list[tuple[Floats, Floats]]:
    """Where one rim ends and the next starts at a turn over 45°: the point and the outward
    direction between the two."""
    starting: dict[int, list[_Rim]] = {}
    for rim in rims:
        starting.setdefault(rim.first, []).append(rim)
    found: list[tuple[Floats, Floats]] = []
    for rim in rims:
        heading = (rim.end - rim.start) / max(rim.length, 1e-12)
        for other in starting.get(rim.last, ()):
            turning = (other.end - other.start) / max(other.length, 1e-12)
            out = rim.out + other.out
            size = float(np.linalg.norm(out))
            if float(heading @ turning) < _TURN and size > 1e-6:
                found.append((piece.co[rim.last].copy(), out / size))
    return found


def _pole(co: Floats) -> tuple[Floats, Floats] | None:
    """If ``co`` is a pole (at least 2 m tall, and at most 1 m across each way in its smallest
    level box, its turn found to a degree: a thin plank turned on the ground is still as long),
    the centre of its top and the point beside it its drop is measured from."""
    low, high = co.min(axis=0), co.max(axis=0)
    if float(high[2] - low[2]) < _POLE_HEIGHT or float((high - low)[:2].max()) > math.sqrt(2.0) * _POLE_WIDTH:
        return None  # no box of it fits: a 1 m square turned 45° spans 1.41 m
    along = co[:, :2] @ _ACROSS
    first, last = along.min(axis=0), along.max(axis=0)
    extent = last - first
    best = int(np.argmin(extent[:90] * extent[90:]))  # its smallest box
    if float(max(extent[best], extent[best + 90])) > _POLE_WIDTH + 1e-6:
        return None
    ahead, side = _ACROSS[:, best], _ACROSS[:, best + 90]
    centre = ahead * 0.5 * float(first[best] + last[best]) + side * 0.5 * float(first[best + 90] + last[best + 90])
    beside = centre + ahead * (0.5 * float(extent[best]) + _OUT) + side * _ASIDE
    return (np.array((centre[0], centre[1], high[2])),
            np.array((beside[0], beside[1], float(high[2]) - _BELOW)))


def _candidates(level: _Level, spacing: float) -> list[tuple[Floats, Floats, Floats]]:
    """Grapple candidates in order of preference: pole tops, roof corners, then points along
    roof edges every half ``spacing``; each (position, normal, where to measure its height)."""
    poles: list[tuple[Floats, Floats, Floats]] = []
    corners: list[tuple[Floats, Floats, Floats]] = []
    along: list[tuple[Floats, Floats, Floats]] = []
    for piece in level.pieces:
        if not len(piece.co):
            continue
        pole = _pole(piece.co)
        if pole is not None:
            poles.append((pole[0], _UP.copy(), pole[1]))
            continue
        rims = _rims(piece)
        for point, out in _corners(piece, rims):
            corners.append((point, out, point + out * _OUT - _UP * _BELOW))
        for rim in rims:
            heading = (rim.end - rim.start) / max(rim.length, 1e-12)
            distance = 0.5 * spacing
            while distance < rim.length - _EVEN:
                point = rim.start + heading * distance
                along.append((point, rim.out, point + rim.out * _OUT + heading * _ASIDE - _UP * _BELOW))
                distance += 0.5 * spacing
    return poles + corners + along


def grapple_points(objects: object, *, min_height: float = 4.0, spacing: float = 8.0, from_ground: float = 1.7,
                   samples: int = 64, seed: int = 0) -> list[dict[str, Any]]:
    """
    Grapple anchors: the tops of poles (pieces at least 2 m tall and at most 1 m across each way,
    measured in their own smallest level box), roof corners (two
    roof edges meeting at a turn over 45°) and points along roof edges (``ledges``' edges,
    without its clearance or drop rules), each at least ``min_height`` metres above the first
    walkable surface below it, at least ``spacing`` metres apart (taken in that order, so corners win over edge
    points), and seen by ray test from at least one of ``samples`` ground points: spots drawn
    within 30 m (seeded) where a walkable surface lies at least ``min_height`` below the
    anchor, looked from ``from_ground`` metres above it.

    :param objects: The level, as ``ledges`` takes it.
    :param min_height: The least height above the ground below (metres, 0 or more).
    :param spacing: The least distance between anchors (metres, over 0).
    :param from_ground: Eye height of the ground points (metres, 0 or more).
    :param samples: Ground points drawn for each anchor, 1 to 4096.
    :param seed: Random seed, 0 or more; the same seed gives the same anchors.
    :return: One dict per anchor: "position" (world [x, y, z]), "normal" (unit: up on a pole,
        out over the drop on an edge, between the two edges at a corner) and "visible_from"
        (how many of its ground points see it).
    :raises TypeError: As ``ledges`` for ``objects``; for settings not numbers.
    :raises ValueError: For settings out of range or no mesh geometry.
    """
    height = number(min_height, "min_height", low=0.0)
    apart = number(spacing, "spacing", low=0.0, above=True)
    eye = number(from_ground, "from_ground", low=0.0)
    count = whole(samples, "samples", low=1, high=4096)
    start = whole(seed, "seed", low=0)
    level = _Level(_objects(objects))
    level.require()
    return _grapple(level, height, apart, eye, count, start)


def _grapple(level: _Level, height: float, apart: float, eye: float, count: int, seed: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    kept: dict[tuple[int, ...], list[Floats]] = {}  # anchors so far, binned in cells ``apart`` wide

    def cell(point: Floats) -> tuple[int, ...]:
        return tuple(math.floor(float(c) / apart) for c in point)

    def crowded(point: Floats) -> bool:
        x, y, z = cell(point)
        return any(float(np.linalg.norm(point - other)) < apart - _EVEN
                   for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                   for other in kept.get((x + dx, y + dy, z + dz), ()))

    found: list[dict[str, Any]] = []
    for position, normal, probe in _candidates(level, apart):
        if crowded(position) or level.drop(probe) < height:
            continue
        target = position + normal * 0.05 + _UP * 0.05
        angle = rng.uniform(0.0, 2.0 * math.pi, count)
        radius = _REACH * np.sqrt(rng.uniform(0.0, 1.0, count))
        seen = 0
        for x, y in zip((target[0] + radius * np.cos(angle)).tolist(), (target[1] + radius * np.sin(angle)).tolist(),
                        strict=True):
            below = level.ground(np.array((x, y, float(position[2]) + 0.1)))
            if below is None or float(position[2]) - below < height:
                continue
            if not level.blocked(np.array((x, y, below + eye)), target):
                seen += 1
        if seen:
            kept.setdefault(cell(position), []).append(position)
            found.append({"position": position.tolist(), "normal": normal.tolist(), "visible_from": seen})
    return found


def _heights(value: object) -> tuple[float, float]:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence) or len(value) != 2:
        raise ValueError(f"heights must be 2 numbers (lowest, highest metres), not {shown(value)}")
    low, high = (number(v, "heights", low=0.0) for v in value)
    if not low < high:
        raise ValueError(f"heights must rise (lowest, highest), not {shown(value)}")
    return low, high


def _vaults(level: _Level, low: float, high: float, depth: float) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for piece in level.pieces:
        for rim in _rims(piece):
            points, probes = rim.samples()
            rises: list[float] = []
            depths: list[float] = []
            passed: list[bool] = []
            for p in probes:
                rise = level.drop(p + rim.out * _OUT - _UP * _BELOW) + _BELOW
                inside = p - _UP * _OUT - rim.out * _BELOW
                thick = math.inf
                if level.tree is not None:
                    location, _normal, _index, distance = level.tree.ray_cast(
                        Vector(inside.tolist()), Vector((-rim.out).tolist()), depth + _OUT)
                    if location is not None and distance is not None:
                        thick = float(distance) + _BELOW
                over = thick <= depth + _EVEN
                beyond = level.drop(p - rim.out * (thick + _OUT) - _UP * _BELOW) + _BELOW if over else 0.0
                rises.append(rise)
                depths.append(thick)
                passed.append(low - _EVEN <= rise <= high + _EVEN and over and beyond >= low - _EVEN)
            for first, last in _runs(passed):
                start, end = points[first], points[last]
                if float(np.linalg.norm(end - start)) >= _VAULT_WIDTH - _EVEN:
                    found.append({"start": start.tolist(), "end": end.tolist(), "normal": rim.out.tolist(),
                                  "height": float(np.mean(rises[first:last + 1])),
                                  "depth": float(np.mean(depths[first:last + 1])), "object": rim.owner})
    return found


def vaults(objects: object, *, heights: Sequence[float] = (0.5, 1.3), max_depth: float = 1.0) -> list[dict[str, Any]]:
    """
    Obstacles to vault: ``ledges``' edges (a walkable top meeting a steeper side) that stand
    ``heights`` (lowest, highest metres) above the ground in front, are at most ``max_depth``
    metres deep (the top crossed straight back, by ray test) and come down again behind (at
    least the lowest height). Each side of a low wall gives one vault, from its side; vaults
    under 0.4 m wide are left out. Tested every 0.5 m along each edge.

    :param objects: The level, as ``ledges`` takes it.
    :param heights: The obstacle's height range (metres, 0 or more, rising); a height within
        0.1 mm of either end is in it.
    :param max_depth: The most depth to vault over (metres, over 0).
    :return: One dict per vault: "start", "end" (world [x, y, z] along the top's edge, as
        ``ledges``), "normal" (level, unit, toward the side it is vaulted from), "height" and
        "depth" (metres, averaged along it) and "object".
    :raises TypeError: As ``ledges`` for ``objects``; for settings not numbers.
    :raises ValueError: For heights that are not 2 rising numbers, max_depth out of range, or no
        mesh geometry.
    """
    low, high = _heights(heights)
    deepest = number(max_depth, "max_depth", low=0.0, above=True)
    level = _Level(_objects(objects))
    level.require()
    return _vaults(level, low, high, deepest)


def _plain(value: object, path: str, depth: int) -> Any:
    """``value`` as plain data an object can keep (and JSON can hold), else an error naming ``path``."""
    if depth > _DEPTH:
        raise ValueError(f"data {path!r} nests over {_DEPTH} deep")
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        if not -MOST_INT - 1 <= int(value) <= MOST_INT:
            raise ValueError(f"data {path!r} must fit 32 bits, not {shown(value)}")
        return int(value)
    if real(value):
        if not finite(value):
            raise ValueError(f"data {path!r} must be a finite number, not {shown(value)}")
        return float(value)
    if isinstance(value, str):
        if "\x00" in value:
            raise ValueError(f"data {path!r} holds a NUL character (an engine's string ends there)")
        return value
    if isinstance(value, Mapping):
        items = cast(Mapping[object, object], value)
        out: dict[str, Any] = {}
        for key, item in items.items():
            if not isinstance(key, str):
                raise TypeError(f"data {path!r} has a key {shown(key)}: keys must be text")
            _key(key, f" in {path!r}")
            out[key] = _plain(item, f"{path}.{key}", depth + 1)
        return out
    if isinstance(value, list | tuple):
        items_list = [_plain(item, f"{path}[{i}]", depth + 1) for i, item in enumerate(cast(Sequence[object], value))]
        kinds = {"number" if isinstance(item, int | float) and not isinstance(item, bool) else type(item).__name__
                 for item in items_list}
        if len(kinds) > 1:
            raise ValueError(f"data {path!r} mixes {', '.join(sorted(kinds))}: a list holds one kind")
        return items_list
    raise ValueError(f"data {path!r} must be text, a number, True/False, a list or a dict, not {shown(value)}")


def _key(key: str, where: str) -> None:
    """An error for a data key Blender cannot keep (over 63 bytes) or that holds a NUL."""
    if len(key.encode("utf-8")) > _KEY_BYTES:
        raise ValueError(f"data key {shown(key)}{where} is over {_KEY_BYTES} bytes, the longest name Blender "
                         f"keeps")
    if "\x00" in key:
        raise ValueError(f"data key {shown(key)}{where} holds a NUL character (an engine's string ends there)")


def tag(obj: bpy.types.Object, kind: str, **data: Any) -> None:
    """
    Tag ``obj`` for game code: ``obj["agent_gameplay"]`` = {"kind", "data"}, replacing an
    earlier tag. ``export_gameplay`` writes it with the object's transform and bounds.

    :param obj: Any object (a mesh, an empty marking a spawn point or trigger volume, ...).
    :param kind: ``INTERACTABLE``, ``NAV_BLOCKER``, ``COVER``, ``SPAWN`` or ``TRIGGER``.
    :param data: Anything game code needs (text, numbers, True/False, lists of one kind, dicts
        with text keys; 32-bit whole numbers, finite floats). Keys are at most 63 bytes (UTF-8),
        and no key or text holds a NUL character.
    :raises TypeError: If ``obj`` is not an object.
    :raises ValueError: For an unknown kind or data an object cannot keep; the old tag stays.
    """
    if not isinstance(cast(object, obj), bpy.types.Object):
        raise TypeError(f"obj must be an object, not {shown(obj)}")
    if not isinstance(cast(object, kind), str) or kind.upper() not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}, not {shown(kind)}")
    for key in data:
        _key(key, "")
    clean = {key: _plain(value, key, 1) for key, value in data.items()}
    try:
        obj[RECORD] = {"kind": kind.upper(), "data": clean}
    except (TypeError, ValueError) as error:
        raise ValueError(f"data cannot be kept on an object: {error}") from None


def _climbing(objects: Sequence[bpy.types.Object], engine: Floats) -> list[dict[str, Any]]:
    """Each placed mesh with ``climbable`` faces: its owner, the face count and their bounds."""
    found: list[dict[str, Any]] = []
    for piece in _pieces(objects, False):
        mesh = piece.mesh
        if mesh is None:
            continue
        layer = _layer(mesh, "climbable")
        if not isinstance(layer, bpy.types.BoolAttribute) or layer.domain != 'FACE':
            continue
        marked = np.zeros(len(mesh.polygons), dtype=bool)
        layer.data.foreach_get("value", marked)
        if not marked.any():
            continue
        loop_vert = np.zeros(len(mesh.loops), dtype=np.int64)
        mesh.loops.foreach_get("vertex_index", loop_vert)
        totals = np.zeros(len(mesh.polygons), dtype=np.int64)
        mesh.polygons.foreach_get("loop_total", totals)
        corners = piece.co[loop_vert[np.repeat(marked, totals)]] @ engine.T
        found.append({"object": piece.owner, "faces": int(marked.sum()), "min": corners.min(axis=0).tolist(),
                      "max": corners.max(axis=0).tolist()})
    return found


def _shown(obj: bpy.types.Object) -> Floats:
    """The 8 corners of what ``obj`` shows, in its own space: an empty's display box (its size each
    way; a trigger volume), a collection instance's collection, or its ``bound_box``."""
    if obj.type == 'EMPTY' and (obj.instance_type != 'COLLECTION' or obj.instance_collection is None):
        size = float(obj.empty_display_size)
        return np.array([(x, y, z) for x in (-size, size) for y in (-size, size) for z in (-size, size)])
    return _bounds(obj)


def _tags(objects: Sequence[bpy.types.Object], target: str, engine: Floats) -> list[dict[str, Any]]:
    """Each tagged object of ``objects``, and each placement of a tagged object inside a placed
    collection (a kit piece), named ``<instance>/<object>``."""
    found: list[dict[str, Any]] = []
    _ = bpy.context.evaluated_depsgraph_get()  # brings every matrix_world up to date, a kit's too

    def visit(obj: bpy.types.Object, outer: Floats | None, name: str, depth: int) -> None:
        own = np.array(obj.matrix_world, dtype=np.float64)
        world = own if outer is None else outer @ own
        kept = record(obj, RECORD)
        if kept is not None:
            corners = (_shown(obj) @ world[:3, :3].T + world[:3, 3]) @ engine.T
            found.append({"object": name, "kind": str(kept.get("kind", "")), "data": dict(kept.get("data", {})),
                          **_transform(world, target), "min": corners.min(axis=0).tolist(),
                          "max": corners.max(axis=0).tolist()})
        collection = obj.instance_collection
        if obj.instance_type == 'COLLECTION' and collection is not None and depth < _NESTING:
            offset = np.identity(4)
            offset[:3, 3] = -np.array(collection.instance_offset, dtype=np.float64)
            for child in sorted(collection.all_objects, key=lambda o: o.name):
                visit(child, world @ offset, f"{name}/{child.name}", depth + 1)

    for obj in objects:
        visit(obj, None, obj.name, 0)
    return found


@returns("format", "target", "units", "ledges", "vaults", "grapple_points", "climbable", "tags", "filepath",
         nested={"units": ("per_meter",), "ledges": ("object", "start", "end", "normal"),
                 "vaults": ("object", "start", "end", "normal", "height", "depth"),
                 "grapple_points": ("position", "normal", "visible_from"),
                 "climbable": ("object", "faces", "min", "max"),
                 "tags": ("object", "kind", "data", "location", "rotation", "scale", "min", "max")})
def export_gameplay(objects: object, filepath: str, *, target: str = "UE5") -> dict[str, Any]:
    """
    Write a level's gameplay metadata for an engine, in its axes and units (``export.to_engine``):
    a contract for game code. The file is JSON:

    - "format": ``"AGENT_GAMEPLAY"``; "target": ``UE5``, ``UNITY`` or ``GODOT``; "units":
      {"per_meter"} (engine units in a metre; every position, height and depth is in them).
    - "ledges": ``ledges(objects)`` with defaults: {"object", "start", "end", "normal"}. Start to
      end runs counterclockwise round a roof seen from above in Blender's axes (the drop on the
      right) and in Godot's; UE5's and Unity's axes are left-handed, so there the converted
      points run clockwise (the drop on the left).
    - "vaults": ``vaults(objects)``: {"object", "start", "end", "normal", "height", "depth"}.
    - "grapple_points": ``grapple_points(objects)``: {"position", "normal", "visible_from"}.
    - "climbable": per placed mesh with faces ``climbable`` marked (run it first):
      {"object", "faces" (the count), "min", "max" (their bounds)}.
    - "tags": per object of ``objects`` that ``tag`` marked, and per placement of a marked object
      inside a collection that objects place (a kit piece's door, by each instance: its "object"
      is ``<instance>/<object>``, nested instances joined by ``/`` too, and its transform where
      that placement puts it): {"object", "kind", "data", "location", "rotation" (x, y, z,
      w), "scale", "min", "max" (its bounds: for an empty, such as a trigger volume, the box it
      shows, its display size each way)}.
    - "filepath": where it was written.

    Positions and bounds are converted points, "normal"s unit directions in the engine's axes.
    Unlike ``ledges`` and the rest, a level without a mesh (only tagged empties) is no error: its
    "ledges", "vaults", "grapple_points" and "climbable" are empty lists.

    :param objects: The level, as ``ledges`` takes it (tagged empties and other objects too).
    :param filepath: The ``.json`` file to write (its folder is made; a file there is replaced;
        on failure nothing is left).
    :param target: ``UE5``, ``UNITY`` or ``GODOT``.
    :return: What was written.
    :raises TypeError: As ``ledges`` for ``objects``.
    :raises ValueError: For a bad target or file path (a folder of that name too), or a tagged
        object's transform that is not finite (NaN or infinite: JSON cannot hold it). Nothing is
        written then.
    """
    if not isinstance(cast(object, target), str) or target.upper() not in TARGETS:
        raise ValueError(f"target must be one of {', '.join(TARGETS)}, not {shown(target)}")
    target = target.upper()
    if not isinstance(cast(object, filepath), str) or not filepath.strip():
        raise ValueError(f"filepath must name a .json file, not {shown(filepath)}")
    path = Path(bpy.path.abspath(filepath))
    if path.suffix.lower() != ".json":
        raise ValueError(f"filepath must name a .json file, not {filepath!r}")
    if path.is_dir():
        raise ValueError(f"filepath {filepath!r} is a folder: name a .json file")
    chosen = _objects(objects)
    level = _Level(chosen)
    engine = to_engine(target)
    per_meter = float(EXPORT_SETTINGS[target]["per_meter"])
    axes = engine / per_meter

    def point(value: Sequence[float]) -> list[float]:
        return (engine @ np.array(value, dtype=np.float64)).tolist()

    def direction(value: Sequence[float]) -> list[float]:
        return (axes @ np.array(value, dtype=np.float64)).tolist()

    result: dict[str, Any] = {
        "format": GAMEPLAY_FORMAT, "target": target, "units": {"per_meter": per_meter},
        "ledges": [{"object": ledge["object"], "start": point(ledge["start"]), "end": point(ledge["end"]),
                    "normal": direction(ledge["normal"])} for ledge in _ledges(level, 0.5, 1.5, 1.0)],
        "vaults": [{"object": vault["object"], "start": point(vault["start"]), "end": point(vault["end"]),
                    "normal": direction(vault["normal"]), "height": vault["height"] * per_meter,
                    "depth": vault["depth"] * per_meter} for vault in _vaults(level, 0.5, 1.3, 1.0)],
        "grapple_points": [{"position": point(anchor["position"]), "normal": direction(anchor["normal"]),
                            "visible_from": anchor["visible_from"]} for anchor in _grapple(level, 4.0, 8.0, 1.7, 64, 0)],
        "climbable": _climbing(chosen, engine),
        "tags": _tags(chosen, target, engine),
        "filepath": str(path),
    }
    try:
        text = json.dumps(result, indent=2, allow_nan=False)
    except ValueError:
        raise ValueError("the level holds a number that is not finite (NaN or infinite), which JSON cannot "
                         "hold: check the tagged objects' transforms") from None
    _write([(path, text)])
    return result
