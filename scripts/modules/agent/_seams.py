# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The algorithm behind ``agent.uv.auto_seams``: a mesh's edge graph in world space, how visible each
edge is, cut graphs that make every chart a disc (tree-cotree), ways to split an island in two,
and unwrapping a world-space copy of the mesh (all of it, or some faces to try a cut).

Lengths and angles are world-space, so an object's scale changes nothing but the result's size.
"""

from __future__ import annotations

__all__ = (
    "FULL_ITERATIONS",
    "QUICK_ITERATIONS",
    "Graph",
    "Unwrapper",
    "charts",
    "cut_to_discs",
    "distortion",
    "edge_visibility",
    "folded",
    "graph",
    "lengthen",
    "mend",
    "prune_slits",
    "split_candidates",
    "stretch",
    "worst_stretch",
)

import heapq
import math
from collections.abc import Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from types import TracebackType
from typing import Literal, Self, cast, final

import _agent
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Vector

from ._stats import summary, weighted_percentiles
from ._surface import world_matrix
from .snapshot import _flatten, _look  # pyright: ignore[reportPrivateUsage]

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]
UnwrapMethod = Literal["ANGLE_BASED", "CONFORMAL", "MINIMUM_STRETCH"]

#: World lengths are rounded to this fraction of the mesh's size, so that the same surface gives
#: the same seams whether its scale is on the object or applied to the mesh (float32 rounding).
_QUANTUM = 1e-7
#: A UV triangle is flipped when its signed area is below minus this share of its chart's mean
#: face area: well above rounding (a sliver's sign is noise), well below a real fold.
_FLIP = 1e-3
#: Weight of view directions more than 30 degrees below the horizon ("GROUND").
_UNDERSIDE = 0.25
#: Minimum Stretch's iterations: its default of 10 leaves curved islands far from converged.
FULL_ITERATIONS = 200
#: Its iterations for a quick unwrap: a quarter of the time, and near enough to choose most cuts
#: by (though some islands fold at one and not the other).
QUICK_ITERATIONS = 50


@dataclass
class Graph:
    """A mesh's vertices, edges and faces, flattened for numpy, positions in world space."""

    positions: Floats  # vertices x 3
    edges: Ints  # edges x 2
    lengths: Floats  # edges
    corner_verts: Ints
    corner_edges: Ints
    starts: Ints  # face -> first corner
    counts: Ints  # face -> corners
    face_of: Ints  # corner -> face
    edge_faces: Ints  # edges x 2: the first two faces of each edge, -1 where there are fewer
    face_count: Ints  # edges: faces using the edge
    normals: Floats  # faces x 3, unit
    areas: Floats  # faces, world
    materials: Ints  # faces
    tris: Ints  # triangles x 3: corners, the faces split as Blender splits them (in world space)

    def interior(self, seams: Bools) -> Bools:
        """Edges between two faces that are not cut."""
        return (self.face_count == 2) & ~seams

    def dihedral(self) -> Floats:
        """
        The angle between the normals of each two-face edge, in degrees (0 elsewhere, and where
        either face has no area: no normal, so no crease).
        """
        two = self.face_count == 2
        angle = np.zeros(len(self.edges))
        f0, f1 = self.edge_faces[two, 0], self.edge_faces[two, 1]
        dot = np.einsum("ij,ij->i", self.normals[f0], self.normals[f1])
        flat = ~self.normals[f0].any(axis=1) | ~self.normals[f1].any(axis=1)
        angle[two] = np.where(flat, 0.0, np.degrees(np.arccos(np.clip(dot, -1.0, 1.0))))
        return angle


def graph(obj: bpy.types.Object) -> Graph:
    """The edge graph of ``obj``'s mesh (its data, not the evaluated result), world space."""
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    verts, edge_count, corners, faces = len(mesh.vertices), len(mesh.edges), len(mesh.loops), len(mesh.polygons)
    co = np.zeros(verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    edge_verts = np.zeros(edge_count * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", edge_verts)
    corner_verts = np.zeros(corners, dtype=np.int32)
    corner_edges = np.zeros(corners, dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corner_verts)
    mesh.loops.foreach_get("edge_index", corner_edges)
    starts = np.zeros(faces, dtype=np.int32)
    counts = np.zeros(faces, dtype=np.int32)
    materials = np.zeros(faces, dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", starts)
    mesh.polygons.foreach_get("loop_total", counts)
    mesh.polygons.foreach_get("material_index", materials)
    # The faces split into triangles as Blender splits them (agent.health, bakers and exporters
    # draw these), on a copy with the object's rotation and scale applied: a quad's diagonal
    # follows its shape, so it is the same whether a scale is on the object or applied.
    world = mesh.copy()
    assert world is not None
    try:
        world.transform(Matrix(world_matrix(obj).tolist()).to_3x3().to_4x4())
        world.calc_loop_triangles()
        tri_corners = np.zeros(len(world.loop_triangles) * 3, dtype=np.int32)
        world.loop_triangles.foreach_get("loops", tri_corners)
    finally:
        bpy.data.meshes.remove(world)

    matrix = world_matrix(obj)  # Evaluated: a scale set since the last update counts.
    positions = co.reshape(-1, 3).astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
    edges = edge_verts.reshape(-1, 2).astype(np.int64)
    size = float(np.ptp(positions, axis=0).max()) if verts else 1.0
    quantum = max(size, 1e-12) * _QUANTUM
    lengths = np.round(np.linalg.norm(positions[edges[:, 1]] - positions[edges[:, 0]], axis=1) / quantum) * quantum

    starts64, counts64 = starts.astype(np.int64), counts.astype(np.int64)
    face_of = np.repeat(np.arange(faces, dtype=np.int64), counts64)
    cv, ce = corner_verts.astype(np.int64), corner_edges.astype(np.int64)
    nxt = np.arange(corners, dtype=np.int64) + 1
    if faces:
        nxt[starts64 + counts64 - 1] = starts64
    # Newell's normal: half its length is the polygon's area.
    cross = np.cross(positions[cv], positions[cv[nxt]])
    summed = np.add.reduceat(cross, starts64, axis=0) if faces else np.zeros((0, 3))
    length = np.linalg.norm(summed, axis=1)
    normals = summed / np.maximum(length, 1e-30)[:, None]

    face_count = np.bincount(ce, minlength=edge_count).astype(np.int64)
    order = np.argsort(ce, kind="stable")
    first = (np.cumsum(face_count) - face_count).astype(np.int64)
    edge_faces = np.full((edge_count, 2), -1, dtype=np.int64)
    has = face_count >= 1
    edge_faces[has, 0] = face_of[order[first[has]]]
    two = face_count >= 2
    edge_faces[two, 1] = face_of[order[first[two] + 1]]
    return Graph(positions, edges, lengths, cv, ce, starts64, counts64, face_of, edge_faces, face_count, normals,
                 length * 0.5, materials.astype(np.int64), tri_corners.reshape(-1, 3).astype(np.int64))


# ---------------------------------------------------------------------------------------------
# Visibility


def _directions(count: int) -> Floats:
    """``count`` directions spread evenly over the sphere (a Fibonacci lattice)."""
    i = np.arange(count, dtype=np.float64) + 0.5
    z = 1.0 - 2.0 * i / count
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = i * math.pi * (3.0 - math.sqrt(5.0))
    return np.stack((r * np.cos(phi), r * np.sin(phi), z), axis=1)


def edge_visibility(obj: bpy.types.Object, mesh_graph: Graph, *, directions: int, size: int, ground: bool) -> Floats:
    """
    Per edge, the weighted share of ``directions`` from which its midpoint is the front-most
    surface: an orthographic depth raster of the mesh from each direction, the midpoint visible
    when it is within two pixels of the depth there. ``ground``: directions more than 30 degrees
    below the horizon weigh a quarter.

    The raster is of a copy with the object's rotation and scale applied (removed after), as the
    unwrap's: Blender splits a quad along the diagonal its own shape picks, so with a scale left
    on the object the unscaled shape would pick it, and the silhouettes drawn would differ.
    """
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    if len(mesh_graph.edges) == 0:
        return np.zeros(0)
    world = mesh.copy()
    assert world is not None
    try:
        matrix = Matrix(world_matrix(obj).tolist())
        world.transform(matrix.to_3x3().to_4x4())
        to_world = Matrix.Translation(matrix.translation.to_tuple())
        return _visibility(world, to_world, mesh_graph, directions, size, ground)
    finally:
        bpy.data.meshes.remove(world)


def _visibility(mesh: bpy.types.Mesh, to_world: Matrix, mesh_graph: Graph, directions: int, size: int,
                ground: bool) -> Floats:
    low, high = mesh_graph.positions.min(axis=0), mesh_graph.positions.max(axis=0)
    centre = Vector(((low + high) * 0.5).tolist())
    radius = max(float(np.linalg.norm(high - low)) * 0.5, 1e-6)
    middles = (mesh_graph.positions[mesh_graph.edges[:, 0]] + mesh_graph.positions[mesh_graph.edges[:, 1]]) * 0.5
    # Two pixels (2 x 2.1 radius / size of world) in NDC depth (2 / 3 radius per unit of world).
    tolerance = 2.8 / size
    seen = np.zeros(len(middles))
    total = 0.0
    for direction in _directions(directions):
        weight = _UNDERSIDE if ground and direction[2] < -0.5 else 1.0
        up = Vector((0.0, 0.0, 1.0)) if abs(direction[2]) < 0.99 else Vector((0.0, 1.0, 0.0))
        view, projection = _look(Vector(direction.tolist()), up, centre, radius)
        world_to_clip = np.array(projection @ view, dtype=np.float64)
        depth = np.full(size * size, np.inf, dtype=np.float32)
        _ = _agent.raster_view(mesh, _flatten(projection @ view @ to_world), size, size, "DEPTH", depth_buffer=depth)
        clip = middles @ world_to_clip[:3, :3].T + world_to_clip[:3, 3]  # orthographic: w is 1
        column = np.clip(np.floor((clip[:, 0] + 1.0) * 0.5 * size).astype(np.int64), 0, size - 1)
        row = np.clip(np.floor((clip[:, 1] + 1.0) * 0.5 * size).astype(np.int64), 0, size - 1)  # bottom first
        visible = clip[:, 2] <= depth[row * size + column].astype(np.float64) + tolerance
        seen += weight * visible
        total += weight
    return seen / total


# ---------------------------------------------------------------------------------------------
# Paths and cut graphs


def _adjacency(mesh_graph: Graph, allowed: Bools) -> list[list[tuple[int, int]]]:
    """Vertex -> [(neighbour, edge)] over the ``allowed`` edges."""
    adjacency: list[list[tuple[int, int]]] = [[] for _ in range(len(mesh_graph.positions))]
    for edge, (a, b) in zip(np.flatnonzero(allowed).tolist(), mesh_graph.edges[allowed].tolist(), strict=True):
        adjacency[a].append((b, edge))
        adjacency[b].append((a, edge))
    for links in adjacency:
        links.sort()  # ties go by vertex index, not edge order (which can differ for the same mesh)
    return adjacency


def _shortest(adjacency: list[list[tuple[int, int]]], weights: list[float], sources: list[int]
              ) -> tuple[list[float], list[int]]:
    """Dijkstra from ``sources``: per vertex its distance and the edge to its parent (-1 for none)."""
    dist = [math.inf] * len(adjacency)
    parent = [-1] * len(adjacency)
    heap: list[tuple[float, int]] = []
    for source in sources:
        dist[source] = 0.0
        heap.append((0.0, source))
    heapq.heapify(heap)
    while heap:
        d, vertex = heapq.heappop(heap)
        if d > dist[vertex]:
            continue
        for neighbour, edge in adjacency[vertex]:
            candidate = d + weights[edge]
            if candidate < dist[neighbour]:
                dist[neighbour] = candidate
                parent[neighbour] = edge
                heapq.heappush(heap, (candidate, neighbour))
    return dist, parent


def _trace(mesh_graph: Graph, parent: list[int], vertex: int, into: Bools) -> None:
    """Mark the parent edges from ``vertex`` back to its source in ``into``, stopping at marked ones."""
    while (edge := parent[vertex]) >= 0 and not into[edge]:
        into[edge] = True
        a, b = int(mesh_graph.edges[edge, 0]), int(mesh_graph.edges[edge, 1])
        vertex = a if b == vertex else b


class _Sets:
    """Union-find."""

    def __init__(self, count: int) -> None:
        self.parent: list[int] = list(range(count))

    def root(self, i: int) -> int:
        parent = self.parent
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(self, a: int, b: int) -> bool:
        ra, rb = self.root(a), self.root(b)
        if ra == rb:
            return False
        self.parent[ra] = rb
        return True


def _cut_vertices(mesh_graph: Graph, seams: Bools) -> Bools:
    """Vertices on a seam or on the mesh's boundary (or a non-manifold edge)."""
    on_cut = np.zeros(len(mesh_graph.positions), dtype=np.bool_)
    on_cut[mesh_graph.edges[seams | (mesh_graph.face_count != 2)].ravel()] = True
    return on_cut


def prune_slits(mesh_graph: Graph, seams: Bools, keep: Bools) -> Bools:
    """
    ``seams`` without its dead ends: edges (not in ``keep``) running to a vertex no other cut
    or mesh border reaches, repeatedly. What is left closes loops or joins borders; a dead end
    only slits a chart, and its sides spread apart when unwrapped (fingers that overlap).
    """
    seams = seams.copy()
    removable = ~keep & (mesh_graph.face_count == 2)
    while True:
        cut = seams | (mesh_graph.face_count != 2)
        degree = np.bincount(mesh_graph.edges[cut].ravel(), minlength=len(mesh_graph.positions))
        dangling = seams & removable & ((degree[mesh_graph.edges[:, 0]] == 1) | (degree[mesh_graph.edges[:, 1]] == 1))
        if not dangling.any():
            return seams
        seams[dangling] = False


def mend(mesh_graph: Graph, seams: Bools, faces: Ints, keep: Bools, weights: Floats) -> Bools | None:
    """
    ``seams`` with the dead ends inside one island (``faces``) taken back (``prune_slits``, but
    ``keep``), and the island cut to a disc again: on a closed part they can be all its cuts,
    and Blender does not unwrap a closed chart. None when that changes nothing.
    """
    member = np.zeros(len(mesh_graph.starts), dtype=np.bool_)
    member[faces] = True
    inside = (mesh_graph.face_count == 2) & member[mesh_graph.edge_faces].all(axis=1)
    mended = cut_to_discs(mesh_graph, prune_slits(mesh_graph, seams, keep | ~inside), weights)
    return mended if (mended != seams).any() else None


def cut_to_discs(mesh_graph: Graph, seams: Bools, weights: Floats) -> Bools:
    """
    ``seams`` plus the cuts that make every chart (faces joined across uncut edges) a disc.

    A closed chart (one cut by no seam, or only by lone seam edges that touch no other cut: a slit
    of two sides, which Blender's unwrap cannot lay out) is first slit along the cheapest path
    between its two most distant vertices
    (a double Dijkstra sweep over edge lengths). Then, with every vertex on a cut or the boundary as one root, a
    shortest-path tree over the uncut edges and a maximum spanning cotree on the dual (each edge
    weighed by the loop it closes through the tree) leave 2g + b - 1 edges per chart of genus g
    with b boundaries; each, with its tree paths to the root, is cut (Erickson and Whittlesey's
    greedy loops, Eppstein's tree-cotree).
    """
    seams = seams | (mesh_graph.face_count > 2)
    weight_list = weights.tolist()
    length_list = mesh_graph.lengths.tolist()
    interior = mesh_graph.interior(seams)
    # A lone seam edge, touching no other cut, opens a slit of two sides that Blender's unwrap
    # cannot lay out: a chart cut only by such edges is closed.
    cut_degree = np.bincount(mesh_graph.edges[seams | (mesh_graph.face_count != 2)].ravel(),
                             minlength=len(mesh_graph.positions))
    lone = seams & (mesh_graph.face_count == 2) & (cut_degree[mesh_graph.edges].max(axis=1) == 1)
    on_cut = _cut_vertices(mesh_graph, seams & ~lone)

    faces = len(mesh_graph.starts)
    charts = _Sets(faces)
    for f0, f1 in mesh_graph.edge_faces[interior].tolist():
        _ = charts.join(f0, f1)
    chart_of = np.array([charts.root(f) for f in range(faces)], dtype=np.int64)
    bounded = np.zeros(faces, dtype=np.bool_)
    np.logical_or.at(bounded, chart_of[mesh_graph.face_of], on_cut[mesh_graph.corner_verts])
    closed = [int(c) for c in np.unique(chart_of) if not bounded[c]]
    if closed:
        adjacency = _adjacency(mesh_graph, interior)
        for chart in closed:
            verts = np.unique(mesh_graph.corner_verts[chart_of[mesh_graph.face_of] == chart]).tolist()
            # The two most distant vertices by length (by weight, the most visible would be), then
            # the cheapest path between them.
            dist, _parent = _shortest(adjacency, length_list, [verts[0]])
            far = _furthest(dist, verts)
            dist, _parent = _shortest(adjacency, length_list, [far])
            other = _furthest(dist, verts)
            _dist, parent = _shortest(adjacency, weight_list, [far])
            _trace(mesh_graph, parent, other, seams)
        interior = mesh_graph.interior(seams)
    on_cut = _cut_vertices(mesh_graph, seams)

    adjacency = _adjacency(mesh_graph, interior)
    dist, parent = _shortest(adjacency, weight_list, np.flatnonzero(on_cut).tolist())
    tree = np.zeros(len(mesh_graph.edges), dtype=np.bool_)
    tree[[edge for edge in parent if edge >= 0]] = True
    candidates = np.flatnonzero(interior & ~tree)
    distance = np.array([d if math.isfinite(d) else 1e30 for d in dist])
    loop = distance[mesh_graph.edges[candidates, 0]] + distance[mesh_graph.edges[candidates, 1]] + weights[candidates]
    cotree = _Sets(faces)
    marked = np.zeros(len(mesh_graph.edges), dtype=np.bool_)
    low = mesh_graph.edges[candidates].min(axis=1)
    high = mesh_graph.edges[candidates].max(axis=1)
    for edge in candidates[np.lexsort((high, low, -loop))].tolist():
        f0, f1 = int(mesh_graph.edge_faces[edge, 0]), int(mesh_graph.edge_faces[edge, 1])
        if cotree.join(f0, f1):
            continue
        marked[edge] = True  # closes a loop: cut it and its tree paths to the root
        for vertex in mesh_graph.edges[edge].tolist():
            _trace(mesh_graph, parent, vertex, marked)
    return seams | marked


#: A cut's path keeps to points whose difference of distances is within this fraction of its
#: largest of the cut's level (the next band when none fits).
_BANDS = (0.1, 0.2, 0.4)
#: Where each cut is tried: the share of the island's area on one side (percent).
_SHARES = (50.0, 25.0, 75.0)


def _furthest(dist: list[float], among: Sequence[int]) -> int:
    return max(among, key=lambda v: (dist[v] if math.isfinite(dist[v]) else -1.0, -v))


@dataclass
class _Surface:
    """One island as a surface: a vertex on a seam inside it is one point per side."""

    face_count: int
    local_face: Ints  # corner (island order) -> island face
    point_of: Ints  # corner (island order) -> point
    sides: Ints  # sides x 2 points
    uses: Ints  # sides: faces using it (1 on the boundary)
    side_edge: Ints  # sides -> mesh edge
    side_faces: Ints  # sides x 2: island faces (-1 for none)
    every: list[list[tuple[int, int]]]  # point -> [(point, side)] over all sides
    inner: list[list[tuple[int, int]]]  # the same over sides inside
    lengths: list[float]  # sides
    rim: Bools  # points on the boundary
    ends: Bools  # boundary points a cut can start from (with a side inside)


def _surface(mesh_graph: Graph, seams: Bools, faces: Ints) -> _Surface:
    counts = mesh_graph.counts[faces]
    corner_ranges = [np.arange(start, start + count, dtype=np.int64)
                     for start, count in zip(mesh_graph.starts[faces].tolist(), counts.tolist(), strict=True)]
    corners = np.concatenate(corner_ranges)
    following = np.concatenate([np.roll(r, -1) for r in corner_ranges])
    local_face = np.repeat(np.arange(len(faces), dtype=np.int64), counts)
    place = {int(c): i for i, c in enumerate(corners.tolist())}
    # Corners at one vertex are one point where an uncut edge inside the island joins their faces.
    at = {(int(f), int(v)): place[int(c)]
          for f, v, c in zip(mesh_graph.face_of[corners].tolist(), mesh_graph.corner_verts[corners].tolist(),
                             corners.tolist(), strict=True)}
    member = np.zeros(len(mesh_graph.starts), dtype=np.bool_)
    member[faces] = True
    joined = mesh_graph.interior(seams) & member[np.maximum(mesh_graph.edge_faces[:, 0], 0)] & \
        member[np.maximum(mesh_graph.edge_faces[:, 1], 0)]
    groups = _Sets(len(corners))
    for (f0, f1), (v0, v1) in zip(mesh_graph.edge_faces[joined].tolist(), mesh_graph.edges[joined].tolist(),
                                  strict=True):
        _ = groups.join(at[f0, v0], at[f1, v0])
        _ = groups.join(at[f0, v1], at[f1, v1])
    _roots, point_of = np.unique([groups.root(i) for i in range(len(corners))], return_inverse=True)
    point_of = point_of.ravel().astype(np.int64)
    # Number the points by vertex, then by their first face (faces in order of their sorted vertices):
    # ties then break the same way however the mesh orders its faces and corners.
    verts = mesh_graph.corner_verts[corners].astype(np.int64)
    face_verts = np.full((len(faces), int(counts.max())), -1, dtype=np.int64)
    face_verts[local_face, np.arange(len(corners)) - np.repeat(np.cumsum(counts) - counts, counts)] = verts
    face_verts.sort(axis=1)
    face_rank = np.empty(len(faces), dtype=np.int64)
    face_rank[np.lexsort(face_verts.T[::-1])] = np.arange(len(faces))
    points = int(point_of.max()) + 1
    point_vertex = np.zeros(points, dtype=np.int64)
    point_vertex[point_of] = verts
    point_face = np.full(points, len(faces), dtype=np.int64)
    np.minimum.at(point_face, point_of, face_rank[local_face])
    renumber = np.empty(points, dtype=np.int64)
    renumber[np.lexsort((point_face, point_vertex))] = np.arange(points)
    point_of = renumber[point_of]
    ends = np.column_stack((point_of, point_of[[place[int(c)] for c in following.tolist()]]))
    ends.sort(axis=1)
    sides, side_of, uses = np.unique(ends, axis=0, return_inverse=True, return_counts=True)
    side_of = side_of.ravel()
    side_edge = np.zeros(len(sides), dtype=np.int64)
    side_edge[side_of] = mesh_graph.corner_edges[corners]
    order = np.argsort(side_of, kind="stable")
    first_use = np.searchsorted(side_of[order], np.arange(len(sides)))
    side_faces = np.full((len(sides), 2), -1, dtype=np.int64)
    side_faces[:, 0] = local_face[order[first_use]]
    two = uses == 2
    side_faces[two, 1] = local_face[order[first_use[two] + 1]]
    every: list[list[tuple[int, int]]] = [[] for _ in range(points)]
    inner: list[list[tuple[int, int]]] = [[] for _ in range(points)]
    for side, (a, b) in enumerate(sides.tolist()):
        every[a].append((b, side))
        every[b].append((a, side))
        if uses[side] == 2:
            inner[a].append((b, side))
            inner[b].append((a, side))
    rim = np.zeros(points, dtype=np.bool_)
    rim[sides[uses == 1].ravel()] = True
    has_inner = np.array([len(links) > 0 for links in inner], dtype=np.bool_)
    return _Surface(len(faces), local_face, point_of, sides, uses, side_edge, side_faces, every, inner,
                    mesh_graph.lengths[side_edge].tolist(), rim, rim & has_inner)


def _route(surface: _Surface, start: int, goal: int, allowed: Bools, cost: list[float]) -> list[int] | None:
    """The sides of the cheapest path over inner sides from ``goal`` back to ``start`` through ``allowed`` points."""
    banded = [[(q, side) for q, side in links if allowed[q]] if allowed[p] else []
              for p, links in enumerate(surface.inner)]
    dist, parent = _shortest(banded, cost, [start])
    if start == goal or not math.isfinite(dist[goal]):
        return None
    route: list[int] = []
    point = goal
    while (side := parent[point]) >= 0:
        route.append(side)
        a, b = int(surface.sides[side, 0]), int(surface.sides[side, 1])
        point = a if b == point else b
    return route


def _smaller_piece(surface: _Surface, cut: list[int], face_areas: Floats) -> float:
    """The area of the smaller piece when ``cut`` (sides) parts the island in two, else 0."""
    keep = surface.uses == 2
    keep[cut] = False
    sets = _Sets(surface.face_count)
    for f0, f1 in surface.side_faces[keep].tolist():
        _ = sets.join(f0, f1)
    _roots, piece = np.unique([sets.root(f) for f in range(surface.face_count)], return_inverse=True)
    areas = np.bincount(piece.ravel(), weights=face_areas)
    return float(areas.min()) if len(areas) == 2 else 0.0


def _best_stretch(surface: _Surface, route: list[int], goal: int, face_areas: Floats) -> list[int] | None:
    """
    A path between boundary points that touches the boundary on its way parts the island once
    per stretch between touches: the mesh edges of the stretch whose smaller piece is largest.
    """
    stretches: list[list[int]] = [[]]
    point = goal
    for side in route:
        a, b = int(surface.sides[side, 0]), int(surface.sides[side, 1])
        point = a if b == point else b
        stretches[-1].append(side)
        if surface.rim[point]:
            stretches.append([])
    scored = [(_smaller_piece(surface, stretch, face_areas), stretch) for stretch in stretches if stretch]
    best = max(scored, key=lambda item: item[0], default=None)
    if best is None or best[0] <= 0.0:
        return None
    return sorted({int(surface.side_edge[side]) for side in best[1]})


def _arcs(surface: _Surface, end_a: int, end_b: int) -> tuple[list[int], list[int]] | None:
    """The boundary from ``end_a`` to ``end_b`` each way round (without them), or None when it is not one loop."""
    border: dict[int, list[int]] = {}
    for a, b in surface.sides[surface.uses == 1].tolist():
        border.setdefault(a, []).append(b)
        border.setdefault(b, []).append(a)
    if len(border.get(end_a, ())) != 2 or len(border.get(end_b, ())) != 2:
        return None
    arcs: list[list[int]] = []
    for first in sorted(border[end_a]):
        arc: list[int] = []
        previous, point = end_a, first
        while point != end_b:
            if point == end_a or len(border[point]) != 2 or len(arc) > len(border):
                return None
            arc.append(point)
            n0, n1 = border[point]
            previous, point = point, n1 if n0 == previous else n0
        arcs.append(arc)
    return (arcs[0], arcs[1]) if arcs[0] and arcs[1] else None


def _level_cut(mesh_graph: Graph, surface: _Surface, faces: Ints, dist_a: list[float], dist_b: list[float],
               cost: list[float], share: float = 50.0) -> list[int] | None:
    """
    Mesh edges parting the island where ``dist_a - dist_b`` crosses its area-weighted median
    (halves of equal area): the cheapest path within a band around that level between the two
    furthest boundary points it meets; where that touches the boundary on its way, the stretch
    between touches leaving the most even pieces. None when there is none.
    """
    difference = np.array(dist_a) - np.array(dist_b)
    if not np.isfinite(difference).all():
        return None
    span = float(np.abs(difference).max())
    if span <= 0.0:
        return None
    face_difference = np.bincount(surface.local_face, weights=difference[surface.point_of],
                                  minlength=surface.face_count) / mesh_graph.counts[faces]
    level = weighted_percentiles(face_difference, mesh_graph.areas[faces] + 1e-30, (share,))[0]
    near_a = face_difference < level
    level_cut = (surface.uses == 2) & \
        (near_a[surface.side_faces[:, 0]] != near_a[np.maximum(surface.side_faces[:, 1], 0)])
    if not near_a.any() or near_a.all() or not level_cut.any():
        return None
    crossing = [int(q) for q in np.unique(surface.sides[level_cut].ravel()).tolist() if surface.rim[q]]
    if len(crossing) >= 2:
        # Where it meets the boundary more than twice (a ragged level), the two furthest apart.
        start = _furthest(_shortest(surface.every, surface.lengths, [crossing[0]])[0], crossing)
        goal = _furthest(_shortest(surface.every, surface.lengths, [start])[0], [q for q in crossing if q != start])
        off = np.abs(difference - level) / span
        for band in _BANDS:
            allowed = off <= band
            allowed[start] = allowed[goal] = True
            route = _route(surface, start, goal, allowed, cost)
            if route:
                return _best_stretch(surface, route, goal, mesh_graph.areas[faces])
    return None


def split_candidates(mesh_graph: Graph, seams: Bools, faces: Ints, weights: Floats) -> list[list[int]]:
    """
    Ways to cut one island (``faces``, a disc) in two, each a list of mesh edges:

    - along: its boundary parted at its two furthest boundary points into two sides; the cut
      runs between those points where the distances to the two sides balance (down the middle of
      a strip: thin strips flatten best);
    - across: where the distances to its two furthest points balance.

    Each is placed to leave halves of equal area, and routed by the cheapest path (by
    ``weights``) near that level; distances are over edge lengths. A cut meets the boundary only
    at its ends, so it parts the island in two.
    """
    if len(faces) < 2:
        return []
    surface = _surface(mesh_graph, seams, faces)
    points = len(surface.every)
    cost = weights[surface.side_edge].tolist()
    found: list[list[int]] = []
    ends = np.flatnonzero(surface.ends).tolist()
    if len(ends) >= 2:
        sweep = _shortest(surface.every, surface.lengths, [ends[0]])[0]
        end_a = _furthest(sweep, ends)
        from_a = _shortest(surface.every, surface.lengths, [end_a])[0]
        end_b = _furthest(from_a, [e for e in ends if e != end_a])
        arcs = _arcs(surface, end_a, end_b)
        if arcs is not None:
            to_a = _shortest(surface.every, surface.lengths, arcs[0])[0]
            to_b = _shortest(surface.every, surface.lengths, arcs[1])[0]
            for share in _SHARES:
                along = _level_cut(mesh_graph, surface, faces, to_a, to_b, cost, share)
                if along and along not in found:
                    found.append(along)
    seed_a = _furthest(_shortest(surface.every, surface.lengths, [0])[0], range(points))
    dist_a = _shortest(surface.every, surface.lengths, [seed_a])[0]
    seed_b = _furthest(dist_a, range(points))
    dist_b = _shortest(surface.every, surface.lengths, [seed_b])[0]
    for share in _SHARES:
        across = _level_cut(mesh_graph, surface, faces, dist_a, dist_b, cost, share)
        if across and across not in found:
            found.append(across)
    return found


def lengthen(mesh_graph: Graph, seams: Bools, faces: Ints, weights: Floats) -> list[int] | None:
    """
    A slit lengthening one island's (``faces``, a disc) boundary into it, as mesh edges: the
    cheapest path (by ``weights``) from the boundary to the point furthest from it (over edge
    lengths). A long part opened only at one end (an arm cut at the shoulder) flattens once slit
    down its length, while every cut across it is a ring meeting no boundary. The island stays
    one piece. None when no point lies inside it.
    """
    if len(faces) < 2:
        return None
    surface = _surface(mesh_graph, seams, faces)
    starts = np.flatnonzero(surface.ends).tolist()
    if not starts:
        return None
    reach = _shortest(surface.inner, surface.lengths, starts)[0]
    tip = _furthest(reach, range(len(reach)))
    if not math.isfinite(reach[tip]) or reach[tip] <= 0.0:
        return None
    parent = _shortest(surface.inner, weights[surface.side_edge].tolist(), starts)[1]
    path: set[int] = set()
    point = tip
    while (side := parent[point]) >= 0:
        path.add(int(surface.side_edge[side]))
        a, b = int(surface.sides[side, 0]), int(surface.sides[side, 1])
        point = a if b == point else b
    return sorted(path)


def components(count: int, a: Ints, b: Ints) -> Ints:
    """Each of ``count`` items' label: the smallest item it is linked to through ``a[i]``-``b[i]`` links."""
    parent = np.arange(count)
    while True:
        pa, pb = parent[a], parent[b]
        differ = pa != pb
        if not differ.any():
            return parent
        np.minimum.at(parent, np.maximum(pa, pb)[differ], np.minimum(pa, pb)[differ])  # hook roots onto roots
        while True:  # point every item at its root
            jumped = parent[parent]
            if np.array_equal(jumped, parent):
                break
            parent = jumped


def charts(mesh_graph: Graph, seams: Bools) -> Ints:
    """
    Each face's chart: faces joined across uncut edges, numbered from 0 in the order of each
    chart's lowest face.
    """
    pairs = mesh_graph.edge_faces[mesh_graph.interior(seams)]
    a, b = pairs[:, 0], pairs[:, 1]
    label = np.arange(len(mesh_graph.starts), dtype=np.int64)
    # Each chart's lowest face, by hooking each tree's root under the lower root across an
    # uncut edge, then jumping pointers to the roots: a few rounds, all in numpy.
    while True:
        la, lb = label[a], label[b]
        apart = la != lb
        if not apart.any():
            break
        low = np.minimum(la[apart], lb[apart])
        np.minimum.at(label, la[apart], low)
        np.minimum.at(label, lb[apart], low)
        while True:
            jumped = label[label]
            if np.array_equal(jumped, label):
                break
            label = jumped
    _roots, labels = np.unique(label, return_inverse=True)
    return labels.ravel().astype(np.int64)


def _crossing_all(a: Floats, b: Floats) -> bool:
    """``_crossing`` by testing every pair, in blocks of 512 segments."""
    for low in range(0, len(a), 512):
        p, q = a[low:low + 512, None], b[low:low + 512, None]
        d1 = _orient(p, q, a[None]) * _orient(p, q, b[None])
        d2 = _orient(a[None], b[None], p) * _orient(a[None], b[None], q)
        if np.any((d1 < 0.0) & (d2 < 0.0)):
            return True
    return False


#: ``_crossing`` tests every pair of a cell holding more segments than this (a collapsed island).
_CROWDED = 512


def _crossing(a: Floats, b: Floats) -> bool:
    """
    Whether two of the segments ``a[i]``-``b[i]`` cross (strictly: segments meeting at an end do
    not). Only segments sharing a cell of a grid about as fine as they are long are tested, not
    every pair: a long boundary costs about its length, not its length squared. Two segments that
    cross share the cell where they do.
    """
    count = len(a)
    if count < 2:
        return False
    low, high = np.minimum(a, b), np.maximum(a, b)
    extent = float(np.ptp(np.vstack((low, high)), axis=0).max())
    # Cells of the median segment's length, but no more than about the segment count of them.
    cell = max(float(np.median(np.linalg.norm(b - a, axis=1))), extent / math.sqrt(count), 1e-12)
    origin = low.min(axis=0)
    first = np.floor((low - origin) / cell).astype(np.int64)
    spans = np.floor((high - origin) / cell).astype(np.int64) - first + 1
    per = spans[:, 0] * spans[:, 1]
    if int(per.sum()) > 16 * count + 1024:  # Long segments over many cells: every pair is cheaper.
        return _crossing_all(a, b)
    segment = np.repeat(np.arange(count), per)
    offset = np.arange(len(segment)) - np.repeat(np.cumsum(per) - per, per)
    across = spans[segment, 0]
    key = (first[segment, 0] + offset % across) * (int((first[:, 1] + spans[:, 1]).max()) + 1) + \
        first[segment, 1] + offset // across
    order = np.argsort(key, kind="stable")
    key, segment = key[order], segment[order]
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    sizes = np.diff(np.r_[starts, len(key)])
    for start in starts[sizes > _CROWDED].tolist():
        members = segment[start:start + int(sizes[starts == start][0])]
        if _crossing_all(a[members], b[members]):
            return True
    # Every pair within each other cell, cells of one size at a time.
    for size in np.unique(sizes[(sizes > 1) & (sizes <= _CROWDED)]).tolist():
        i, j = np.triu_indices(size, k=1)
        cells = starts[sizes == size]
        for chunk in range(0, len(cells), max(1, (1 << 16) // len(i))):
            block = cells[chunk:chunk + max(1, (1 << 16) // len(i)), None]
            pi, qi = segment[block + i[None]].ravel(), segment[block + j[None]].ravel()
            p, q, r, t = a[pi], b[pi], a[qi], b[qi]
            d1 = _orient(p, q, r) * _orient(p, q, t)
            d2 = _orient(r, t, p) * _orient(r, t, q)
            if np.any((d1 < 0.0) & (d2 < 0.0)):
                return True
    return False


def folded(mesh_graph: Graph, uvs: Floats, labels: Ints, seams: Bools, which: Sequence[int] | None = None) -> Bools:
    """
    Per chart (``labels``; only ``which`` are tested), whether its UVs overlap themselves: one of
    its triangles (its faces split as Blender splits them, which ``agent.health``, bakers and
    exporters draw) is flipped, or two of its boundary edges (seams, or edges without two faces)
    cross in UV space. With no triangle flipped, the second is the only way an island overlaps
    itself. A quad made concave flips a triangle when its reflex corner is off the diagonal.
    """
    count = int(labels.max()) + 1 if len(labels) else 0
    tested = np.ones(count, dtype=np.bool_) if which is None else np.isin(np.arange(count), list(which))
    following = np.arange(len(mesh_graph.corner_verts)) + 1
    ends = mesh_graph.starts + mesh_graph.counts
    following[ends - 1] = mesh_graph.starts
    tri_uvs = uvs[mesh_graph.tris]
    signed = _orient(tri_uvs[:, 0], tri_uvs[:, 1], tri_uvs[:, 2])
    tri_chart = labels[mesh_graph.face_of[mesh_graph.tris[:, 0]]]
    # Flipped beyond rounding: a sliver's or degenerate face's sign is a hair either side of 0.
    mean = np.bincount(tri_chart, weights=np.abs(signed), minlength=count) / \
        np.maximum(np.bincount(tri_chart, minlength=count), 1)
    result = np.zeros(count, dtype=np.bool_)
    result[tri_chart[signed < -_FLIP * mean[tri_chart]]] = True
    result &= tested
    border = seams | (mesh_graph.face_count != 2)
    on_border = border[mesh_graph.corner_edges]
    chart_of = labels[mesh_graph.face_of]
    for chart in np.flatnonzero(tested & ~result).tolist():
        border_corners = np.flatnonzero(on_border & (chart_of == chart))
        if len(border_corners) < 4:
            continue
        result[chart] = _crossing(uvs[border_corners], uvs[following[border_corners]])
    return result


def _orient(p: Floats, q: Floats, r: Floats) -> Floats:
    return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])


def worst_stretch(mesh_graph: Graph, uvs: Floats, labels: Ints, faces: Ints) -> float:
    """The highest area-weighted 95th percentile of area distortion over the charts of ``faces``."""
    area, _angle, valid = distortion(mesh_graph, uvs, labels)
    worst = 0.0
    for chart in np.unique(labels[faces]).tolist():
        chosen = valid & (labels == chart)
        if chosen.any():
            worst = max(worst, weighted_percentiles(area[chosen], mesh_graph.areas[chosen], (95.0,))[0])
    return worst


# ---------------------------------------------------------------------------------------------
# Distortion


def distortion(mesh_graph: Graph, uvs: Floats, islands: Ints) -> tuple[Floats, Floats, Bools]:
    """
    Per face: area distortion ``|log2(r / R)|`` (r its UV to world area ratio, R its island's),
    angle distortion (the mean difference of its corner angles, degrees), and whether it has
    area in both.
    """
    faces = len(mesh_graph.starts)
    corners = len(mesh_graph.corner_verts)
    nxt = np.arange(corners, dtype=np.int64) + 1
    prv = np.arange(corners, dtype=np.int64) - 1
    if faces:
        nxt[mesh_graph.starts + mesh_graph.counts - 1] = mesh_graph.starts
        prv[mesh_graph.starts] = mesh_graph.starts + mesh_graph.counts - 1
    cross = uvs[:, 0] * uvs[nxt, 1] - uvs[nxt, 0] * uvs[:, 1]
    uv_area = np.abs(np.add.reduceat(cross, mesh_graph.starts) * 0.5) if faces else np.zeros(0)
    valid = (uv_area > 1e-12) & (mesh_graph.areas > 1e-12)
    count = int(islands.max()) + 1 if len(islands) else 0
    island_uv = np.bincount(islands[valid], weights=uv_area[valid], minlength=count)
    island_3d = np.bincount(islands[valid], weights=mesh_graph.areas[valid], minlength=count)
    ratio = np.divide(island_uv, island_3d, out=np.ones(count), where=island_3d > 0.0)
    area = np.zeros(faces)
    area[valid] = np.abs(np.log2(uv_area[valid] / mesh_graph.areas[valid] / ratio[islands[valid]]))

    def corner_angles(points: Floats) -> Floats:
        a = points[prv] - points
        b = points[nxt] - points
        cross_ab = np.cross(a, b) if points.shape[1] == 3 else a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        sine = np.linalg.norm(cross_ab, axis=1) if cross_ab.ndim == 2 else np.abs(cross_ab)
        return np.arctan2(sine, np.einsum("ij,ij->i", a, b))

    difference = np.abs(corner_angles(mesh_graph.positions[mesh_graph.corner_verts]) - corner_angles(uvs))
    angle = np.degrees(np.add.reduceat(difference, mesh_graph.starts) / mesh_graph.counts) if faces else np.zeros(0)
    angle[~valid] = 0.0
    return area, angle, valid


def stretch(obj: bpy.types.Object, uv_map: str | None = None) -> dict[str, float | int | None]:
    """
    The summary of ``obj``'s area distortion (as ``distortion``, weighted by world area), as
    ``auto_seams`` reports it: for comparing other unwraps.
    """
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    active = mesh.uv_layers.active
    if uv_map is None and active is None:
        raise ValueError(f"{obj.name!r} has no UV map")
    name = uv_map if uv_map is not None else cast("bpy.types.MeshUVLoopLayer", active).name
    uvs = np.zeros(len(mesh.loops) * 2, dtype=np.float32)
    mesh.uv_layers[name].uv.foreach_get("vector", uvs)
    islands = np.frombuffer(_agent.uv_islands(mesh, name), dtype=np.int32).astype(np.int64)
    mesh_graph = graph(obj)
    area, _angle, valid = distortion(mesh_graph, uvs.reshape(-1, 2).astype(np.float64), islands)
    return summary(area[valid], weights=mesh_graph.areas[valid])


# ---------------------------------------------------------------------------------------------
# Unwrapping


@final
class Unwrapper:
    """
    Unwraps a copy of ``obj``'s mesh in world space (Blender's unwrap ignores the object's scale),
    on a temporary object in a temporary scene: the original's geometry, shape keys, UV maps and
    modes, the scene's selection and active object, and its unwrap settings (which Blender's
    unwrap overwrites with the options it is given) are never touched. Both are removed on exit.
    ``uv_map`` is made on the copy when missing; pinned UVs are let go (they would steer it).
    """

    def __init__(self, obj: bpy.types.Object, uv_map: str, method: str) -> None:
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        self._method: UnwrapMethod = cast("UnwrapMethod", method)
        self._uv_map = uv_map
        copied = mesh.copy()
        assert copied is not None
        self._mesh: bpy.types.Mesh = copied
        self._temp = bpy.data.objects.new("agent_seams_unwrap", self._mesh)
        self._scene = bpy.data.scenes.new("agent_seams_unwrap")
        self._layer = self._scene.view_layers[0]
        try:
            self._scene.collection.objects.link(self._temp)
            self._layer.objects.active = self._temp
            self._temp.select_set(True, view_layer=self._layer)
            if self._mesh.shape_keys is not None:
                self._temp.shape_key_clear()
            # Mirrored too: the corners keep their order, so the faces flatten the same way round.
            self._mesh.transform(Matrix(world_matrix(obj).tolist()).to_3x3().to_4x4())
            for items in (self._mesh.vertices, self._mesh.edges, self._mesh.polygons):
                items.foreach_set("hide", np.zeros(len(items), dtype=np.bool_))
            if self._mesh.uv_layers.get(uv_map) is None and self._mesh.uv_layers.new(name=uv_map) is None:
                raise ValueError(f"{obj.name!r} has no UV map {uv_map!r}, and no room for another")
            layer = self._mesh.uv_layers[uv_map]
            self._mesh.uv_layers.active = layer
            if len(layer.pin):
                layer.pin.foreach_set("value", np.zeros(len(layer.pin), dtype=np.bool_))
        except BaseException:
            self._remove()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None,
                 traceback: TracebackType | None) -> None:
        self._remove()

    def _context(self) -> AbstractContextManager[object]:
        return bpy.context.temp_override(scene=self._scene, view_layer=self._layer, object=self._temp,
                                         active_object=self._temp, selected_objects=[self._temp],
                                         selected_editable_objects=[self._temp])

    def _remove(self) -> None:
        if self._temp.mode != 'OBJECT':
            with self._context():
                _ = bpy.ops.object.mode_set(mode='OBJECT')
        bpy.data.objects.remove(self._temp)
        bpy.data.meshes.remove(self._mesh)
        bpy.data.scenes.remove(self._scene)

    def unwrap(self, seams: Bools, faces: Ints | None = None, iterations: int = FULL_ITERATIONS
               ) -> tuple[Floats, Ints]:
        """
        Unwrap with these seams: the UVs (corners x 2) and each face's island. ``faces``: only
        these (the rest keep their UVs, and the islands are then the copy's as they lie).
        ``iterations``: Minimum Stretch's.
        """
        self._mesh.edges.foreach_set("use_seam", seams)
        chosen = np.ones(len(self._mesh.polygons), dtype=np.bool_)
        if faces is not None:
            chosen[:] = False
            chosen[faces] = True
        corner_verts = np.zeros(len(self._mesh.loops), dtype=np.int32)
        self._mesh.loops.foreach_get("vertex_index", corner_verts)
        starts = np.zeros(len(self._mesh.polygons), dtype=np.int32)
        self._mesh.polygons.foreach_get("loop_start", starts)
        counts = np.zeros(len(self._mesh.polygons), dtype=np.int32)
        self._mesh.polygons.foreach_get("loop_total", counts)
        verts = np.zeros(len(self._mesh.vertices), dtype=np.bool_)
        verts[corner_verts[np.repeat(chosen, counts)]] = True
        self._mesh.polygons.foreach_set("select", chosen)
        self._mesh.vertices.foreach_set("select", verts)
        edge_verts = np.zeros(len(self._mesh.edges) * 2, dtype=np.int32)
        self._mesh.edges.foreach_get("vertices", edge_verts)
        self._mesh.edges.foreach_set("select", verts[edge_verts.reshape(-1, 2)].all(axis=1))
        with self._context():
            _ = bpy.ops.object.mode_set(mode='EDIT')
            try:
                # Every option given: one left out is taken from the last unwrap's. Outside the
                # window's scene the edit object must be named.
                with bpy.context.temp_override(edit_object=self._temp):
                    _ = bpy.ops.uv.unwrap(method=self._method, fill_holes=True, correct_aspect=False,
                                          use_subsurf_data=False, use_original_bounds=False,
                                          margin_method='SCALED', margin=0.0, no_flip=False,
                                          iterations=iterations, use_weights=False)
            finally:
                _ = bpy.ops.object.mode_set(mode='OBJECT')
        uvs = np.zeros(len(self._mesh.loops) * 2, dtype=np.float32)
        self._mesh.uv_layers[self._uv_map].uv.foreach_get("vector", uvs)
        points = uvs.reshape(-1, 2).astype(np.float64)
        islands = np.frombuffer(_agent.uv_islands(self._mesh, self._uv_map), dtype=np.int32).astype(np.int64)
        return points, islands
