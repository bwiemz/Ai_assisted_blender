# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The stubs give foreach_get/foreach_set an ndarray of unknown dtype, and bmesh.ops results no types:
# pyright: reportUnknownMemberType=false

"""
The hero's base meshes, as data this package owns: ``data/hero_base.blend``, made once by
``tools/agent/hero/build_base.py`` from two CC0 sources (``data/LICENSES.md``).

- ``HeroBase.Body``: MPFB2 2.0.18's default human (its bundled base mesh), its helper geometry
  removed and its head cut away below the jaw on one quad ring, so its neck is one open loop. Its
  20 shape keys are MPFB2's build targets, each end a key of its own (slider 0 to 1):
  ``build_<name>`` and ``build_<name>_low`` for the macros muscle, weight, height and
  proportions, and the measured chest, waist, hips, shoulders, legs and arms.
- ``HeroBase.Head``: Blender Studio's Human Base Meshes v1.4.1 ``Head - Stylized``, its neck cut
  at its narrowest ring (where its wall is upright, as the body's is at its cut), so its neck is
  one open loop.

Each object holds ``agent_provenance``: ``{"source", "version", "licence", "url"}``.

:func:`join_neck` joins a head to a body at their open neck loops: one closed mesh whose parts are
``body``, ``neck`` (the bridge) and ``head``, and whose body shape keys carry the head along.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix
from mathutils.bvhtree import BVHTree

from .. import _weights
from .._numbers import shown, whole
from .._result import returns
from ..parts import assign as _assign_parts
from ..parts import join as _join_objects

__all__ = ("DATA", "KINDS", "OBJECTS", "join_neck", "load", "topology_hash")

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]

#: The bundled file.
DATA = Path(__file__).with_name("data") / "hero_base.blend"
#: Each kind :func:`load` takes, and its object's name in :data:`DATA`.
OBJECTS: dict[str, str] = {"BODY": "HeroBase.Body", "HEAD": "HeroBase.Head"}
#: The kinds :func:`load` takes.
KINDS: tuple[str, ...] = tuple(OBJECTS)
_LFS_POINTER = b"version https://git-lfs"
_TOPOLOGY_TAG = b"agent-hero-topology/1:"


def load(which: str) -> bpy.types.Object:
    """
    Append a base mesh from :data:`DATA` into the scene's collection: a new object and mesh each
    time, named the Blender way (``HeroBase.Body``, then ``HeroBase.Body.001``).

    :param which: ``"BODY"`` or ``"HEAD"``.
    :return: The object.
    :raises TypeError: For a ``which`` that is not a string.
    :raises ValueError: For an unknown ``which``, or a bundled file that is missing or a Git LFS
        pointer not yet fetched.
    """
    if not isinstance(cast(object, which), str):
        raise TypeError(f"which must be one of {', '.join(KINDS)}, not {shown(which)}")
    if which not in OBJECTS:
        raise ValueError(f"which must be one of {', '.join(KINDS)}, not {which!r}")
    if not DATA.is_file():
        raise ValueError(f"the hero base data {str(DATA)!r} is missing")
    with DATA.open("rb") as handle:
        if handle.read(len(_LFS_POINTER)) == _LFS_POINTER:
            raise ValueError(f"{str(DATA)!r} is a Git LFS pointer: fetch it with `git lfs pull`")
    scene = bpy.context.scene
    if scene is None:
        raise ValueError("no scene to load the hero base into")
    libraries: Any = bpy.data.libraries  # The type stubs give `load` no context-manager type.
    with libraries.load(str(DATA), link=False) as (_source, target):
        target.objects = [OBJECTS[which]]
    obj = cast("bpy.types.Object | None", cast(object, target.objects[0]))  # Names in, objects out.
    if obj is None:
        raise ValueError(f"{str(DATA)!r} holds no object {OBJECTS[which]!r}")
    obj.use_fake_user = False
    if obj.data is not None:
        obj.data.use_fake_user = False
    scene.collection.objects.link(obj)
    return obj


# --- Joining a head to a body at the neck --------------------------------------------------------

#: How many rows into its neck an edge-ring cut runs, where those rows are quads (fewer otherwise).
_CUT_ROWS = 2
#: The most bridge rings :func:`join_neck` makes.
_MOST_RINGS = 16


@dataclass
class _Side:
    """One side's neck loop, after its cuts, in the body's space: per loop vertex in bridge order."""

    loop: list[int]  # vertex indices in the side's own mesh
    co: Floats  # (n, 3)
    out: Floats  # (n, 3) unit: the way the surface leaves the side there
    normal: Floats  # (n, 3) unit: the smooth normal of the side's own faces
    spacing: float  # the mean length of the edges from the loop into the side
    uvs: dict[str, Floats]  # per UV map, (n, 2, 2): the UVs at both ends of loop edge j (j to j + 1)
    weights: list[dict[str, float]]  # per vertex, its vertex groups' weights by name

    def roll(self, shift: int) -> None:
        """Start the loop at its vertex ``shift``."""
        self.loop = self.loop[shift:] + self.loop[:shift]
        self.co, self.out, self.normal = (np.roll(a, -shift, axis=0) for a in (self.co, self.out, self.normal))
        self.uvs = {name: np.roll(uv, -shift, axis=0) for name, uv in self.uvs.items()}
        self.weights = self.weights[shift:] + self.weights[:shift]

    def move(self, matrix: Floats) -> None:
        """Apply the similarity transform ``matrix`` (4x4)."""
        linear = matrix[:3, :3]
        self.co = self.co @ linear.T + matrix[:3, 3]
        self.out, self.normal = (_unit(a @ linear.T) for a in (self.out, self.normal))
        self.spacing *= float(np.cbrt(abs(np.linalg.det(linear))))


def _unit(vectors: Floats) -> Floats:
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(lengths > 0.0, lengths, 1.0)


def _length(vector: Floats) -> float:
    return float(np.sqrt(float(vector @ vector)))


def _apply(matrix: Floats, co: Floats) -> Floats:
    return co @ matrix[:3, :3].T + matrix[:3, 3]


def _mesh_object(value: object, arg: str) -> bpy.types.Object:
    if not isinstance(value, bpy.types.Object) or not isinstance(value.data, bpy.types.Mesh):
        shown_as = repr(value.name) if isinstance(value, bpy.types.ID) else shown(value)
        raise TypeError(f"{arg} must be a mesh object, not {shown_as}")
    if value.mode == 'EDIT':
        raise ValueError(f"{arg}: {value.name!r} is in Edit mode, whose changes live in a separate copy; switch "
                         "to Object mode")
    return value


def _landmarks_of(  # pyright: ignore[reportUnusedFunction]  (the other hero modules' landmark reader)
        obj: bpy.types.Object, needed: Iterable[str], arg: str = "obj") -> dict[str, int]:
    """
    ``obj``'s ``agent_landmarks`` (landmark name -> vertex index), each of ``needed`` a vertex of its
    mesh; a landmark given as True or False is no vertex. The hero modules' one reader of them.

    :raises ValueError: For ``agent_landmarks`` that is not a mapping, or a landmark of ``needed``
        missing or not a vertex (naming them).
    """
    raw: object = obj.get("agent_landmarks")
    found: dict[str, int] = {}
    if raw is not None:
        if hasattr(raw, "to_dict"):
            items = cast(dict[object, object], cast(Any, raw).to_dict())
        elif isinstance(raw, Mapping):
            items = dict(cast(Mapping[object, object], raw))
        else:
            raise ValueError(f"{arg}: {obj.name!r}'s agent_landmarks must map landmark names to vertex indices, "
                             f"not {shown(raw)}")
        found = {str(k): v for k, v in items.items() if isinstance(v, int) and not isinstance(v, bool)}
    count = len(cast(bpy.types.Mesh, obj.data).vertices)
    missing = sorted({name for name in needed if not 0 <= found.get(name, -1) < count})
    if missing:
        raise ValueError(f"{arg}: {obj.name!r} lacks agent_landmarks {', '.join(missing)} (vertex indices), as "
                         "agent.hero.base_character gives the hero")
    return found


def topology_hash(obj: bpy.types.Object) -> str:
    """
    The sha256 (hex) of mesh object ``obj``'s faces as vertex indices, in order: what shape keys,
    sliders, skinning and moved vertices leave alone, and any added, removed or renumbered vertex
    or face changes.

    :raises TypeError: For an ``obj`` that is not a mesh object.
    :raises ValueError: For an object in Edit mode.
    """
    mesh = cast(bpy.types.Mesh, _mesh_object(obj, "obj").data)
    sizes = np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", sizes)
    corners = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corners)
    digest = hashlib.sha256(_TOPOLOGY_TAG)
    digest.update(np.array([len(mesh.vertices)], dtype="<i8").tobytes())
    digest.update(sizes.astype("<i4").tobytes())
    digest.update(corners.astype("<i4").tobytes())
    return digest.hexdigest()


def _alive(block: bpy.types.ID) -> bool:
    try:
        _ = block.name
    except ReferenceError:
        return False
    return True


def _loops(bm: bmesh.types.BMesh, arg: str) -> list[list[bmesh.types.BMVert]]:
    """Each open boundary loop of ``bm``, its vertices in the order its faces run along it."""
    after: dict[bmesh.types.BMVert, bmesh.types.BMVert] = {}
    for edge in bm.edges:
        if edge.is_boundary:
            corner = edge.link_loops[0]
            if corner.vert in after:
                raise ValueError(f"{arg}: its open boundary meets itself at vertex {corner.vert.index}; join_neck "
                                 "needs each open boundary to be one loop")
            after[corner.vert] = corner.link_loop_next.vert
    loops: list[list[bmesh.types.BMVert]] = []
    seen: set[bmesh.types.BMVert] = set()
    for start in after:
        if start in seen:
            continue
        chain: list[bmesh.types.BMVert] = []
        vert: bmesh.types.BMVert | None = start
        while vert is not None and vert not in seen:
            seen.add(vert)
            chain.append(vert)
            vert = after.get(vert)
        if vert != start:
            raise ValueError(f"{arg}: its open boundary meets itself near vertex {start.index}; join_neck needs "
                             "each open boundary to be one loop")
        loops.append(chain)
    return loops


def _neck(bm: bmesh.types.BMesh, obj: bpy.types.Object, arg: str, matrix: Floats, top: bool
          ) -> list[bmesh.types.BMVert]:
    """The open loop of ``bm`` highest (``top``) or lowest in the body's space: its neck."""
    loops = _loops(bm, arg)
    if not loops:
        raise ValueError(f"{arg} {obj.name!r} has no open boundary loop: join_neck needs its neck open")
    heights = [float(_apply(matrix, np.array([v.co[:] for v in loop]))[:, 2].mean()) for loop in loops]
    return loops[int(np.argmax(heights) if top else np.argmin(heights))]


def _edge(a: bmesh.types.BMVert, b: bmesh.types.BMVert) -> bmesh.types.BMEdge:
    return next(edge for edge in a.link_edges if edge.other_vert(a) == b)


def _ring(edge: bmesh.types.BMEdge, rows: int) -> tuple[list[bmesh.types.BMEdge], list[bmesh.types.BMFace]] | None:
    """
    The boundary ``edge`` and the edges parallel to it across the next ``rows`` - 1 quads (an edge
    ring into the mesh), with the ``rows`` quads it crosses; None where a face on the way is not a quad.
    """
    edges, faces = [edge], list[bmesh.types.BMFace]()
    face = edge.link_faces[0]
    while True:
        if len(face.verts) != 4 or face in faces:
            return None
        faces.append(face)
        if len(faces) == rows:
            return edges, faces
        corner = next(c for c in face.loops if c.edge == edge)
        edge = corner.link_loop_next.link_loop_next.edge
        beyond = [f for f in edge.link_faces if f != face]
        if len(beyond) != 1:
            return None
        edges.append(edge)
        face = beyond[0]


def _u_cut(loop: list[bmesh.types.BMVert], at: int, used: set[bmesh.types.BMFace]
           ) -> tuple[list[bmesh.types.BMEdge], set[bmesh.types.BMFace]] | None:
    """
    The edges of a U-shaped cut around loop vertex ``at``: up the edge ring of the loop edge before
    it, across, and down the ring of the one after it. Cut, it adds two loop vertices and keeps every
    face a quad (its two corners each get an inner vertex). None where the rows there are not a strip
    of quads clear of ``used``.
    """
    before, following = _edge(loop[at - 1], loop[at]), _edge(loop[at], loop[(at + 1) % len(loop)])
    for rows in range(_CUT_ROWS, 0, -1):
        left, right = _ring(before, rows), _ring(following, rows)
        if left is None or right is None:
            continue
        faces = {*left[1], *right[1]}
        if len(faces) != 2 * rows or faces & used:
            continue
        shared = [set(a.edges) & set(b.edges) for a, b in zip(left[1], right[1], strict=True)]
        if any(len(edges) != 1 for edges in shared):
            continue
        return [*left[0], *right[0], next(iter(shared[-1]))], faces
    return None


def _straight_cut(loop: list[bmesh.types.BMVert], at: int, used: set[bmesh.types.BMFace]
                  ) -> tuple[list[bmesh.types.BMEdge], set[bmesh.types.BMFace]] | None:
    """The edge ring of loop edge ``at`` (one loop vertex more, ending in a triangle and a quad)."""
    for rows in range(_CUT_ROWS, 0, -1):
        ring = _ring(_edge(loop[at], loop[(at + 1) % len(loop)]), rows)
        if ring is not None and not set(ring[1]) & used:
            return ring[0], set(ring[1])
    return None


def _widen(bm: bmesh.types.BMesh, loop: list[bmesh.types.BMVert], more: int, arg: str, matrix: Floats) -> None:
    """
    Give ``loop`` ``more`` vertices by edge-ring cuts into its neck rows: a U-shaped cut per two,
    spread evenly round the loop from the back (+y), mirrored about x = 0 when the loop is, and one
    straight cut by the back for an odd one.
    """
    count = len(loop)
    co = _apply(matrix, np.array([v.co[:] for v in loop]))
    ahead = np.roll(co, -1, axis=0)
    lengths = np.linalg.norm(ahead - co, axis=1)
    total = float(lengths.sum())
    start = np.concatenate(([0.0], np.cumsum(lengths)[:-1])) / total
    centre = co.mean(axis=0)
    behind = np.nonzero(((co[:, 0] <= 0.0) != (ahead[:, 0] <= 0.0)) & ((co[:, 1] + ahead[:, 1]) / 2 > centre[1]))[0]
    origin = 0.0
    if behind.size:
        j = int(behind[0])
        across = float(co[j, 0] - ahead[j, 0])
        origin = float(start[j]) + (float(co[j, 0]) / across if across else 0.0) * float(lengths[j]) / total

    def nearest(target: float, places: Floats) -> list[int]:
        apart = np.abs((places - target + 0.5) % 1.0 - 0.5)
        return [int(i) for i in np.argsort(apart, kind="stable")]

    cuts: list[bmesh.types.BMEdge] = []
    used: set[bmesh.types.BMFace] = set()
    pairs, odd = divmod(more, 2)
    for i in range(pairs):
        target = origin + (i + (0.0 if pairs % 2 else 0.5)) / pairs
        found = next((cut for at in nearest(target, start) if (cut := _u_cut(loop, at, used)) is not None), None)
        if found is None:
            raise ValueError(f"{arg}: cannot add {more} vertices to its neck loop of {count}: its neck rows are not "
                             "a strip of quads")
        cuts += found[0]
        used |= found[1]
    if odd:
        middles = start + lengths / total / 2
        found = next((cut for at in nearest(origin, middles) if (cut := _straight_cut(loop, at, used)) is not None),
                     None)
        if found is None:
            raise ValueError(f"{arg}: cannot add {more} vertices to its neck loop of {count}: its neck rows are not "
                             "quads")
        cuts += found[0]
    made = bmesh.ops.subdivide_edges(bm, edges=cuts, cuts=1, use_grid_fill=True, quad_corner_type='INNER_VERT')
    for vert in made["geom_inner"]:
        if not isinstance(vert, bmesh.types.BMVert):
            continue
        for face in list(vert.link_faces):
            if len(face.verts) == 5:  # where the straight cut ends: a triangle and a quad
                corner = next(c for c in face.loops if c.vert == vert)
                _ = bmesh.utils.face_split(face, vert, corner.link_loop_next.link_loop_next.vert)
    bm.verts.index_update()
    bm.faces.index_update()


def _side(obj: bpy.types.Object, mesh: bpy.types.Mesh, arg: str, matrix: Floats, top: bool, count: int) -> _Side:
    """
    ``obj``'s neck loop as a :class:`_Side`, ``mesh`` (its copy) first widened to ``count`` vertices.
    The body's (``top``) runs the way its faces do; the head's the other way, as the bridge needs.
    """
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        loop = _neck(bm, obj, arg, matrix, top)
        if len(loop) < count:
            _widen(bm, loop, count - len(loop), arg, matrix)
            bm.to_mesh(mesh)
            loop = _neck(bm, obj, arg, matrix, top)
        bm.verts.index_update()
        bm.normal_update()
        if not top:
            loop.reverse()
        normals = np.linalg.inv(matrix[:3, :3]).T
        co = _apply(matrix, np.array([v.co[:] for v in loop]))
        out = np.zeros_like(co)
        steps: list[float] = []
        for i, vert in enumerate(loop):
            inner: list[Floats] = [_apply(matrix, np.array([e.other_vert(vert).co[:]]))[0] for e in vert.link_edges
                                   if not e.is_boundary]
            if not inner:  # a corner vertex: every edge on the boundary
                inner = [_apply(matrix, np.array([f.calc_center_median()[:]]))[0] for f in vert.link_faces]
            steps += [_length(co[i] - point) for point in inner]
            out[i] = co[i] - np.mean(inner, axis=0)
        uvs: dict[str, Floats] = {}
        for name, layer in bm.loops.layers.uv.items():
            values = np.zeros((count, 2, 2))
            for j, vert in enumerate(loop):
                corner = _edge(vert, loop[(j + 1) % count]).link_loops[0]
                ends = (corner, corner.link_loop_next) if corner.vert == vert else (corner.link_loop_next, corner)
                values[j] = [end[layer].uv[:] for end in ends]
            uvs[name] = values
        deform = bm.verts.layers.deform.active
        groups = {group.index: group.name for group in obj.vertex_groups}
        weights = [{groups[g]: float(w) for g, w in vert[deform].items() if g in groups} if deform is not None else {}
                   for vert in loop]
        return _Side([v.index for v in loop], co, _unit(out),
                     _unit(np.array([v.normal[:] for v in loop]) @ normals.T), float(np.mean(steps)), uvs, weights)
    finally:
        bm.free()


def _neck_size(obj: bpy.types.Object, arg: str, matrix: Floats, top: bool) -> int:
    bm = bmesh.new()
    try:
        bm.from_mesh(cast(bpy.types.Mesh, obj.data))
        return len(_neck(bm, obj, arg, matrix, top))
    finally:
        bm.free()


def _similarity(source: Floats, target: Floats) -> Floats:
    """
    The 4x4 least-squares map of ``source`` onto ``target`` (point j to point j) by a uniform scale,
    a turn about z and a move: the head stays upright, as both sources are modelled.
    """
    mean_s, mean_t = source.mean(axis=0), target.mean(axis=0)
    s, t = source - mean_s, target - mean_t
    yaw = float(np.arctan2((s[:, 0] * t[:, 1] - s[:, 1] * t[:, 0]).sum(), (s[:, 0] * t[:, 0] + s[:, 1] * t[:, 1]).sum()))
    turn = np.array([[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    scale = float((t * (s @ turn.T)).sum() / max(float((s * s).sum()), 1e-300))
    matrix = np.eye(4)
    matrix[:3, :3] = scale * turn
    matrix[:3, 3] = mean_t - scale * turn @ mean_s
    return matrix


def _fit(body: Floats, head: Floats) -> tuple[int, Floats]:
    """
    Which head loop vertex goes with body loop vertex 0, and the similarity taking the head's loop
    onto the body's: matched by azimuth round each loop's centre first, then by distance.
    """
    count = len(body)

    def azimuth(co: Floats) -> Floats:
        centred = co - co.mean(axis=0)
        return np.arctan2(centred[:, 1], centred[:, 0])

    turned = azimuth(body)[:, None] - np.stack([np.roll(azimuth(head), -s) for s in range(count)], axis=1)
    shift = int(np.argmin((((turned + np.pi) % (2 * np.pi) - np.pi) ** 2).sum(axis=0)))
    matrix = _similarity(np.roll(head, -shift, axis=0), body)
    for _ in range(4):
        moved = _apply(matrix, head)
        best = int(np.argmin([((body - np.roll(moved, -s, axis=0)) ** 2).sum() for s in range(count)]))
        if best == shift:
            break
        shift = best
        matrix = _similarity(np.roll(head, -shift, axis=0), body)
    return shift, matrix


def _hermite(t: float) -> tuple[float, float, float, float]:
    return 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2, t**3 - t**2


@returns("object", "loop_count", "max_normal_angle", "gap")
def join_neck(body: bpy.types.Object, head: bpy.types.Object, *, rings: int = 2, name: str = "Hero"
              ) -> dict[str, Any]:
    """
    Join ``head`` to ``body`` at their open neck loops, as a new object (``body`` and ``head`` stay
    as they are). Both are taken upright (z up), as :func:`load` gives them.

    1. Each neck is its open boundary loop: the body's highest, the head's lowest.
    2. The loop with fewer vertices gets as many more by edge-ring cuts into its neck rows (never
       collapsing either): a U-shaped cut per two, which keeps every face a quad, spread evenly
       round the loop and mirrored about x = 0 when the loop is; an odd one more is a straight cut
       by the back, ending in a triangle.
    3. The head is scaled, turned about z and moved by least squares on the loops' vertex pairs
       (paired by azimuth, then by distance), then lifted along the body's neck by the bridge's
       length: ``rings`` + 1 times the loops' mean row spacing.
    4. A bridge of ``rings`` loops joins them, on curves leaving each side the way its surface
       runs (Hermite), so the surface turns smoothly into both.
    5. Vertex group weights blend across the bridge; its UVs blend the two sides' (placeholders,
       for an unwrap to replace).
    6. The seam's shading normals (custom normals) blend each column from the body's smooth normal
       to the head's, the average of the two at the bridge's middle; every other corner keeps its own.
    7. The parts are ``body``, ``neck`` (the bridge) and ``head``, replacing any the inputs had.

    The body's shape keys carry over, and each also moves the head and the bridge by how far it
    moves the body's neck loop (its centre, so the head is never stretched). A head with shape keys
    is refused. ``agent_provenance`` becomes ``{"body": ..., "head": ...}``, from each input's.

    :param rings: The loops between the two necks (0 to 16).
    :param name: The new object's name (named the Blender way when taken).
    :return: ``object`` (its name), ``loop_count`` (the neck loops' vertices, after the cuts),
        ``max_normal_angle`` (degrees: the largest angle between the shading normals of two seam
        vertices joined by a bridge edge running from neck to neck), ``gap`` (the largest distance
        from a neck loop vertex to the bridge's faces; above 0 only if the bridge misses one).
    :raises TypeError: For a ``body`` or ``head`` that is not a mesh object, a non-whole ``rings``,
        or a ``name`` that is not a non-empty string.
    :raises ValueError: For ``head`` the same object as ``body``, an object in Edit mode, one with
        no open boundary loop (or one that meets itself), a head with shape keys, ``rings`` out of
        range, or necks whose rows cannot take the cuts. On any error the scene is unchanged.
    """
    body = _mesh_object(body, "body")
    head = _mesh_object(head, "head")
    if head == body:
        raise ValueError(f"head must be another object than body, not {head.name!r} again")
    if cast(bpy.types.Mesh, head.data).shape_keys is not None:
        raise ValueError(f"head {head.name!r} has shape keys, which join_neck does not carry: apply or remove them")
    rings = whole(rings, "rings", low=0, high=_MOST_RINGS)
    if not isinstance(cast(object, name), str) or not name:  # MCP callers send any JSON type
        raise TypeError(f"name must be a non-empty string, not {shown(name)}")
    to_body = np.linalg.inv(np.array(body.matrix_world, dtype=np.float64))
    from_head = to_body @ np.array(head.matrix_world, dtype=np.float64)
    count = max(_neck_size(body, "body", np.eye(4), True), _neck_size(head, "head", from_head, False))
    made: list[bpy.types.ID] = []
    try:
        copies: list[bpy.types.Object] = []
        for obj in (body, head):
            copy = cast(bpy.types.Object, obj.copy())
            data = cast(bpy.types.Mesh, cast(bpy.types.Mesh, obj.data).copy())
            made += [copy, data]
            copy.data = data
            _drop_orphan_weights(data, len(obj.vertex_groups))
            copy.matrix_world = body.matrix_world.copy()
            for collection in body.users_collection or (cast(bpy.types.Scene, bpy.context.scene).collection,):
                collection.objects.link(copy)
            copies.append(copy)
        lower = _side(body, cast(bpy.types.Mesh, copies[0].data), "body", np.eye(4), True, count)
        upper = _side(head, cast(bpy.types.Mesh, copies[1].data), "head", from_head, False, count)
        _check_winding(lower.co, upper.co)
        shift, fit = _fit(lower.co, upper.co)
        upper.roll(shift)
        axis = _unit(lower.out.mean(axis=0))
        scale = float(np.cbrt(np.linalg.det(fit[:3, :3])))
        fit[:3, 3] += (rings + 1) * (lower.spacing + scale * upper.spacing) / 2 * axis
        upper.move(fit)
        cast(bpy.types.Mesh, copies[1].data).transform(Matrix((fit @ from_head).tolist()))
        body_verts = len(cast(bpy.types.Mesh, copies[0].data).vertices)
        body_faces = len(cast(bpy.types.Mesh, copies[0].data).polygons)
        head_faces = len(cast(bpy.types.Mesh, copies[1].data).polygons)
        joined = _join_objects(copies, name=name)
        mesh = cast(bpy.types.Mesh, joined.data)
        mesh.name = joined.name
        result = _bridge(joined, mesh, lower, upper, rings, body_verts)
        labels = ["body"] * body_faces + ["head"] * head_faces
        _ = _assign_parts(joined, labels + ["neck"] * (len(mesh.polygons) - len(labels)))
        sources = {side: obj.get("agent_provenance") for side, obj in (("body", body), ("head", head))}
        if "agent_provenance" in joined:
            del joined["agent_provenance"]
        found = {side: value.to_dict() for side, value in sources.items() if value is not None}
        if found:
            joined["agent_provenance"] = found
    except BaseException:
        for block in made:
            if _alive(block) and (isinstance(block, bpy.types.Object) or block.users == 0):
                if isinstance(block, bpy.types.Object):
                    bpy.data.objects.remove(block)
                else:
                    bpy.data.meshes.remove(cast(bpy.types.Mesh, block))
        for block in made:  # meshes whose object was removed just now
            if _alive(block) and isinstance(block, bpy.types.Mesh) and block.users == 0:
                bpy.data.meshes.remove(block)
        raise
    return {"object": joined.name, "loop_count": count, **result}


def _drop_orphan_weights(mesh: bpy.types.Mesh, groups: int) -> None:
    """Remove weights in groups the object does not have: joined, they would be in the other object's."""
    _, index, _ = _weights.sparse(mesh)
    if not len(index) or int(index.max()) < groups:
        return
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        layer = bm.verts.layers.deform.active
        assert layer is not None
        for vert in bm.verts:
            for group in [g for g, _ in vert[layer].items() if g >= groups]:
                del vert[layer][group]
        bm.to_mesh(mesh)
    finally:
        bm.free()


def _check_winding(lower: Floats, upper: Floats) -> None:
    """Both loops, in bridge order, must turn the same way round z: else one side is inside out."""
    def turning(co: Floats) -> float:
        centred = co - co.mean(axis=0)
        ahead = np.roll(centred, -1, axis=0)
        return float((centred[:, 0] * ahead[:, 1] - centred[:, 1] * ahead[:, 0]).sum())

    a, b = turning(lower), turning(upper)
    if a * b < 0.0:
        raise ValueError("head: its faces run round its neck the other way from body's, so one of the two is inside "
                         "out: recalculate its normals")


def _bridge(obj: bpy.types.Object, mesh: bpy.types.Mesh, lower: _Side, upper: _Side, rings: int,
            body_verts: int) -> dict[str, float]:
    """
    Build the bridge into joined ``obj`` (the body's vertices first, ``body_verts`` of them, then
    the head's), carry the shape keys, set the seam's normals; the metrics :func:`join_neck` returns.
    """
    count = len(lower.loop)
    keys = mesh.shape_keys
    joined = len(mesh.vertices)
    kept = {block.name: _key_co(block) for block in keys.key_blocks} if keys is not None else {}
    before = _co(mesh)
    head_index = [body_verts + i for i in upper.loop]
    chord = np.linalg.norm(upper.co - lower.co, axis=1, keepdims=True)
    leave, enter = lower.out * chord, -upper.out * chord
    steps = [i / (rings + 1) for i in range(rings + 2)]
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        rows = [[bm.verts[i] for i in lower.loop]]
        top = [bm.verts[i] for i in head_index]
        for t in steps[1:-1]:
            h00, h10, h01, h11 = _hermite(t)
            points = h00 * lower.co + h10 * leave + h01 * upper.co + h11 * enter
            rows.append([bm.verts.new(point.tolist(), rows[0][j]) for j, point in enumerate(points)])
        rows.append(top)
        examples = [_edge(rows[0][j], rows[0][(j + 1) % count]).link_faces[0] for j in range(count)]
        uv_layers = list(bm.loops.layers.uv.items())
        deform = bm.verts.layers.deform.active
        groups = {group.name: group.index for group in obj.vertex_groups}
        for r in range(rings + 1):
            for j in range(count):
                k = (j + 1) % count
                corners = ((r, k), (r, j), (r + 1, j), (r + 1, k))
                face = bm.faces.new([rows[a][b] for a, b in corners], examples[j])
                for (a, b), corner in zip(corners, face.loops, strict=True):
                    for name, layer in uv_layers:
                        below, above = lower.uvs.get(name), upper.uvs.get(name)
                        below = above if below is None else below
                        above = below if above is None else above
                        if below is not None and above is not None:
                            end = 0 if b == j else 1
                            corner[layer].uv = ((1 - steps[a]) * below[j, end] + steps[a] * above[j, end]).tolist()
        if deform is not None:
            for r in range(1, rings + 1):
                for j, vert in enumerate(rows[r]):
                    weights: dict[int, float] = {}
                    for side, share in ((lower.weights[j], 1 - steps[r]), (upper.weights[j], steps[r])):
                        for group, weight in side.items():
                            if group in groups:
                                weights[groups[group]] = weights.get(groups[group], 0.0) + share * weight
                    blend = vert[deform]
                    blend.clear()
                    for group, weight in weights.items():
                        blend[group] = weight
        bm.to_mesh(mesh)
    finally:
        bm.free()
    co = _co(mesh)
    seam = np.array([[*lower.loop], *[[joined + (r - 1) * count + j for j in range(count)]
                                      for r in range(1, rings + 1)], head_index], dtype=np.int64)
    if keys is not None:
        _carry_keys(mesh, kept, before, co, seam, lower.loop, body_verts, steps)
    return _seam_normals(mesh, co, seam, lower.normal, upper.normal, steps)


def _co(mesh: bpy.types.Mesh) -> Floats:
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def _key_co(block: bpy.types.ShapeKey) -> Floats:
    co = np.zeros(len(block.data) * 3)
    block.data.foreach_get("co", co)
    return co.reshape(-1, 3)


def _carry_keys(mesh: bpy.types.Mesh, kept: dict[str, Floats], before: Floats, co: Floats, seam: Ints,
                neck: list[int], body_verts: int, steps: list[float]) -> None:
    """
    Every key of the joined ``mesh`` anew: the body's vertices as the key had them (``kept``, read
    before the bridge), the head moved by the key's motion of the body's neck loop centre, and the
    bridge blending the two along each column (``seam``).
    """
    keys = mesh.shape_keys
    assert keys is not None
    joined = len(before)
    for block in keys.key_blocks:
        moved = kept[block.name] - before
        lift = moved[neck].mean(axis=0)
        data = co.copy()
        data[:body_verts] += moved[:body_verts]
        data[body_verts:joined] += lift
        for r in range(1, len(steps) - 1):
            h00, _, h01, _ = _hermite(steps[r])
            data[seam[r]] += h00 * moved[seam[0]] + h01 * lift
        block.data.foreach_set("co", data.ravel())


def _seam_normals(mesh: bpy.types.Mesh, co: Floats, seam: Ints, below: Floats, above: Floats,
                  steps: list[float]) -> dict[str, float]:
    """Set the seam's custom normals (each column blending ``below`` to ``above``); the metrics."""
    corners = len(mesh.loops)
    normals = np.zeros(corners * 3)
    mesh.corner_normals.foreach_get("vector", normals)
    normals = normals.reshape(-1, 3)
    verts = np.zeros(corners, dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", verts)
    wanted = np.full((len(co), 3), np.nan)
    for r, t in enumerate(steps):
        wanted[seam[r]] = _unit((1 - t) * below + t * above)
    chosen = ~np.isnan(wanted[verts, 0])
    normals[chosen] = wanted[verts[chosen]]
    mesh.normals_split_custom_set(normals.tolist())
    shown_normals = np.zeros(corners * 3)
    mesh.corner_normals.foreach_get("vector", shown_normals)
    per_vert = np.zeros((len(co), 3))
    np.add.at(per_vert, verts, shown_normals.reshape(-1, 3))
    per_vert = _unit(per_vert)
    cosines = (per_vert[seam[:-1]] * per_vert[seam[1:]]).sum(axis=2)
    angle = float(np.degrees(np.arccos(np.clip(cosines.min(), -1.0, 1.0))))
    ahead = np.roll(seam, -1, axis=1)
    bridge = [[int(ahead[r, j]), int(seam[r, j]), int(seam[r + 1, j]), int(ahead[r + 1, j])]
              for r in range(len(seam) - 1) for j in range(seam.shape[1])]
    tree = BVHTree.FromPolygons(co.tolist(), bridge)
    gap = 0.0
    for vert in (*seam[0].tolist(), *seam[-1].tolist()):
        hit = tree.find_nearest(co[vert].tolist())
        gap = max(gap, float("inf") if hit[3] is None else float(hit[3]))
    return {"max_normal_angle": angle, "gap": gap}
