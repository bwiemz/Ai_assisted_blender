# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Tree meshes from a grown ``Skeleton``: bark tubes with uniform texel density, junctions where a
branch's base is projected onto its parent's bark, leaf cards in an atlas with crown normals,
and flat ribbons (grass blades).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import chain

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .._numbers import finite, shown
from ..normals import from_proxy
from ..parts import assign, check_name, stamp
from .growth import Branch, Skeleton

__all__ = (
    "LEAF_GROUP",
    "build_tree",
)

F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]

#: Vertex group of the leaf cards (the crown normals' mask).
LEAF_GROUP = "Leaves"
_ATLAS_PADDING = 0.02  # of a cell, on each side
_MAX_VERTICES = 1 << 24


@dataclass
class _Parts:
    """Geometry gathered branch by branch, then written to one mesh."""

    positions: list[F64] = field(default_factory=list)
    faces: list[list[int]] = field(default_factory=list)
    uvs: list[list[tuple[float, float]]] = field(default_factory=list)
    materials: list[int] = field(default_factory=list)
    branch: list[I64] = field(default_factory=list)
    branch_t: list[F64] = field(default_factory=list)
    level: list[I64] = field(default_factory=list)
    leaf: list[I64] = field(default_factory=list)
    count: int = 0

    def add_vertices(self, co: F64, branch: int | I64, t: F64, level: int, leaf: int | I64 = -1) -> int:
        start = self.count
        n = len(co)
        self.positions.append(co)
        self.branch.append(np.full(n, branch, dtype=np.int64))
        self.branch_t.append(np.broadcast_to(t, (n,)).astype(np.float64))
        self.level.append(np.full(n, level, dtype=np.int64))
        self.leaf.append(np.full(n, leaf, dtype=np.int64))
        self.count += n
        if self.count > _MAX_VERTICES:
            raise ValueError(f"the tree has more than {_MAX_VERTICES} vertices: grow fewer branches or leaves")
        return start


@dataclass
class _Tube:
    """A built tube, kept so its children can find its bark."""

    vertices: F64  # (rings * segments + 1, 3): rings, then the tip
    faces: list[list[int]]  # local indices
    bvh: BVHTree | None = None

    def tree(self) -> BVHTree:
        if self.bvh is None:
            self.bvh = BVHTree.FromPolygons(self.vertices.tolist(), self.faces)
        return self.bvh


def _unit_rows(v: F64) -> F64:
    lengths = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(lengths, 1e-12)


def _tangents(points: F64) -> F64:
    tangents = np.empty_like(points)
    tangents[1:-1] = points[2:] - points[:-2]
    tangents[0] = points[1] - points[0]
    tangents[-1] = points[-1] - points[-2]
    return _unit_rows(tangents)


def _first_normal(tangent: F64, reference: F64) -> F64:
    side = reference - tangent * float(tangent @ reference)
    if float(np.linalg.norm(side)) < 1e-6:
        other = np.array((1.0, 0.0, 0.0)) if abs(float(tangent[0])) < 0.9 else np.array((0.0, 1.0, 0.0))
        side = other - tangent * float(tangent @ other)
    return side / float(np.linalg.norm(side))


def _frames(points: F64, tangents: F64, normal: F64) -> tuple[F64, F64]:
    """Rotation-minimising frames by double reflection (Wang et al. 2008): no twist along a tube."""
    normals = np.empty_like(points)
    normals[0] = normal
    for i in range(len(points) - 1):
        v1 = points[i + 1] - points[i]
        c1 = float(v1 @ v1)
        if c1 < 1e-20:
            normals[i + 1] = normals[i]
            continue
        r_l = normals[i] - (2.0 / c1) * float(v1 @ normals[i]) * v1
        t_l = tangents[i] - (2.0 / c1) * float(v1 @ tangents[i]) * v1
        v2 = tangents[i + 1] - t_l
        c2 = float(v2 @ v2)
        n = r_l - (2.0 / c2) * float(v2 @ r_l) * v2 if c2 > 1e-20 else r_l
        normals[i + 1] = _first_normal(tangents[i + 1], n)
    return normals, np.cross(tangents, normals)


def _ring_count(radius: float, trunk_radius: float, ring_segments: int) -> int:
    """Sides of a branch's tube: fewer on thin branches."""
    share = math.sqrt(max(radius, 1e-9) / max(trunk_radius, 1e-9))
    return max(3, min(ring_segments, round(ring_segments * share)))


def _perimeter(radius: F64, segments: int) -> F64:
    """Perimeter of a ring of ``segments`` sides around a circle of ``radius``."""
    return 2.0 * segments * radius * math.sin(math.pi / segments)


def _tube(
    parts: _Parts,
    index: int,
    branch: Branch,
    segments: int,
    density: float,
    parent: _Tube | None,
    parent_radius: float,
    parent_segments: int,
    normal: F64,
) -> _Tube:
    """Add one branch's bark tube to ``parts``."""
    points, radii = branch.points, branch.radii
    n = len(points)
    tangents = _tangents(points)
    normals, binormals = _frames(points, tangents, normal)
    arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
    t_points = np.linspace(0.0, 1.0, n)
    angles = 2.0 * math.pi * np.arange(segments) / segments
    cos, sin = np.cos(angles), np.sin(angles)

    ring_index = list(range(n - 1))  # rings at every point but the last, which is the tip
    ring_radius = radii[: n - 1].copy()
    base_offsets = np.zeros(segments)  # each base vertex's distance along the branch
    base: F64 | None = None
    if parent is not None:
        # The junction: a collar a little wider than the branch, sent along the branch onto the
        # parent's bark (inside the parent's inscribed circle, so every ray starts inside it).
        direction = tangents[0]
        ring_radius[0] = min(radii[0] * 1.3, 0.9 * parent_radius * math.cos(math.pi / parent_segments))
        start = points[0] + ring_radius[0] * (np.outer(cos, normals[0]) + np.outer(sin, binormals[0]))
        tree = parent.tree()
        hits: F64 = start.copy()
        for j, origin in enumerate(start):
            hit, _normal, _face, distance = tree.ray_cast(Vector(origin), Vector(direction))
            if hit is None:  # grazing: the nearest point of the parent's bark
                hit, _normal, _face, distance = tree.find_nearest(Vector(origin))
            if hit is None or distance is None:
                continue
            hits[j] = np.array(hit)
            base_offsets[j] = float((hits[j] - points[0]) @ direction)
        base = hits
        # Rings the parent's bark swallows are dropped.
        reach = float(base_offsets.max())
        ring_index = [0] + [i for i in ring_index[1:] if arc[i] > 1.15 * reach]
        ring_radius = radii[ring_index].copy()
        ring_radius[0] = min(radii[0] * 1.3, 0.9 * parent_radius * math.cos(math.pi / parent_segments))

    rings = np.array(ring_index)
    co = points[rings][:, None, :] + ring_radius[:, None, None] * (
        cos[None, :, None] * normals[rings][:, None, :] + sin[None, :, None] * binormals[rings][:, None, :])
    if base is not None:
        co[0] = base
    vertices = np.concatenate((co.reshape(-1, 3), points[-1:]))
    t_vertices = np.concatenate((np.repeat(t_points[rings], segments), [1.0]))
    start = parts.add_vertices(vertices, index, t_vertices, branch.level)

    # UVs at a uniform density: around, each ring spans its own perimeter; along, arc length.
    perimeter = _perimeter(ring_radius, segments) * density
    v_ring = np.repeat(arc[rings][:, None], segments, axis=1)
    if base is not None:
        v_ring[0] = base_offsets
    v_ring = v_ring * density
    v_tip = arc[-1] * density
    local_faces: list[list[int]] = []
    m = len(rings)
    for r in range(m - 1):
        for j in range(segments):
            k = (j + 1) % segments
            a, b = r * segments + j, r * segments + k
            c, d = (r + 1) * segments + k, (r + 1) * segments + j
            local_faces.append([a, b, c, d])
            parts.faces.append([start + a, start + b, start + c, start + d])
            u0, u1 = perimeter[r] * j / segments, perimeter[r] * (j + 1) / segments
            w0, w1 = perimeter[r + 1] * j / segments, perimeter[r + 1] * (j + 1) / segments
            parts.uvs.append([(u0, v_ring[r, j]), (u1, v_ring[r, k]), (w1, v_ring[r + 1, k]), (w0, v_ring[r + 1, j])])
            parts.materials.append(0)
    tip = m * segments
    last = m - 1
    for j in range(segments):
        k = (j + 1) % segments
        a, b = last * segments + j, last * segments + k
        local_faces.append([a, b, tip])
        parts.faces.append([start + a, start + b, start + tip])
        u0, u1 = perimeter[last] * j / segments, perimeter[last] * (j + 1) / segments
        parts.uvs.append([(u0, v_ring[last, j]), (u1, v_ring[last, k]), (0.5 * (u0 + u1), v_tip)])
        parts.materials.append(0)
    return _Tube(vertices, local_faces)


def _cell_uvs(cell: int, columns: int, rows: int) -> tuple[float, float, float, float]:
    cx, cy = cell % columns, cell // columns
    pad_u, pad_v = _ATLAS_PADDING / columns, _ATLAS_PADDING / rows
    return cx / columns + pad_u, (cx + 1) / columns - pad_u, cy / rows + pad_v, (cy + 1) / rows - pad_v


def _ribbon(parts: _Parts, index: int, branch: Branch, atlas: tuple[int, int]) -> None:
    """A flat blade: pairs of vertices across the branch, a point at the tip, facing up."""
    points, half = branch.points, branch.radii
    n = len(points)
    tangents = _tangents(points)
    up = np.array((0.0, 0.0, 1.0))
    side = np.cross(tangents, up)
    lengths = np.linalg.norm(side, axis=1)
    side[lengths < 1e-6] = (1.0, 0.0, 0.0)
    side = _unit_rows(side)
    left = points[: n - 1] - side[: n - 1] * half[: n - 1, None]
    right = points[: n - 1] + side[: n - 1] * half[: n - 1, None]
    vertices = np.concatenate((np.stack((left, right), axis=1).reshape(-1, 3), points[-1:]))
    t = np.linspace(0.0, 1.0, n)
    start = parts.add_vertices(vertices, index, np.concatenate((np.repeat(t[: n - 1], 2), [1.0])), branch.level)
    u0, u1, v0, v1 = _cell_uvs(0, *atlas)
    vs = v0 + (v1 - v0) * t
    for i in range(n - 2):
        a, b, c, d = 2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2
        parts.faces.append([start + a, start + b, start + c, start + d])
        parts.uvs.append([(u0, vs[i]), (u1, vs[i]), (u1, vs[i + 1]), (u0, vs[i + 1])])
        parts.materials.append(1)
    a, b = 2 * (n - 2), 2 * (n - 2) + 1
    parts.faces.append([start + a, start + b, start + 2 * (n - 1)])
    parts.uvs.append([(u0, vs[n - 2]), (u1, vs[n - 2]), (0.5 * (u0 + u1), v1)])
    parts.materials.append(1)


def _leaf_cards(parts: _Parts, skeleton: Skeleton, atlas: tuple[int, int], share: float) -> range:
    """
    Leaf quads (crossed pairs for clusters), each in one atlas cell; with ``share`` below 1, that
    share of them, each grown by ``1 / sqrt(share)`` to cover the same area. Returns their
    vertices.
    """
    leaves = skeleton.leaves
    first = parts.count
    if len(leaves) == 0:
        return range(first, first)
    columns, rows = atlas
    cells = np.random.default_rng(skeleton.seed + 7919).integers(0, columns * rows, len(leaves))
    kept = np.random.default_rng(skeleton.seed + 104729).random(len(leaves)) < share
    grow = 1.0 / math.sqrt(share)
    crossed = skeleton.species.leaf_kind == "CLUSTER"
    level = len(skeleton.species.levels)
    chosen = np.flatnonzero(kept)
    if len(chosen) == 0:
        return range(first, first)
    axes, normals = leaves.axes[chosen], leaves.normals[chosen]
    bases = leaves.positions[chosen]
    tips = bases + axes * (leaves.sizes[chosen] * grow)[:, None]
    halves = (0.5 * leaves.widths[chosen] * grow)[:, None]
    quads: list[F64] = []
    for side in (np.cross(axes, normals), normals) if crossed else (np.cross(axes, normals),):
        out = side * halves
        quads.append(np.stack((bases - out, bases + out, tips + out, tips - out), axis=1))
    # Every leaf's one or two quads after each other.
    corners = np.stack(quads, axis=1).reshape(-1, 3)
    each = 4 * len(quads)
    _ = parts.add_vertices(corners, np.repeat(leaves.branch[chosen], each), np.repeat(leaves.t[chosen], each), level,
                           leaf=np.repeat(chosen, each))
    count = len(corners) // 4
    parts.faces.extend(np.arange(first, first + len(corners)).reshape(-1, 4).tolist())
    cell_uvs: list[list[tuple[float, float]]] = []
    for cell in range(columns * rows):
        u0, u1, v0, v1 = _cell_uvs(cell, columns, rows)
        cell_uvs.append([(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
    parts.uvs.extend(cell_uvs[cell] for cell in np.repeat(cells[chosen], len(quads)).tolist())
    parts.materials.extend([1] * count)
    return range(first, parts.count)


def _ancestor(skeleton: Skeleton, index: int, level: int) -> int:
    """The branch at ``level`` that ``index`` grows from (itself if it is that shallow)."""
    while skeleton.branches[index].level > level:
        index = skeleton.branches[index].parent
    return index


def _cluster_cards(parts: _Parts, skeleton: Skeleton, level: int, atlas: tuple[int, int]) -> range:
    """
    Instead of leaves, two crossed upright cards per branch of ``level`` that has leaves: square,
    covering its leaves, the first facing out of the crown. Returns their vertices.
    """
    leaves = skeleton.leaves
    first = parts.count
    groups: dict[int, list[int]] = {}
    for i in range(len(leaves)):
        groups.setdefault(_ancestor(skeleton, int(leaves.branch[i]), level), []).append(i)
    columns, rows = atlas
    rng = np.random.default_rng(skeleton.seed + 15485863)
    up = np.array((0.0, 0.0, 1.0))
    leaf_level = len(skeleton.species.levels)
    for owner in sorted(groups):
        members = np.array(groups[owner])
        tips = leaves.positions[members] + leaves.axes[members] * leaves.sizes[members, None]
        cloud = np.concatenate((leaves.positions[members], tips))
        low, high = cloud.min(axis=0), cloud.max(axis=0)
        center = (low + high) * 0.5
        half = 0.5 * max(float((high - low).max()), skeleton.species.leaf_size)
        facing = center - skeleton.crown_center
        facing[2] = 0.0
        facing = facing / float(np.linalg.norm(facing)) if float(np.linalg.norm(facing)) > 1e-6 else np.array(
            (0.0, -1.0, 0.0))
        u0, u1, v0, v1 = _cell_uvs(int(rng.integers(0, columns * rows)), columns, rows)
        for side in (np.cross(up, facing), facing):
            quad = np.array((center - side * half - up * half, center + side * half - up * half,
                             center + side * half + up * half, center - side * half + up * half))
            start = parts.add_vertices(quad, owner, np.ones(4), leaf_level, leaf=int(members[0]))
            parts.faces.append([start, start + 1, start + 2, start + 3])
            parts.uvs.append([(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
            parts.materials.append(1)
    return range(first, parts.count)


def _kept_branches(skeleton: Skeleton, min_radius: float, max_level: int) -> set[int]:
    """
    Branches at least ``min_radius`` at the base and at most ``max_level`` deep whose parents are
    kept too (the trunk always).
    """
    keep: set[int] = set()
    for i, b in enumerate(skeleton.branches):
        if i == 0 or (b.parent in keep and float(b.radii[0]) >= min_radius and b.level <= max_level):
            keep.add(i)
    return keep


def _new_material(name: str, color: tuple[float, float, float]) -> bpy.types.Material:
    """A material of one colour (the Principled BSDF's base colour, and the viewport's)."""
    material = bpy.data.materials.new(name)
    material.diffuse_color = (*color, 1.0)  # pyright: ignore[reportAttributeAccessIssue]  # stub types it as a fixed-size array
    tree = material.node_tree
    principled = next((n for n in tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None) if tree else None
    if principled is not None:
        principled.inputs["Base Color"].default_value = (*color, 1.0)  # pyright: ignore[reportAttributeAccessIssue]
    return material


def build_tree(
    skeleton: Skeleton,
    *,
    name: str = "Tree",
    ring_segments: int = 8,
    bark_texel_density: float = 1.0,
    leaf_atlas: tuple[int, int] = (2, 2),
    junction_blend: bool = True,
    crown_normals: bool = True,
    min_radius: float = 0.0,
    max_level: int | None = None,
    leaves: bool = True,
    leaf_share: float = 1.0,
    leaf_clusters: int | None = None,
    part: str | None = None,
) -> bpy.types.Object:
    """
    Build a tree mesh from a skeleton and link it to the scene.

    - Bark (material slot 0, ``<name>_Bark``): a tube per branch, ``ring_segments`` sides on the
      trunk and fewer on thinner branches, on twist-free frames, closed in a point at the tip.
      UVs: u around, v along, both ``bark_texel_density`` UV units per metre everywhere (each
      ring spans its own perimeter), for a bark texture tiling in u and v.
    - Junctions (``junction_blend``): a branch's base ring is a collar a little wider than the
      branch, sent along the branch onto the parent's bark, so the two meet without a gap or a
      branch sticking out of the far side.
    - Leaves (slot 1, ``<name>_Leaves``): a card per leaf, or two crossed cards per cluster,
      each in a random cell of a ``leaf_atlas`` (columns, rows) grid, stalk at the cell's bottom;
      with ``crown_normals``, their normals are bent toward the crown ellipsoid's
      (``agent.normals.from_proxy``) for soft, anime-style shading of the canopy. They are in
      vertex group ``LEAF_GROUP``.
    - Ribbon levels (grass blades): flat strips facing up, in atlas cell 0, material slot 1.

    Point attributes for wind and LODs: ``branch`` (INT: branch index; a leaf's twig),
    ``branch_t`` (FLOAT: 0 at the branch's base to 1 at its tip; a leaf's place on its twig),
    ``level`` (INT: the branch level; leaves one past the last) and ``leaf`` (INT: leaf index,
    -1 for bark and ribbons).

    :param ring_segments: Sides of the trunk's tube (3 to 64).
    :param bark_texel_density: Bark UV units per metre.
    :param leaf_atlas: Columns and rows of the leaf texture atlas (1 to 16 each).
    :param min_radius: Leave out the bark of branches thinner than this at the base (and of
        what grows on them), in metres: for lower detail. Their leaves stay.
    :param max_level: Leave out the bark of branches deeper than this level.
    :param leaves: Build the leaves.
    :param leaf_share: Keep this share of the leaves (0 to 1, chosen at random by the seed),
        each grown to cover the same area: for lower detail.
    :param leaf_clusters: Instead of leaves, two crossed upright cards for each branch of this
        level that bears leaves, covering them (in a random atlas cell): for low detail.
    :param part: Put every face in this part (``agent.parts``). By default the faces are split
        into parts ``trunk`` (level 0's bark), ``branch`` (the other bark), ``leaves`` (the leaf
        and cluster cards) and ``blade`` (ribbon levels).
    :return: The object; ``agent_foliage`` records the species, height, seed, counts
        (``leaves``: distinct leaves shown, one per cluster with ``leaf_clusters``) and every
        build setting (``with_leaves`` for ``leaves``; ``max_level`` the deepest level built;
        ``leaf_clusters`` -1 for none; ``part`` "" for none),
        which ``make_lods`` builds its levels from.
    :raises ValueError: For settings out of range, or more than 2^24 vertices.
    """
    if not 3 <= ring_segments <= 64:
        raise ValueError(f"ring_segments must be 3 to 64, not {ring_segments}")
    if not (finite(bark_texel_density) and bark_texel_density > 0.0):
        raise ValueError(f"bark_texel_density must be above 0 UV units per metre, not {shown(bark_texel_density)}")
    columns, rows = leaf_atlas
    if not (1 <= columns <= 16 and 1 <= rows <= 16):
        raise ValueError(f"leaf_atlas must be 1 to 16 columns and rows, not {leaf_atlas}")
    if not (finite(min_radius) and min_radius >= 0.0):
        raise ValueError(f"min_radius must be 0 or more metres, not {shown(min_radius)}")
    if not (finite(leaf_share) and 0.0 < leaf_share <= 1.0):
        raise ValueError(f"leaf_share must be above 0 and at most 1, not {shown(leaf_share)}")
    own_part = None if part is None else check_name(part)
    depth = len(skeleton.species.levels) - 1
    for arg, value in (("max_level", max_level), ("leaf_clusters", leaf_clusters)):
        if value is not None and not 0 <= value <= depth:
            raise ValueError(f"{arg} must be a branch level, 0 to {depth}, not {value}")
    branches = skeleton.branches
    keep = _kept_branches(skeleton, min_radius, depth if max_level is None else max_level)
    trunk_radius = float(branches[0].radii[0])
    parts = _Parts()
    tubes: dict[int, tuple[_Tube, int]] = {}
    for index, branch in enumerate(branches):
        if index not in keep:
            continue
        if branch.ribbon_width > 0.0:
            _ribbon(parts, index, branch, (columns, rows))
            continue
        segments = _ring_count(float(branch.radii[0]), trunk_radius, ring_segments)
        parent: _Tube | None = None
        parent_radius, parent_segments = 0.0, 3
        reference = np.array((1.0, 0.0, 0.0))
        if branch.parent >= 0:
            owner = branches[branch.parent]
            t = np.linspace(0.0, 1.0, len(owner.points))
            reference = owner.points[-1] - owner.points[0]
            if junction_blend and branch.parent in tubes:
                parent, parent_segments = tubes[branch.parent]
                parent_radius = float(np.interp(branch.parent_t, t, owner.radii))
        normal = _first_normal(_tangents(branch.points)[0], reference)
        tube = _tube(parts, index, branch, segments, bark_texel_density, parent, parent_radius, parent_segments,
                     normal)
        tubes[index] = (tube, segments)
    if not leaves:
        leaf_vertices = range(0)
    elif leaf_clusters is not None:
        leaf_vertices = _cluster_cards(parts, skeleton, leaf_clusters, (columns, rows))
    else:
        leaf_vertices = _leaf_cards(parts, skeleton, (columns, rows), leaf_share)

    mesh = bpy.data.meshes.new(name)
    obj: bpy.types.Object | None = None
    try:
        co = np.concatenate(parts.positions)
        mesh.vertices.add(len(co))
        mesh.vertices.foreach_set("co", co.astype(np.float32).reshape(-1))
        sizes = np.fromiter(map(len, parts.faces), dtype=np.int32, count=len(parts.faces))
        loops = np.fromiter(chain.from_iterable(parts.faces), dtype=np.int32, count=int(sizes.sum()))
        mesh.loops.add(len(loops))
        mesh.loops.foreach_set("vertex_index", loops)
        mesh.polygons.add(len(parts.faces))
        mesh.polygons.foreach_set("loop_start", np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int32))
        mesh.polygons.foreach_set("material_index", np.array(parts.materials, dtype=np.int32))
        mesh.update(calc_edges=True)
        uv_layer = mesh.uv_layers.new(name="UVMap")
        assert uv_layer is not None
        flat = chain.from_iterable(chain.from_iterable(parts.uvs))
        uv_layer.uv.foreach_set("vector", np.fromiter(flat, dtype=np.float32, count=2 * len(loops)))
        for attribute_name, values in (("branch", parts.branch), ("level", parts.level), ("leaf", parts.leaf)):
            int_attribute = mesh.attributes.new(attribute_name, 'INT', 'POINT')
            assert isinstance(int_attribute, bpy.types.IntAttribute)
            int_attribute.data.foreach_set("value", np.concatenate(values).astype(np.int32))
        t_attribute = mesh.attributes.new("branch_t", 'FLOAT', 'POINT')
        assert isinstance(t_attribute, bpy.types.FloatAttribute)
        t_attribute.data.foreach_set("value", np.concatenate(parts.branch_t).astype(np.float32))
        mesh.shade_smooth()
        mesh.materials.append(_new_material(f"{name}_Bark", (0.32, 0.22, 0.15)))
        mesh.materials.append(_new_material(f"{name}_Leaves", (0.25, 0.5, 0.2)))
        obj = bpy.data.objects.new(name, mesh)
        scene = bpy.context.scene
        assert scene is not None
        scene.collection.objects.link(obj)
        if len(leaf_vertices):
            group = obj.vertex_groups.new(name=LEAF_GROUP)
            group.add(list(leaf_vertices), 1.0, 'REPLACE')
            if crown_normals:
                _ = from_proxy(obj, "ELLIPSOID", center=tuple(skeleton.crown_center),
                               radii=tuple(skeleton.crown_radii), mask_group=LEAF_GROUP)
        if own_part is not None:
            _ = stamp(obj, own_part)
        else:
            first = loops[np.concatenate(([0], np.cumsum(sizes)[:-1]))]  # each face's first vertex
            leaf_of = np.concatenate(parts.leaf)[first]
            bark = np.where(np.concatenate(parts.level)[first] == 0, "trunk", "branch")
            ribbon = np.array(parts.materials) == 1
            _ = assign(obj, np.where(leaf_of >= 0, "leaves", np.where(ribbon, "blade", bark)).tolist())
        leaf_ids = np.concatenate(parts.leaf)
        obj["agent_foliage"] = {
            "species": skeleton.species.name,
            "height": skeleton.height,
            "seed": skeleton.seed,
            "branches": len(keep),
            "leaves": len(np.unique(leaf_ids[leaf_ids >= 0])),
            "triangles": int((sizes - 2).sum()),
            "leaf_atlas": [columns, rows],
            "ring_segments": ring_segments,
            "bark_texel_density": bark_texel_density,
            "junction_blend": junction_blend,
            "crown_normals": crown_normals,
            "min_radius": min_radius,
            "max_level": depth if max_level is None else max_level,
            "with_leaves": leaves,
            "leaf_share": leaf_share,
            "leaf_clusters": -1 if leaf_clusters is None else leaf_clusters,
            "part": own_part or "",
        }
    except BaseException:
        # Leave nothing half-built behind.
        made = [m for m in mesh.materials if m is not None]
        if obj is not None:
            bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)
        for material in made:
            if material.users == 0:
                bpy.data.materials.remove(material)
        raise
    return obj
