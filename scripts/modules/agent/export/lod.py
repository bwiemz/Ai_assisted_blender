# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
LOD chains for any mesh: each level a collapse-decimated copy of the mesh with a share of its
triangles, its UV seams and material borders kept where they are so textures do not swim, and
its shape keys (with their drivers) carried over so faces still animate at a distance.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise
from typing import Any, cast

import bpy
import numpy as np

from .._nearest import Surface
from .._numbers import finite, shown
from .._result import returns
from ..parts import has_parts, transfer
from ._records import owned

__all__ = (
    "lod_record",
    "make_lods",
    "triangle_count",
)

#: Levels are decimated side by side while their source's triangles, one copy for each, are at most
#: this many together: a mesh being decimated takes about 0.4 GB for a million.
_TOGETHER = 6_000_000
_LOCK_GROUP = "_agent_lod_lock"
_TEMP_NAME = "_agent_lod_temp"
#: A level more than this over its triangle budget is decimated again with its seams held less firmly.
_OVER = 0.1
#: A source triangle is a sliver when the squared sine of its corner angle is below this (a measure
#: free of scale: a 0.5 mm triangle is not one); a sliver's corner nearest the point carries the movement.
_SLIVER = 1e-10
#: A level vertex whose nearest source triangle faces away from it (closed lips, eyelids) takes the
#: nearest one facing its way within this many times that distance, plus ``_TOUCHING`` of the
#: mesh's size for surfaces that touch.
_FACING_REACH, _TOUCHING = 4.0, 1e-4
#: Records a level keeps from its source: its own ``agent_lod``, and ``agent.toon``'s settings,
#: original materials, expression atlas and view correctives (the level shares its source's look:
#: ``toon.contract`` of a level gives what its source's does). Other ``agent_*`` records
#: (collision, sockets) are LOD0's own.
_KEPT_RECORDS = ("agent_lod", "agent_toon", "agent_toon_original", "agent_expressions", "agent_view_correctives")


def triangle_count(mesh: bpy.types.Mesh) -> int:
    """Triangles in ``mesh`` (each face of n sides is n - 2)."""
    sides = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_total", sides)
    return int(np.sum(sides - 2))


def _seam_vertices(mesh: bpy.types.Mesh) -> np.ndarray:
    """Vertices on a UV seam (corners with different UVs, in any map) or between materials."""
    n = len(mesh.vertices)
    corners = np.zeros(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", corners)
    seam = np.zeros(n, dtype=bool)

    def differs(values: np.ndarray) -> np.ndarray:
        low = np.full(n, np.inf)
        high = np.full(n, -np.inf)
        np.minimum.at(low, corners, values)
        np.maximum.at(high, corners, values)
        return (high - low) > 1e-6

    for layer in mesh.uv_layers:
        uv = np.zeros(len(mesh.loops) * 2, dtype=np.float64)
        layer.uv.foreach_get("vector", uv)
        seam |= differs(uv[0::2]) | differs(uv[1::2])
    if len(mesh.materials) > 1:
        sides = np.zeros(len(mesh.polygons), dtype=np.int64)
        mesh.polygons.foreach_get("loop_total", sides)
        materials = np.zeros(len(mesh.polygons), dtype=np.int64)
        mesh.polygons.foreach_get("material_index", materials)
        seam |= differs(np.repeat(materials, sides).astype(np.float64))
    return seam


def _co(points: bpy.types.bpy_prop_collection[Any], count: int) -> np.ndarray:
    """The ``co`` of ``count`` vertices or shape-key points as a count x 3 array."""
    out = np.empty(count * 3, dtype=np.float64)
    points.foreach_get("co", out)
    return out.reshape(-1, 3)


def _decimated(mesh: bpy.types.Mesh, ratios: Sequence[float], seams: np.ndarray, hold: float,
               basis: bool) -> list[bpy.types.Mesh]:
    """
    A collapse-decimated copy of ``mesh`` for each of ``ratios``, with about that share of its
    triangles. ``hold`` 1 locks the ``seams`` vertices (no edge of theirs collapses), less only
    discourages collapsing them, 0 ignores them. With ``basis`` the copies are of the shape keys'
    basis, with no keys; without, of the mix the keys' values make.
    """
    copy = mesh.copy()
    assert copy is not None
    scene = bpy.context.scene
    temps: list[bpy.types.Object] = []
    made: list[bpy.types.Mesh] = []
    try:
        for ratio in ratios:
            temp = bpy.data.objects.new(_TEMP_NAME, copy)
            temps.append(temp)
            scene.collection.objects.link(temp)
            modifier = temp.modifiers.new("decimate", 'DECIMATE')
            assert isinstance(modifier, bpy.types.DecimateModifier)
            modifier.decimate_type = 'COLLAPSE'
            modifier.ratio = ratio
        if basis and copy.shape_keys is not None:
            reference = _co(copy.shape_keys.reference_key.points, len(copy.vertices))
            temps[0].shape_key_clear()
            copy.vertices.foreach_set("co", reference.ravel())
        if hold > 0.0 and seams.any():
            group = temps[0].vertex_groups.new(name=_LOCK_GROUP)
            group.add(np.flatnonzero(seams).tolist(), hold, 'REPLACE')
            # Decimate's weights say how freely a vertex collapses: inverted, a seam vertex held
            # fully gets 0, which keeps its edges; held partly, a cost for collapsing them.
            for temp in temps:
                modifier = temp.modifiers["decimate"]
                assert isinstance(modifier, bpy.types.DecimateModifier)
                modifier.vertex_group = _LOCK_GROUP
                modifier.invert_vertex_group = True
                modifier.vertex_group_factor = 10.0
        depsgraph = bpy.context.evaluated_depsgraph_get()  # evaluates the copies in parallel
        for temp in temps:
            made.append(bpy.data.meshes.new_from_object(temp.evaluated_get(depsgraph)))
    except BaseException:
        for reduced in made:
            bpy.data.meshes.remove(reduced)
        raise
    finally:
        for temp in temps:
            bpy.data.objects.remove(temp)
        bpy.data.meshes.remove(copy)
    return made


def _reduced(mesh: bpy.types.Mesh, ratios: Sequence[float], base: int, basis: bool) -> list[tuple[bpy.types.Mesh, str]]:
    """For each of ``ratios`` of ``mesh``'s ``base`` triangles, a decimated copy and how its seams
    were kept: as firmly as its budget allows."""
    seams = _seam_vertices(mesh)
    found: dict[int, tuple[bpy.types.Mesh, str]] = {}
    left = list(range(len(ratios)))
    together = max(1, _TOGETHER // base)
    try:
        for hold, label in ((1.0, "kept"), (0.5, "eased"), (0.0, "moved")):
            over: list[int] = []
            for start in range(0, len(left), together):
                some = left[start:start + together]
                for index, made in zip(some, _decimated(mesh, [ratios[i] for i in some], seams, hold, basis), strict=True):
                    old = found.get(index)
                    found[index] = (made, label)
                    if old is not None:
                        bpy.data.meshes.remove(old[0])
                    if triangle_count(made) > base * ratios[index] * (1.0 + _OVER):
                        over.append(index)
            left = over
            if not left:
                break
    except BaseException:
        for made, _ in found.values():
            bpy.data.meshes.remove(made)
        raise
    return [found[i] for i in range(len(ratios))]


class _Surface:
    """The source's basis surface, for carrying its shape keys over to a decimated level: each
    level vertex takes the shapes' movement at the nearest point of the basis, interpolated
    across the triangle that point lies in."""

    key: bpy.types.Key
    basis: np.ndarray
    triangles: np.ndarray
    surface: Surface
    touching: float

    def __init__(self, mesh: bpy.types.Mesh) -> None:
        key = mesh.shape_keys
        assert key is not None
        self.key = key
        self.basis = _co(key.reference_key.points, len(mesh.vertices))
        mesh.calc_loop_triangles()
        triangles = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", triangles)
        self.triangles = triangles.reshape(-1, 3)
        self.surface = Surface(self.basis, self.triangles)
        size = float(np.max(self.basis.max(axis=0) - self.basis.min(axis=0))) if len(self.basis) else 0.0
        self.touching = _TOUCHING * size

    def weights(self, points: np.ndarray, normals: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """For each of ``points`` (n x 3), the corners of the nearest basis triangle (n x 3) and
        their barycentric weights at the nearest point (n x 3, summing to 1). With ``normals``
        (n x 3), a triangle facing away from its point's normal is passed over for the nearest
        facing its way close by, so a vertex of a closed upper lip never takes the lower lip's
        movement."""
        hits = self.surface.nearest(points)
        nearest, found = hits.location, hits.triangle
        if normals is not None:
            away = np.flatnonzero(np.einsum("ij,ij->i", self.surface.normals(found), normals) < 0.0)
            if len(away):
                reach = _FACING_REACH * hits.distance[away] + self.touching
                better = self.surface.nearest(points[away], reach=1.001 * float(reach.max()), ways=normals[away])
                taken = better.distance <= reach
                nearest[away[taken]], found[away[taken]] = better.location[taken], better.triangle[taken]
        corners = self.triangles[found]
        a, b, c = (self.basis[corners[:, k]] for k in range(3))
        v0, v1, v2 = b - a, c - a, nearest - a
        d00, d01, d11 = (v0 * v0).sum(axis=1), (v0 * v1).sum(axis=1), (v1 * v1).sum(axis=1)
        d20, d21 = (v2 * v0).sum(axis=1), (v2 * v1).sum(axis=1)
        denominator = d00 * d11 - d01 * d01  # |v0|^2 |v1|^2 sin^2 of the corner angle
        sliver = denominator <= _SLIVER * d00 * d11
        safe = np.where(sliver, 1.0, denominator)
        v = (d11 * d20 - d01 * d21) / safe
        w = (d00 * d21 - d01 * d20) / safe
        weights = np.clip(np.stack((1.0 - v - w, v, w), axis=1), 0.0, 1.0)
        total = weights.sum(axis=1, keepdims=True)
        weights = np.divide(weights, total, out=np.zeros_like(weights), where=total > 0.0)
        degenerate = sliver | (total[:, 0] <= 0.0)
        if degenerate.any():  # a sliver triangle: its corner nearest the point carries the movement
            gaps = np.linalg.norm(self.basis[corners[degenerate]] - nearest[degenerate][:, None, :], axis=2)
            weights[degenerate] = np.eye(3)[gaps.argmin(axis=1)]
        return corners, weights

    def carry(self, lod: bpy.types.Object) -> None:
        """Give ``lod`` (whose mesh is a decimated copy of the basis, without keys) every shape key
        of the source, with its settings and the drivers of its Key."""
        mesh = lod.data
        assert isinstance(mesh, bpy.types.Mesh) and mesh.shape_keys is None
        points = _co(mesh.vertices, len(mesh.vertices))
        normals = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
        mesh.vertex_normals.foreach_get("vector", normals)
        corners, weights = self.weights(points, normals.reshape(-1, 3))
        source = self.key
        reference = source.reference_key
        at_rest = self.basis[corners]
        shape = np.empty((len(self.basis), 3), dtype=np.float32)
        for block in source.key_blocks:
            made = lod.shape_key_add(name=block.name, from_mix=False)
            assert made is not None and made.name == block.name
            if block != reference:
                block.points.foreach_get("co", shape.ravel())  # a view, filled in place
                moves = shape[corners] - at_rest
                made.points.foreach_set("co", (points + np.einsum("nki,nk->ni", moves, weights)).ravel())
        key = mesh.shape_keys
        assert key is not None
        key.use_relative = source.use_relative
        key.eval_time = source.eval_time
        for block, made in zip(source.key_blocks, key.key_blocks, strict=True):
            made.relative_key = key.key_blocks[block.relative_key.name]
            made.slider_min = -10.0  # the floor, so the new maximum is never below the minimum
            made.slider_max = block.slider_max
            made.slider_min = block.slider_min
            made.value = block.value
            made.vertex_group = block.vertex_group
            made.mute = block.mute
            made.interpolation = block.interpolation
        _copy_animation(source, key)


def _copy_animation(source: bpy.types.Key, key: bpy.types.Key) -> None:
    """``source``'s action (shared, in the same slot) and the drivers of its key blocks and
    evaluation time, onto ``key`` (the same names): the drivers' variables still read what they
    read (pose driver properties on ``source``, bones, lip sync controls)."""
    animation = source.animation_data
    if animation is None:
        return
    curves = [c for c in animation.drivers if c.data_path.startswith("key_blocks[") or c.data_path == "eval_time"]
    if not curves and animation.action is None:
        return
    target = key.animation_data_create()
    assert target is not None
    if animation.action is not None:
        target.action = animation.action
        if animation.action_slot is not None:
            target.action_slot = animation.action_slot
        target.action_blend_type = animation.action_blend_type
        target.action_extrapolation = animation.action_extrapolation
        target.action_influence = animation.action_influence
    for curve in curves:
        _ = target.drivers.from_existing(src_driver=curve)


def _lost_attributes(source: bpy.types.Mesh, reduced: bpy.types.Mesh) -> list[str]:
    """The attributes of ``source`` (UV maps, colours, generic ones; not Blender's internal ``.``
    ones) that ``reduced`` does not have, or has on another domain or of another type."""
    kept = {(a.name, a.domain, a.data_type) for a in reduced.attributes}
    return sorted(a.name for a in source.attributes
                  if not a.name.startswith(".") and (a.name, a.domain, a.data_type) not in kept)


def _numbers(name: str, values: object, count: int | None = None) -> list[float]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a list of numbers, not {type(values).__name__}")
    out: list[float] = []
    for value in values:
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not finite(value):
            raise ValueError(f"{name} must hold finite numbers, not {shown(value)}")
        out.append(float(value))
    if count is not None and len(out) != count:
        raise ValueError(f"{name} must have one value per level ({count}), not {len(out)}")
    if any(b >= a for a, b in pairwise(out)) or any(v <= 0.0 for v in out):
        raise ValueError(f"{name} must be positive and fall from level to level, not {out}")
    return out


def _remove_old(obj: bpy.types.Object, new: Sequence[bpy.types.Object]) -> None:
    """Remove the LOD levels an earlier ``make_lods`` made of ``obj`` (not ``new``, this one's)."""
    for other in owned(obj.name, "agent_lod"):
        if other is obj or any(other is level for level in new):
            continue
        mesh = other.data
        bpy.data.objects.remove(other)
        if isinstance(mesh, bpy.types.Mesh) and mesh.users == 0:
            bpy.data.meshes.remove(mesh)


def make_lods(
    obj: bpy.types.Object,
    *,
    ratios: Sequence[float] = (1.0, 0.5, 0.25, 0.125),
    screen_sizes: Sequence[float] | None = None,
    shape_keys: bool = True,
) -> list[bpy.types.Object]:
    """
    A LOD chain for mesh object ``obj``: LOD0 is ``obj`` itself; each later level is a copy (named
    ``<name>_LOD<n>``, at ``obj``'s transform, in its collections, with its modifiers, materials
    and vertex groups) whose mesh is collapse-decimated to ``ratios[n]`` of LOD0's triangles. The
    mesh as stored is decimated (before modifiers). Vertices on UV seams and between materials
    stay where they are; if that keeps a level more than 10% over its budget, they are only
    discouraged from moving, then let go (``agent_lod["seams"]`` says which: ``kept``, ``eased``
    or ``moved``). Decimation interpolates corner, point, edge and face data, so UV maps, colour
    attributes (outline normals, paint masks) and generic attributes come along. Running it
    again replaces the levels it made.

    With ``shape_keys`` (and a mesh that has them) the shape keys' basis is decimated, and each
    level gets every key: the same name, relative key, slider range, value, vertex group, mute
    and interpolation, its points moved as the source's basis surface moves at the nearest point
    to each level vertex (barycentric in the source triangle there; of the triangles near it,
    the nearest facing the vertex's way, so closed lips and eyelids keep their sides). The Key's
    action is shared with each level's (in the same slot), and the drivers of its key blocks
    (pose drivers, lip sync) are copied, reading what they read (a pose driver's properties stay
    on the source's Key, so a level follows LOD0's pose driver; run ``make_lods`` again after
    changing it); NLA tracks on the Key are not carried over. Without, the mix the keys' current
    values make is decimated and the levels have no keys.

    Each level records ``agent_lod``: ``of`` (LOD0's name), ``level``, ``triangles``, ``ratio``
    (asked), ``screen_size``, ``seams`` and ``lost_attributes`` (the mesh's attributes the level
    lacks; LOD0's is empty). A level keeps its source's ``agent.toon`` settings (it shades the
    same in the TOON view); LOD0's other records (collision, sockets) stay LOD0's. A level keeps
    LOD0's parts (``agent.parts``): each of its faces takes the part of LOD0's nearest face.

    :param ratios: Shares of LOD0's triangles, the first 1.0, falling.
    :param screen_sizes: The screen size (share of the screen's height, as Unreal measures it) below
        which each level shows; default ``sqrt(ratio)``, which keeps triangles per screen area level.
    :param shape_keys: Carry the shape keys and their drivers over to every level.
    :return: The levels, LOD0 first.
    """
    if not isinstance(obj, bpy.types.Object) or not isinstance(obj.data, bpy.types.Mesh):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise TypeError(f"obj must be a mesh object, not {getattr(obj, 'name', type(obj).__name__)!r}")
    if obj.mode == 'EDIT':
        raise ValueError(f"{obj.name!r} is in Edit mode, whose changes live in a separate copy; switch to Object mode")
    if not isinstance(cast(object, shape_keys), bool):  # MCP callers send any JSON type
        raise TypeError(f"shape_keys must be true or false, not {shape_keys!r}")
    shares = _numbers("ratios", ratios)
    if not 1 <= len(shares) <= 8 or shares[0] != 1.0:
        raise ValueError(f"ratios must be 1 to 8 shares, the first 1.0 (LOD0 itself), not {shares}")
    sizes = [math.sqrt(r) for r in shares] if screen_sizes is None else _numbers("screen_sizes", screen_sizes,
                                                                                  len(shares))
    mesh = obj.data
    base = triangle_count(mesh)
    if base == 0:
        raise ValueError(f"{obj.name!r} has no faces to decimate")
    carry = shape_keys and mesh.shape_keys is not None
    with_parts = has_parts(obj)
    chain = [obj]
    made: list[bpy.types.Object] = []
    meshes: list[tuple[bpy.types.Mesh, str]] = []
    try:  # the old levels stay until the new chain is made: a failure leaves them as they were
        surface = _Surface(mesh) if carry else None
        meshes = _reduced(mesh, shares[1:], base, carry)
        for level, (ratio, size) in enumerate(zip(shares[1:], sizes[1:], strict=True), start=1):
            reduced, how = meshes[level - 1]
            reduced.name = f"{obj.name}_LOD{level}"
            lod = obj.copy()
            assert lod is not None
            lod.data = reduced
            lod.name = f"{obj.name}_LOD{level}"
            made.append(lod)
            for collection in list(obj.users_collection) or [bpy.context.scene.collection]:
                collection.objects.link(lod)
            lock = lod.vertex_groups.get(_LOCK_GROUP)
            if lock is not None:
                lod.vertex_groups.remove(lock)
            for key in [k for k in lod.keys() if k.startswith("agent_") and k not in _KEPT_RECORDS]:  # noqa: SIM118 (an ID's custom properties)
                del lod[key]  # LOD0's own records (collision, sockets) are not the level's
            if surface is not None:
                surface.carry(lod)
            if with_parts:  # decimation blends the ids at part borders: take each face's from LOD0
                _ = transfer(obj, lod)
            lod["agent_lod"] = {"of": obj.name, "level": level, "triangles": triangle_count(reduced), "ratio": ratio,
                                "screen_size": size, "seams": how, "lost_attributes": _lost_attributes(mesh, reduced)}
            chain.append(lod)
    except BaseException:
        for lod in made:
            bpy.data.objects.remove(lod)
        for reduced, _ in meshes:
            bpy.data.meshes.remove(reduced)
        raise
    _remove_old(obj, made)
    for level, lod in enumerate(made, start=1):  # their own names, now the old levels' are free
        lod.name = f"{obj.name}_LOD{level}"
        cast(bpy.types.Mesh, lod.data).name = f"{obj.name}_LOD{level}"
    obj["agent_lod"] = {"of": obj.name, "level": 0, "triangles": base, "ratio": 1.0, "screen_size": sizes[0],
                        "seams": "kept", "lost_attributes": []}
    return chain


@returns("of", "level", "triangles", "ratio", "screen_size", "seams", optional=("lost_attributes",))
def lod_record(obj: bpy.types.Object) -> dict[str, Any] | None:
    """``obj``'s ``agent_lod`` record as plain data, if ``make_lods`` made or chained it."""
    record = obj.get("agent_lod")
    if record is None or not hasattr(record, "to_dict"):
        return None
    return dict(record.to_dict())
