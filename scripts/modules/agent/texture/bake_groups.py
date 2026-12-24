# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Bake groups, as in Marmoset Toolbag: several low/high pairs baked into one texture set, each low
measured on its own high meshes only, so parts that overlap in space (a strap over a
breastplate) do not bleed into each other. Pairs are matched by name. Previews bake quickly, and
a cage view shows where a cage lets rays miss before a full bake.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Iterable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

import _agent
import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix

from .. import _weights
from .._numbers import finite, shown
from .._result import returns
from ..snapshot import VIEWS, view_matrices
from ._png import write_png
from .mesh_maps import (
    MESH_MAPS,
    auto_cage,
    corner_tangents,
    distance_arg,
    evaluated_mesh,
    store_map,
    triangulated_copy,
    world_positions,
)

__all__ = ("GROUP_MAPS", "BakeGroup", "bake_groups", "cage_view", "match_groups")

#: The maps ``bake_groups`` makes: ``MESH_MAPS``, and ``MISSED`` (1 where the ray from the cage
#: met no high mesh), ``ID`` (a colour per material of the high meshes) and ``COLOR`` (their
#: active colour attribute, linear RGB).
GROUP_MAPS: tuple[str, ...] = (*MESH_MAPS, "MISSED", "ID", "COLOR")
_DEFAULT_MAPS: tuple[str, ...] = ("TANGENT_NORMAL", "AO", "CURVATURE", "THICKNESS", "POSITION", "ID")
_DUPLICATE = re.compile(r"\.\d{3,}$")
_MAX_SIZE = 16384
_MAX_SAMPLES = 4096
_WIRE = (255, 255, 0, 255)
_SHARE = "agent_missed"

Array = npt.NDArray[np.float64]
F32 = npt.NDArray[np.float32]


@dataclass
class BakeGroup:
    """
    Objects baked together: each of ``lows`` is measured on ``highs`` only (as the scene shows
    them, as one surface), by rays from ``cage`` (a copy of the group's one low, moved out where
    it must be) or from the low pushed out along its normals.
    """

    name: str
    lows: list[bpy.types.Object] = field(default_factory=list)
    highs: list[bpy.types.Object] = field(default_factory=list)
    cage: bpy.types.Object | None = None


# --------------------------------------------------------------------------------------------
# Matching


def _resolve(objects: Iterable[bpy.types.Object | str]) -> list[bpy.types.Object]:
    found: list[bpy.types.Object] = []
    for item in objects:
        if isinstance(item, str):
            obj = bpy.data.objects.get(item)
            if obj is None:
                raise ValueError(f"no object named {item!r}")
            found.append(obj)
        else:
            found.append(item)
    return found


def _role(name: str, suffix_sets: Sequence[tuple[str, Sequence[str]]]) -> tuple[str, str] | None:
    """(role, base) for the first role whose suffix ``name`` ends with (any case), else None."""
    lower = name.casefold()
    for role, suffixes in suffix_sets:
        for suffix in sorted(suffixes, key=len, reverse=True):
            if suffix and len(name) > len(suffix) and lower.endswith(suffix.casefold()):
                return role, name[: len(name) - len(suffix)]
    return None


@returns(dynamic=True)
def match_groups(
    objects: Iterable[bpy.types.Object | str],
    *,
    low_suffixes: Sequence[str] = ("_low", "_lo", ".low"),
    high_suffixes: Sequence[str] = ("_high", "_hi", ".high"),
    cage_suffixes: Sequence[str] = ("_cage", ".cage"),
) -> dict[str, BakeGroup]:
    """
    Group mesh objects into bake groups by name: ``<base><low suffix>``, ``<base><high
    suffix>`` and ``<base><cage suffix>`` share the group ``<base>``. Suffixes and bases match
    in any case, and a duplicate number after the suffix (``Sword_high.001``) is ignored, so
    that object is a second high of ``Sword``. A group takes its name from its first low (in
    name order), and its objects are listed in name order. Objects that are not meshes, or whose
    names carry none of the suffixes, are left out.

    :param objects: Objects or object names, e.g. ``bpy.context.selected_objects``.
    :return: Base name to group, in name order.
    :raises ValueError: For a group with lows but no high or highs but no low, a cage whose
        group has not exactly one low, two cages in a group, or an unknown object name. The
        message names every object concerned.
    """
    suffix_sets = (("cage", cage_suffixes), ("low", low_suffixes), ("high", high_suffixes))
    groups: dict[str, BakeGroup] = {}
    cages: dict[str, list[bpy.types.Object]] = {}
    for obj in sorted(_resolve(objects), key=lambda o: o.name):
        if not isinstance(obj.data, bpy.types.Mesh):
            continue
        found = _role(_DUPLICATE.sub("", obj.name), suffix_sets)
        if found is None:
            continue
        role, base = found
        key = base.casefold()
        group = groups.setdefault(key, BakeGroup(base))
        if role == "low":
            if not group.lows:
                group.name = base  # named as its (first) low is
            group.lows.append(obj)
        elif role == "high":
            group.highs.append(obj)
        else:
            cages.setdefault(key, []).append(obj)
    problems: list[str] = []
    for key, found_cages in cages.items():
        group = groups[key]
        if len(found_cages) > 1:
            problems.append(f"two cages for {group.name!r}: {', '.join(sorted(o.name for o in found_cages))}")
        elif len(group.lows) != 1:
            problems.append(f"cage {found_cages[0].name!r} needs one low in its group, not {len(group.lows)}")
        else:
            group.cage = found_cages[0]
    for group in groups.values():
        if group.lows and not group.highs:
            problems.append(f"no high for {', '.join(sorted(o.name for o in group.lows))}")
        if group.highs and not group.lows:
            problems.append(f"no low for {', '.join(sorted(o.name for o in group.highs))}")
    if problems:
        raise ValueError("; ".join(problems))
    return {g.name: g for g in sorted(groups.values(), key=lambda g: g.name.casefold())}


# --------------------------------------------------------------------------------------------
# Baking


@dataclass
class _Highs:
    """A group's high meshes as the scene shows them, with what the native bake needs of them."""

    meshes: list[bpy.types.Mesh]
    matrices: list[Matrix]
    positions: list[Array]  # world
    ids: npt.NDArray[np.int32] | None
    colors: F32 | None
    bounds: tuple[Array, Array]


@dataclass
class _LowBake:
    """One low's raw maps and how they were made."""

    maps: dict[str, F32]
    mesh: bpy.types.Mesh
    matrix: Matrix
    uv_map: str
    cage_positions: Array  # world, per vertex: the cage the rays started on (approximately, when pushed)
    cage_extrusion: float
    max_distance: float


def _check_groups(groups: Mapping[str, BakeGroup] | Iterable[BakeGroup]) -> list[BakeGroup]:
    group_list = list(groups.values()) if isinstance(groups, Mapping) else list(groups)
    if not group_list:
        raise ValueError("no bake groups")
    seen: dict[str, str] = {}
    for group in group_list:
        if not group.lows or not group.highs:
            raise ValueError(f"group {group.name!r} needs at least one low and one high")
        if group.cage is not None and len(group.lows) != 1:
            raise ValueError(f"group {group.name!r} has a cage, so it may have only one low, not {len(group.lows)}")
        members = [*group.lows, *group.highs, *([group.cage] if group.cage is not None else [])]
        for obj in members:
            if not isinstance(obj.data, bpy.types.Mesh):
                raise TypeError(f"{obj.name!r} in group {group.name!r} is not a mesh object (type {obj.type})")
            if obj.name in seen:
                raise ValueError(f"{obj.name!r} is in group {seen[obj.name]!r} and in {group.name!r}")
            seen[obj.name] = group.name
    return group_list


def _material_ids(groups: Sequence[BakeGroup]) -> dict[str, int]:
    """Each material of the high meshes, by name, to its ID; "" (no material) is 0."""
    names = {slot.material.name for g in groups for obj in g.highs for slot in obj.material_slots
             if slot.material is not None}
    return {name: i for i, name in enumerate(["", *sorted(names)])}


def _corner_colors(mesh: bpy.types.Mesh) -> F32:
    """The active colour attribute per corner, linear RGBA; white without one."""
    corners = len(mesh.loops)
    attribute = mesh.color_attributes.active_color
    if not isinstance(attribute, bpy.types.FloatColorAttribute | bpy.types.ByteColorAttribute):
        return np.ones((corners, 4), dtype=np.float32)
    values = np.zeros(len(attribute.data) * 4, dtype=np.float32)
    attribute.data.foreach_get("color", values)
    values = values.reshape(-1, 4)
    if attribute.domain == 'POINT':
        corner_verts = np.zeros(corners, dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", corner_verts)
        values = values[corner_verts]
    return values


def _evaluate_highs(group: BakeGroup, depsgraph: bpy.types.Depsgraph, cleanup: ExitStack, *,
                    material_ids: dict[str, int] | None, colors: bool) -> _Highs:
    meshes: list[bpy.types.Mesh] = []
    matrices: list[Matrix] = []
    positions: list[Array] = []
    ids: list[npt.NDArray[np.int32]] = []
    corner_colors: list[F32] = []
    for obj in group.highs:
        mesh, matrix = evaluated_mesh(obj, depsgraph, cleanup)
        if len(mesh.polygons) == 0:
            raise ValueError(f"{obj.name!r} has no faces")
        meshes.append(mesh)
        matrices.append(matrix)
        positions.append(world_positions(mesh, matrix))
        if material_ids is not None:
            slots = [material_ids[s.material.name] if s.material is not None else 0 for s in obj.material_slots]
            index = np.zeros(len(mesh.polygons), dtype=np.int32)
            mesh.polygons.foreach_get("material_index", index)
            table = np.array([*slots, 0], dtype=np.int32)  # an index past the slots: no material
            ids.append(table[np.clip(index, 0, len(slots))])
        if colors:
            corner_colors.append(_corner_colors(mesh))
    stacked = np.vstack(positions)
    return _Highs(meshes, matrices, positions,
                  np.concatenate(ids).astype(np.int32) if material_ids is not None else None,
                  np.vstack(corner_colors).astype(np.float32) if colors else None,
                  (stacked.min(axis=0), stacked.max(axis=0)))


def _skew(low_obj: bpy.types.Object, low: bpy.types.Mesh, skew: float | str) -> F32 | None:
    """Per-corner skew from a number, or from a vertex group or float attribute of the low."""
    corners = len(low.loops)
    if not isinstance(skew, str):
        return None if skew == 0.0 else np.full(corners, skew, dtype=np.float32)
    corner_verts = np.zeros(corners, dtype=np.int32)
    low.loops.foreach_get("vertex_index", corner_verts)
    group = low_obj.vertex_groups.get(skew)
    if group is not None:
        weights = _weights.of_group(low, group.index).astype(np.float32)
        return np.clip(weights[corner_verts], 0.0, 1.0)
    # Not attributes.get(): fake-bpy-module types it as returning only the default.
    attribute = next((a for a in low.attributes if a.name == skew), None)
    if not isinstance(attribute, bpy.types.FloatAttribute) or attribute.domain not in {'POINT', 'CORNER'}:
        raise ValueError(f"{low_obj.name!r} has no vertex group or float point/corner attribute {skew!r} for skew")
    values = np.zeros(len(attribute.data), dtype=np.float32)
    attribute.data.foreach_get("value", values)
    if attribute.domain == 'POINT':
        values = values[corner_verts]
    if not np.isfinite(values).all():
        raise ValueError(f"skew attribute {skew!r} of {low_obj.name!r} has non-finite values")
    return np.clip(values, 0.0, 1.0)


def _pick_uv_map(low_obj: bpy.types.Object, low: bpy.types.Mesh, uv_map: str | None) -> str:
    if uv_map is None:
        active = low.uv_layers.active
        if active is None:
            raise ValueError(f"{low_obj.name!r} has no UV map")
        return active.name
    if low.uv_layers.get(uv_map) is None:
        layers = ", ".join(layer.name for layer in low.uv_layers) or "none"
        raise ValueError(f"{low_obj.name!r} has no UV map {uv_map!r} (UV maps: {layers})")
    return uv_map


def _bake_low(low_obj: bpy.types.Object, group: BakeGroup, highs: _Highs, depsgraph: bpy.types.Depsgraph,
              cleanup: ExitStack, *, names: Sequence[str], size: int, uv_map: str | None, samples: int,
              cage: float | None, reach: float | None, ao_distance: float, skew: float | str) -> _LowBake:
    low, low_matrix = evaluated_mesh(low_obj, depsgraph, cleanup)
    if len(low.polygons) == 0:
        raise ValueError(f"{low_obj.name!r} has no faces")
    uv_name = _pick_uv_map(low_obj, low, uv_map)
    tangents = None
    if "TANGENT_NORMAL" in names:
        corners = np.zeros(len(low.polygons), dtype=np.int32)
        low.polygons.foreach_get("loop_total", corners)
        if corners.max() > 4:
            low = triangulated_copy(low, cleanup)  # same vertices; tangents need tris and quads
        tangents = corner_tangents(low, uv_name)
    low_co = world_positions(low, low_matrix)
    cage_positions = None
    if group.cage is not None:
        cage_mesh, cage_matrix = evaluated_mesh(group.cage, depsgraph, cleanup)
        if len(cage_mesh.vertices) != len(low.vertices):
            raise ValueError(f"cage {group.cage.name!r} has {len(cage_mesh.vertices)} vertices and low "
                             f"{low_obj.name!r} {len(low.vertices)}: a cage is a copy of its low, moved")
        cage_co = world_positions(cage_mesh, cage_matrix)
        extrusion = 0.0
        offset = float(np.linalg.norm(cage_co - low_co, axis=1).max())
        cage_positions = cage_co.astype(np.float32).reshape(-1)
        reach_used = reach if reach is not None else 2.0 * offset
    else:
        extrusion = cage if cage is not None else auto_cage(low, low_matrix, list(zip(highs.meshes, highs.matrices,
                                                                                      strict=True)))
        reach_used = reach if reach is not None else 2.0 * extrusion
        normals = np.zeros(len(low.vertices) * 3)
        low.vertices.foreach_get("normal", normals)
        normal_matrix = np.array(low_matrix.to_3x3().inverted_safe().transposed())
        world_normals = normals.reshape(-1, 3) @ normal_matrix.T
        world_normals /= np.maximum(np.linalg.norm(world_normals, axis=1, keepdims=True), 1e-12)
        cage_co = low_co + world_normals * extrusion
    result = _agent.bake_mesh_maps(
        low, uv_name, size, size, list(names), low_matrix=low_matrix, high=highs.meshes, high_matrix=highs.matrices,
        cage_extrusion=extrusion, cage_positions=cage_positions, skew=_skew(low_obj, low, skew),
        max_distance=reach_used, ao_distance=ao_distance, samples=samples, tangents=tangents,
        ids=highs.ids if "ID" in names else None, colors=highs.colors if "COLOR" in names else None,
        padding=0, uncovered=math.nan)
    maps = {m: np.frombuffer(result[m], dtype=np.float32).reshape(size, size, 4).copy() for m in names}
    return _LowBake(maps, low, low_matrix, uv_name, cage_co, extrusion, reach_used)


def _fresh_depsgraph(group: BakeGroup) -> bpy.types.Depsgraph:
    """The evaluated scene, with the group's objects evaluated again."""
    # Not every data API call tags its change (removing a UV map does not).
    for obj in (*group.lows, *group.highs, *([group.cage] if group.cage is not None else [])):
        obj.update_tag(refresh={'DATA'})
    return bpy.context.evaluated_depsgraph_get()


def _check_maps(maps: Sequence[str]) -> tuple[str, ...]:
    if isinstance(maps, str):
        raise TypeError(f"maps must be a sequence of map names, not the string {maps!r}")
    names = tuple(maps)
    if not names:
        raise ValueError("maps is empty")
    for map_name in names:
        if map_name not in GROUP_MAPS:
            raise ValueError(f"unknown map {map_name!r} (maps: {', '.join(GROUP_MAPS)})")
    if len(set(names)) != len(names):
        raise ValueError(f"maps lists a map twice: {names}")
    return names


def _check_skew(skew: float | str) -> None:
    if isinstance(skew, str):
        if not skew:
            raise ValueError("skew must be a number from 0 to 1 or a vertex group or attribute name, not ''")
    elif not (finite(skew) and 0.0 <= skew <= 1.0):
        raise ValueError(f"skew must be from 0 to 1, not {shown(skew)}")


@returns(dynamic=True)
def bake_groups(
    groups: Mapping[str, BakeGroup] | Iterable[BakeGroup],
    *,
    size: int = 2048,
    maps: Sequence[str] = _DEFAULT_MAPS,
    uv_map: str | None = None,
    samples: int = 64,
    cage_extrusion: float | str = "AUTO",
    max_distance: float | str = "AUTO",
    ao_distance: float = 0.0,
    skew: float | str = 0.0,
    padding: int = 8,
    preview: bool = False,
    name: str = "bake",
    out_dir: str | None = None,
) -> dict[str, bpy.types.Image]:
    """
    Bake every group's lows into one texture set. Each low's rays meet only its own group's high
    meshes (all of them, as one surface, modifiers applied, in world space), so groups may
    overlap in space without baking each other's detail. The lows' UV layouts share the images:
    each texel takes the bake of the low whose UVs cover it (the later low in group order where
    UVs overlap), and padding is added once, after all of them.

    Maps are those of ``agent.texture.bake_mesh_maps`` (``MESH_MAPS``) and:

    - ``MISSED``: 1 where the ray from the cage met no high mesh, else 0 (check a cage).
    - ``ID``: a colour per material of the high meshes, so masks can be picked by material.
      IDs are in the ``ids`` entry of the image's ``agent_mesh_map`` property (no material is
      0); the colour of an ID has hue ``fract(id * 0.618034)``, saturation 0.7, value 0.95.
    - ``COLOR``: the high meshes' active colour attribute (linear RGB; white without one).

    POSITION spans the bounding box of all the groups' high meshes; HEIGHT's range is the
    largest height in any group.

    :param groups: Groups, e.g. from ``match_groups``.
    :param size: Image width and height in pixels.
    :param maps: Which maps, from ``GROUP_MAPS``.
    :param uv_map: The lows' UV map (default: each low's active one).
    :param samples: Rays per texel for AO and thickness.
    :param cage_extrusion: How far out rays start, in world units, for groups without a cage
        object. ``"AUTO"``: per low, 1.25 x the farthest the surfaces get from each other. Must
        stay ``"AUTO"`` when a group has a cage object.
    :param max_distance: How far rays from the cage look (0: no limit). ``"AUTO"``: twice the
        extrusion, or twice the cage's largest offset from the low.
    :param ao_distance: How far AO and thickness rays look (0: the measured surface's size).
    :param skew: Bends rays from the smoothed normals toward each face's own normal, so details
        on flat faces next to bevels land where the UVs put them (0 to 1). A number, or the name
        of a vertex group or float point/corner attribute of the lows giving it per vertex.
    :param padding: Pixels past the UV islands that take their nearest texel's value.
    :param preview: Bake at a quarter of ``size`` with at most 4 samples (and a quarter of the
        padding), into images named ``<name>_preview_<map>``: seconds instead of minutes,
        to check cages, groups and maps before the full bake.
    :param name: Images are named ``<name>_<map>`` in lower case, replacing images of those names.
    :param out_dir: If given, each map is also written there as a 16-bit PNG (see
        ``bake_mesh_maps``).
    :return: Map name to image, in the order of ``maps``. Each image's ``agent_mesh_map``
        property records the groups, the settings each low was baked with, ``seconds`` (the
        whole bake's time) and ``preview``.
    :raises TypeError: For an object that is not a mesh, or ``maps`` given as one string.
    :raises ValueError: For an unknown or repeated map, a size, sample count, distance or skew
        out of range, a group without lows or highs, an object in two groups, a cage that is not
        a copy of its group's one low, or a mesh without faces or the UV map.
    """
    group_list = _check_groups(groups)
    names = _check_maps(maps)
    if not 1 <= size <= _MAX_SIZE:
        raise ValueError(f"size must be between 1 and {_MAX_SIZE}, not {size}")
    if not 1 <= samples <= _MAX_SAMPLES:
        raise ValueError(f"samples must be between 1 and {_MAX_SAMPLES}, not {samples}")
    if padding < 0:
        raise ValueError(f"padding must not be negative, not {padding}")
    if not (finite(ao_distance) and ao_distance >= 0.0):
        raise ValueError(f"ao_distance must be finite and not negative, not {shown(ao_distance)}")
    if not name:
        raise ValueError("name must not be empty")
    _check_skew(skew)
    cage = distance_arg(cage_extrusion, "cage_extrusion")
    reach = distance_arg(max_distance, "max_distance")
    if cage is not None and any(g.cage is not None for g in group_list):
        raise ValueError("cage_extrusion must stay 'AUTO' when a group has a cage object")
    if preview:
        size, samples, padding = max(size // 4, 1), min(samples, 4), padding // 4
    material_ids = _material_ids(group_list) if "ID" in names else None

    start = time.perf_counter()
    composite = {m: np.zeros((size, size, 4), dtype=np.float32) for m in names}
    for image in composite.values():
        image[..., :3] = np.nan
    world = {"min": np.full(3, np.inf), "max": np.full(3, -np.inf)}
    lows: dict[str, dict[str, object]] = {}
    for group in group_list:
        with ExitStack() as cleanup:  # a group's evaluated meshes go before the next group's
            depsgraph = _fresh_depsgraph(group)
            highs = _evaluate_highs(group, depsgraph, cleanup, material_ids=material_ids, colors="COLOR" in names)
            low_min, extent = highs.bounds[0], highs.bounds[1] - highs.bounds[0]
            world["min"] = np.minimum(world["min"], highs.bounds[0])
            world["max"] = np.maximum(world["max"], highs.bounds[1])
            for low_obj in group.lows:
                baked = _bake_low(low_obj, group, highs, depsgraph, cleanup, names=names, size=size, uv_map=uv_map,
                                  samples=samples, cage=cage, reach=reach, ao_distance=ao_distance, skew=skew)
                lows[low_obj.name] = {"group": group.name, "uv_map": baked.uv_map,
                                      "cage": group.cage.name if group.cage is not None else "",
                                      "cage_extrusion": baked.cage_extrusion, "max_distance": baked.max_distance}
                for map_name, pixels in baked.maps.items():
                    if map_name == "POSITION":  # back to world units: groups have their own boxes
                        pixels[..., :3] = low_min + pixels[..., :3] * extent
                    covered = pixels[..., 3] > 0.0
                    composite[map_name][covered] = pixels[covered]

    span = world["max"] - world["min"]
    elapsed = time.perf_counter() - start
    images: dict[str, bpy.types.Image] = {}
    prefix = f"{name}_preview" if preview else name
    for map_name in names:
        pixels = composite[map_name]
        if map_name == "POSITION":
            pixels[..., :3] = np.where(span > 1e-12, (pixels[..., :3] - world["min"]) / np.where(span > 1e-12, span, 1.0),
                                       0.5)
        rgb = np.ascontiguousarray(pixels[..., :3])
        padded = np.frombuffer(_agent.uv_dilate(rgb, size, size, 3, padding), dtype=np.float32).reshape(size, size, 3)
        pixels[..., :3] = np.nan_to_num(padded, nan=0.0)
        info: dict[str, object] = {
            "map": map_name, "groups": [g.name for g in group_list], "lows": lows, "size": size,
            "samples": samples, "ao_distance": ao_distance, "preview": preview, "seconds": elapsed,
        }
        if map_name == "ID" and material_ids is not None:
            info["ids"] = material_ids
        images[map_name] = store_map(map_name, pixels, f"{prefix}_{map_name.lower()}", info,
                                     (world["min"], world["max"]), out_dir)
    return images


# --------------------------------------------------------------------------------------------
# Cage view


def _missed_share(baked: _LowBake, size: int) -> Array:
    """Per face of the low: the share of its texels whose ray missed (-1: it has none)."""
    mesh = baked.mesh
    faces = len(mesh.polygons)
    totals = np.zeros(faces, dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", totals)
    face_of_corner = np.repeat(np.arange(faces, dtype=np.float32), totals)
    owner = np.frombuffer(_agent.uv_face_priority(mesh, baked.uv_map), dtype=np.float32)  # as the bake has it
    image, coverage = _agent.uv_rasterize(mesh, baked.uv_map, face_of_corner, 1, size, size, padding=0,
                                          face_priority=owner)
    face = np.rint(np.frombuffer(image, dtype=np.float32)).astype(np.int64)
    missed = baked.maps["MISSED"][..., 0].reshape(-1)
    inside = (np.frombuffer(coverage, dtype=np.uint8) > 0) & np.isfinite(missed)
    counts = np.bincount(face[inside], minlength=faces).astype(np.float64)
    hits = np.bincount(face[inside], weights=missed[inside].astype(np.float64), minlength=faces)
    return np.where(counts > 0, hits / np.maximum(counts, 1.0), -1.0)


def _mesh_copy(mesh: bpy.types.Mesh, name: str, cleanup: ExitStack) -> bpy.types.Mesh:
    """A copy of ``mesh`` (an evaluated one included) in ``bpy.data``, removed by ``cleanup``."""
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        copy = bpy.data.meshes.new(name)
        cleanup.callback(bpy.data.meshes.remove, copy)
        bm.to_mesh(copy)
    finally:
        bm.free()
    return copy


def cage_view(
    group: BakeGroup,
    *,
    size: int = 512,
    views: Sequence[str] = ("front", "right", "top"),
    uv_map: str | None = None,
    cage_extrusion: float | str = "AUTO",
    max_distance: float | str = "AUTO",
    skew: float | str = 0.0,
    bake_size: int = 256,
    filepath: str | Path | None = None,
) -> Path:
    """
    A picture for checking a group's cage before baking: one cell per view (names from
    ``agent.snapshot.VIEWS``), side by side. Each shows the lows with their faces coloured by the
    share of their bake rays that miss the high meshes (from a quick ``MISSED`` bake at
    ``bake_size``): grey where none miss, through to red where all do, and blue for faces too
    small, or overlapped in UV, to get a texel of their own. The cage is drawn over them as
    yellow wire: the group's cage object, or each low pushed out along its vertex normals by the
    extrusion a bake would use (bakes push along the normals interpolated across each face, so
    on hard edges the drawn cage is approximate; the colours come from the bake's own rays).

    :param cage_extrusion: As for ``bake_groups``.
    :param max_distance: As for ``bake_groups``.
    :param skew: As for ``bake_groups``: give the bake's value, so the rays checked are the
        bake's.
    :param bake_size: Size of the ``MISSED`` bake the colours come from.
    :param filepath: Where to write the PNG (default: ``<temp dir>/agent_cage_<group>.png``).
    :return: The path written.
    :raises ValueError: As ``bake_groups``, or for an unknown view.
    """
    _ = _check_groups([group])
    unknown = [v for v in views if v not in VIEWS]
    if unknown or not views:
        raise ValueError(f"unknown view {unknown[0] if unknown else ''!r}; views: {', '.join(VIEWS)}")
    if not 8 <= size <= 4096 or not 8 <= bake_size <= 4096:
        raise ValueError(f"size and bake_size must be between 8 and 4096, not {size} and {bake_size}")
    cage = distance_arg(cage_extrusion, "cage_extrusion")
    reach = distance_arg(max_distance, "max_distance")
    if cage is not None and group.cage is not None:
        raise ValueError("cage_extrusion must stay 'AUTO' when the group has a cage object")
    _check_skew(skew)
    path = Path(filepath) if filepath is not None else (
        Path(bpy.app.tempdir or "/tmp") / f"agent_cage_{bpy.path.clean_name(group.name)}.png")

    with ExitStack() as cleanup:
        depsgraph = _fresh_depsgraph(group)
        highs = _evaluate_highs(group, depsgraph, cleanup, material_ids=None, colors=False)
        # (mesh, object-to-world matrix, raster_view mode, wire colour) of each thing drawn.
        drawn: list[tuple[bpy.types.Mesh, Matrix, str, tuple[float, float, float, float]]] = []
        points: list[Array] = []
        for low_obj in group.lows:
            baked = _bake_low(low_obj, group, highs, depsgraph, cleanup, names=("MISSED",), size=bake_size,
                              uv_map=uv_map, samples=1, cage=cage, reach=reach, ao_distance=0.0, skew=skew)
            share = _missed_share(baked, bake_size)
            colors = np.empty((len(share), 4), dtype=np.float32)
            colors[:] = (0.25, 0.45, 0.9, 1.0)  # no texel
            known = share >= 0.0
            colors[known, 0] = 0.6 + 0.4 * share[known]
            colors[known, 1] = 0.6 * (1.0 - share[known])
            colors[known, 2] = 0.6 * (1.0 - share[known])
            totals = np.zeros(len(share), dtype=np.int32)
            baked.mesh.polygons.foreach_get("loop_total", totals)
            low_copy = _mesh_copy(baked.mesh, "agent_cage_view_low", cleanup)
            attribute = low_copy.color_attributes.new(_SHARE, 'FLOAT_COLOR', 'CORNER')
            assert isinstance(attribute, bpy.types.FloatColorAttribute)
            attribute.data.foreach_set("color", np.repeat(colors, totals, axis=0).reshape(-1))
            cage_copy = _mesh_copy(baked.mesh, "agent_cage_view_cage", cleanup)
            cage_copy.vertices.foreach_set("co", baked.cage_positions.astype(np.float32).reshape(-1))
            cage_copy.update()
            drawn.append((low_copy, baked.matrix, "ATTRIBUTE", (0.0, 0.0, 0.0, 0.35)))
            drawn.append((cage_copy, Matrix.Identity(4), "CLAY", (1.0, 1.0, 0.0, 1.0)))
            points += [world_positions(baked.mesh, baked.matrix), baked.cage_positions]

        everything = np.vstack(points)
        lo, hi = everything.min(axis=0).tolist(), everything.max(axis=0).tolist()
        sheet = np.zeros((size, size * len(views), 4), dtype=np.uint8)
        for column, view in enumerate(views):
            view_matrix, projection = view_matrices(lo, hi, view)
            color = np.empty((size, size, 4), dtype=np.uint8)
            color[:] = (46, 46, 46, 255)
            depth = np.full(size * size, np.inf, dtype=np.float32)
            # The cages go in a picture of their own (their faces would hide the lows): only their
            # lines are kept, drawn over the lows.
            wire = np.empty_like(color)
            wire[:] = (255, 0, 255, 255)
            wire_depth = np.full(size * size, np.inf, dtype=np.float32)
            for mesh, matrix, mode, wire_color in drawn:
                cage_part = mode == "CLAY"
                object_to_view = view_matrix @ matrix
                _ = _agent.raster_view(mesh, projection @ object_to_view, size, size, mode, view_matrix=object_to_view,
                                       attribute=None if cage_part else _SHARE, wire=True, wire_color=wire_color,
                                       color_buffer=wire if cage_part else color,
                                       depth_buffer=wire_depth if cage_part else depth)
            lines = np.all(wire == _WIRE, axis=2)
            color[lines] = _WIRE
            sheet[:, column * size:(column + 1) * size] = color
    return write_png(path, sheet.astype(np.float32) / 255.0, bit_depth=8)
