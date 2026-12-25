# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Mesh maps: ambient occlusion, thickness, curvature, position, normals and height, baked into a
low-poly mesh's UV layout from a high-poly mesh (or from the low mesh itself) by ray casting in
the native core, without Cycles.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any, cast

import _agent
import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix

from .._images import data_image
from .._numbers import finite, shown, whole
from .._outline import outline_off
from .._result import returns
from ._png import write_png

__all__ = ("MESH_MAPS", "bake_mesh_maps", "texel_samples")

MESH_MAPS: tuple[str, ...] = (
    "AO", "THICKNESS", "CURVATURE", "POSITION", "WORLD_NORMAL", "TANGENT_NORMAL", "HEIGHT",
)
_GREY = frozenset(("AO", "THICKNESS", "CURVATURE", "HEIGHT", "MISSED"))
_MAX_SIZE = 16384
_SAMPLED_ROWS = 128  # how many rows of texels texel_samples works out at once
_MAX_SAMPLES = 4096

Array = npt.NDArray[np.float64]


def _mesh_object(obj: bpy.types.Object, arg: str) -> None:
    if not isinstance(obj.data, bpy.types.Mesh):
        raise TypeError(f"{arg} {obj.name!r} is not a mesh object (type {obj.type})")


def _check_maps(maps: Sequence[str]) -> tuple[str, ...]:
    if isinstance(maps, str):
        raise TypeError(f"maps must be a sequence of map names, not the string {maps!r}")
    names = tuple(maps)
    if not names:
        raise ValueError("maps is empty")
    for name in names:
        if name not in MESH_MAPS:
            raise ValueError(f"unknown map {name!r} (maps: {', '.join(MESH_MAPS)})")
    if len(set(names)) != len(names):
        raise ValueError(f"maps lists a map twice: {names}")
    return names


def distance_arg(value: float | str, arg: str) -> float | None:
    """None for "AUTO", else the value, checked."""
    if isinstance(value, str):
        if value != "AUTO":
            raise ValueError(f"{arg} must be a distance or 'AUTO', not {value!r}")
        return None
    if not (finite(value) and value >= 0.0):
        raise ValueError(f"{arg} must be finite and not negative, not {shown(value)}")
    return float(value)


def evaluated_mesh(obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph,
               cleanup: ExitStack) -> tuple[bpy.types.Mesh, Matrix]:
    """
    The object's mesh with modifiers applied, and its world matrix, as the scene shows them;
    without an ``agent.toon`` outline shell (a flipped copy on the same UVs), hidden until
    ``cleanup`` closes.

    :raises ValueError: If the object is not in the depsgraph (disabled in viewports, or in an
        excluded collection) and has modifiers or shape keys, which would then not apply.
    """
    if outline_off(obj, cleanup):
        depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    data = obj.data
    if not evaluated.is_evaluated and (len(obj.modifiers) > 0 or (
            isinstance(data, bpy.types.Mesh) and data.shape_keys is not None)):
        raise ValueError(
            f"{obj.name!r} is not in the evaluated scene (not linked to it, disabled in viewports, or in an "
            "excluded collection), so its modifiers and shape keys would not apply: enable it (hide it "
            "with hide_set(True), the eye icon, instead)")
    mesh = evaluated.to_mesh()
    if mesh is None:
        raise ValueError(f"{obj.name!r} has no mesh")
    cleanup.callback(evaluated.to_mesh_clear)
    return mesh, evaluated.matrix_world.copy()


def world_positions(mesh: bpy.types.Mesh, matrix: Matrix) -> Array:
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    m = np.array(matrix)
    return co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]


def _farthest(points: Array, surface: bpy.types.Mesh | Sequence[bpy.types.Mesh],
              matrix: Matrix | Sequence[Matrix]) -> float:
    """The largest distance from one of ``points`` (world) to the surface (native, in parallel)."""
    distances = _agent.surface_distances(np.ascontiguousarray(points, dtype=np.float32).reshape(-1), surface,
                                         matrix=matrix)
    return float(np.frombuffer(distances, dtype=np.float32).max(initial=0.0))


def auto_cage(low: bpy.types.Mesh, low_matrix: Matrix, highs: Sequence[tuple[bpy.types.Mesh, Matrix]]) -> float:
    """
    1.25 x the larger one-sided distance between the surfaces (low vertices to the high surface
    and high vertices to the low surface), so the cage clears both detail that rises above the
    low surface between its vertices and low vertices that stand off the high one; at least a
    thousandth of the low mesh's size. ``highs``: the high meshes with their object-to-world
    matrices, taken as one surface.
    """
    low_co = world_positions(low, low_matrix)
    gap = _farthest(low_co, [mesh for mesh, _ in highs], [matrix for _, matrix in highs])
    for mesh, matrix in highs:
        gap = max(gap, _farthest(world_positions(mesh, matrix), low, low_matrix))
    size = float(np.linalg.norm(low_co.max(axis=0) - low_co.min(axis=0)))
    return max(1.25 * gap, 1e-3 * size, 1e-6)


def triangulated_copy(mesh: bpy.types.Mesh, cleanup: ExitStack) -> bpy.types.Mesh:
    """A copy with faces of more than four corners triangulated (tangents need tris and quads)."""
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
        copy = bpy.data.meshes.new("agent_mesh_maps_low")
        cleanup.callback(bpy.data.meshes.remove, copy)
        bm.to_mesh(copy)
    finally:
        bm.free()
    return copy


def corner_tangents(mesh: bpy.types.Mesh, uv_map: str) -> npt.NDArray[np.float32]:
    """Object-space MikkTSpace tangents and bitangent signs, 4 floats per corner."""
    mesh.calc_tangents(uvmap=uv_map)
    try:
        count = len(mesh.loops)
        tangent = np.zeros(count * 3, dtype=np.float32)
        sign = np.zeros(count, dtype=np.float32)
        mesh.loops.foreach_get("tangent", tangent)
        mesh.loops.foreach_get("bitangent_sign", sign)
    finally:
        mesh.free_tangents()
    return np.hstack((tangent.reshape(-1, 3), sign[:, None])).astype(np.float32)


def store_map(map_name: str, pixels: npt.NDArray[np.float32], image_name: str, info: dict[str, object],
              bounds: tuple[Array, Array], out_dir: str | None) -> bpy.types.Image:
    """
    Make the image for one baked map: ``pixels`` (H x W x 4, alpha the coverage) as the native
    bake gives them, HEIGHT scaled into 0..1 by its largest height and POSITION's ``bounds``
    (world min and max) recorded; alpha set to 1. ``info`` gains ``coverage`` and, for those two
    maps, how to decode them, and goes into the image's ``agent_mesh_map`` property. With
    ``out_dir``, the map is also written there as a 16-bit PNG and the image loads from it.
    """
    size_y, size_x = pixels.shape[:2]
    covered = pixels[..., 3] > 0.0
    info["coverage"] = float(covered.mean())
    if map_name == "HEIGHT":
        largest = float(np.abs(pixels[covered, 0]).max()) if covered.any() else 0.0
        span = largest if largest > 0.0 else 1.0
        pixels[..., :3] = 0.5 + pixels[..., :3] / (2.0 * span)
        info["range"] = span
    elif map_name == "POSITION":
        info["bounds"] = [bounds[0].tolist(), bounds[1].tolist()]
    pixels[..., 3] = 1.0
    image = data_image(image_name, size_x, size_y)
    # foreach_set takes any buffer (the fast path); the stub only lists Sequence.
    image.pixels.foreach_set(pixels.reshape(-1))  # pyright: ignore[reportArgumentType]
    image.update()
    if out_dir is not None:
        channels = pixels[..., :1] if map_name in _GREY else pixels[..., :3]
        # Object names may hold "/" or "..": keep the file inside out_dir.
        path = write_png(Path(bpy.path.abspath(out_dir)) / f"{bpy.path.clean_name(image.name)}.png", channels,
                         bit_depth=16)
        image.source = 'FILE'
        image.filepath = str(path)  # frees the buffer: it loads from the file
    image["agent_mesh_map"] = info
    return image


@returns(dynamic=True)
def bake_mesh_maps(
    low_obj: bpy.types.Object,
    *,
    high_obj: bpy.types.Object | None = None,
    size: int = 2048,
    maps: Sequence[str] = ("AO", "CURVATURE", "THICKNESS", "POSITION", "WORLD_NORMAL"),
    uv_map: str | None = None,
    samples: int = 64,
    cage_extrusion: float | str = "AUTO",
    max_distance: float | str = "AUTO",
    ao_distance: float = 0.0,
    padding: int = 8,
    name: str | None = None,
    out_dir: str | None = None,
) -> dict[str, bpy.types.Image]:
    """
    Bake mesh maps into ``low_obj``'s UV layout: for each texel, the point of ``high_obj`` that a
    ray from the cage (the low surface pushed out along its normals by ``cage_extrusion``) meets
    going back along the normal, or the low surface itself when ``high_obj`` is None. Both
    objects are taken as the scene shows them, modifiers applied, in world space. Where UV
    islands overlap (stacked copies, mirrored halves) all the texels go to one of them: one that
    is not mirrored, then the one with the first face.

    Maps (texel values; one-value maps are grey):

    - ``AO``: the share of cosine-weighted rays from the surface that meet nothing within
      ``ao_distance`` (1 open, 0 enclosed).
    - ``THICKNESS``: how far rays into the surface travel before leaving it, as a share of
      ``ao_distance`` (1 thick or open behind, low in thin parts): for subsurface and
      translucency masks.
    - ``CURVATURE``: 0.5 flat, above convex (edges), below concave (creases); 1.0 and 0.0 at
      90 degrees or more. Per-vertex mean dihedral angle, so it needs vertices at the features.
    - ``POSITION``: the point within the measured mesh's world bounding box, 0..1 per axis
      (``bounds`` in the image's ``agent_mesh_map`` property).
    - ``WORLD_NORMAL``: the measured normal in world space, ``0.5 * n + 0.5``.
    - ``TANGENT_NORMAL``: the measured normal in the low mesh's tangent space, OpenGL (+Y green),
      as Blender's own normal bake gives it.
    - ``HEIGHT``: the measured point's height over the low surface along its normal: 0.5 on
      it, 0 and 1 at minus and plus ``range`` (the largest height, in the image's
      ``agent_mesh_map`` property, in world units).

    :param size: Image width and height in pixels.
    :param maps: Which maps, from ``MESH_MAPS``.
    :param uv_map: The low mesh's UV map (default: its active one).
    :param samples: Rays per texel for AO and for thickness.
    :param cage_extrusion: How far out rays start, in world units. ``"AUTO"``: 1.25 x the
        farthest either surface gets from the other (vertex to surface), so rays start outside
        all of the high detail. Ignored without ``high_obj``.
    :param max_distance: How far rays from the cage look (0: no limit). ``"AUTO"``: twice the
        extrusion, so rays reach as far inside the low surface as the cage is outside it.
    :param ao_distance: How far AO and thickness rays look, in world units (0: the measured
        mesh's bounding-box diagonal). For characters, about the size of the details that
        should shade each other.
    :param padding: Pixels past the UV islands' edges that take their nearest texel's value.
    :param name: Images are named ``<name>_<map>`` in lower case (default: ``low_obj``'s name),
        replacing images of those names.
    :param out_dir: If given, each map is also written there as ``<image name>.png`` (the name
        cleaned by ``bpy.path.clean_name``: letters, digits and ``_`` only), 16 bits per channel,
        and its image then loads from that file (otherwise images live only in memory; pack or
        save them to keep them).
    :return: Map name to its image (float, Non-Color, alpha 1), in the order of ``maps``. Each
        image's ``agent_mesh_map`` property records the settings, ``coverage`` (the share of
        texels that got a sample: lower than the UV layout's own coverage when rays missed the
        high mesh) and, for HEIGHT and POSITION, how to decode the values.
    :raises TypeError: For objects that are not meshes, or ``maps`` given as one string.
    :raises ValueError: For an unknown or repeated map, a size, sample count or distance out of
        range, ``high_obj`` the same as ``low_obj``, a mesh without faces, or a missing UV map.
    """
    _mesh_object(low_obj, "low_obj")
    if high_obj is not None:
        _mesh_object(high_obj, "high_obj")
        if high_obj == low_obj:
            raise ValueError("high_obj is low_obj: leave high_obj None to measure the low mesh itself")
    names = _check_maps(maps)
    if not 1 <= size <= _MAX_SIZE:
        raise ValueError(f"size must be between 1 and {_MAX_SIZE}, not {size}")
    if not 1 <= samples <= _MAX_SAMPLES:
        raise ValueError(f"samples must be between 1 and {_MAX_SAMPLES}, not {samples}")
    if padding < 0:
        raise ValueError(f"padding must not be negative, not {padding}")
    cage = distance_arg(cage_extrusion, "cage_extrusion")
    reach = distance_arg(max_distance, "max_distance")
    if not (finite(ao_distance) and ao_distance >= 0.0):
        raise ValueError(f"ao_distance must be finite and not negative, not {shown(ao_distance)}")
    prefix = low_obj.name if name is None else name

    with ExitStack() as cleanup:
        # Not every data API call tags its change (removing a UV map does not): re-evaluate.
        for obj in (low_obj, high_obj):
            if obj is not None:
                obj.update_tag(refresh={'DATA'})
        depsgraph = bpy.context.evaluated_depsgraph_get()
        low, low_matrix = evaluated_mesh(low_obj, depsgraph, cleanup)
        if len(low.polygons) == 0:
            raise ValueError(f"{low_obj.name!r} has no faces")
        if uv_map is None:
            active = low.uv_layers.active
            if active is None:
                raise ValueError(f"{low_obj.name!r} has no UV map")
            uv_map = active.name
        elif low.uv_layers.get(uv_map) is None:
            layers = ", ".join(layer.name for layer in low.uv_layers) or "none"
            raise ValueError(f"{low_obj.name!r} has no UV map {uv_map!r} (UV maps: {layers})")
        tangents = None
        if "TANGENT_NORMAL" in names:
            corners = np.zeros(len(low.polygons), dtype=np.int32)
            low.polygons.foreach_get("loop_total", corners)
            if corners.max() > 4:
                low = triangulated_copy(low, cleanup)
            tangents = corner_tangents(low, uv_map)

        low_co = world_positions(low, low_matrix)
        measured_co = low_co
        high = high_matrix = None
        if high_obj is None:
            cage = reach = 0.0
        else:
            high, high_matrix = evaluated_mesh(high_obj, depsgraph, cleanup)
            if len(high.polygons) == 0:
                raise ValueError(f"{high_obj.name!r} has no faces")
            measured_co = world_positions(high, high_matrix)
            if cage is None:
                cage = auto_cage(low, low_matrix, [(high, high_matrix)])
            if reach is None:
                reach = 2.0 * cage

        result = _agent.bake_mesh_maps(
            low, uv_map, size, size, names, low_matrix=low_matrix, high=high, high_matrix=high_matrix,
            cage_extrusion=cage, max_distance=reach, ao_distance=ao_distance, samples=samples,
            tangents=tangents, padding=padding)

    images: dict[str, bpy.types.Image] = {}
    for map_name in names:
        pixels = np.frombuffer(result[map_name], dtype=np.float32).reshape(size, size, 4).copy()
        info: dict[str, object] = {
            "map": map_name, "low": low_obj.name, "high": "" if high_obj is None else high_obj.name,
            "uv_map": uv_map, "size": size, "samples": samples, "cage_extrusion": cage,
            "max_distance": reach, "ao_distance": ao_distance,
        }
        bounds = (measured_co.min(axis=0), measured_co.max(axis=0))
        images[map_name] = store_map(map_name, pixels, f"{prefix}_{map_name.lower()}", info, bounds, out_dir)
    return images


@returns("position", "normal", "mask")
def texel_samples(obj: bpy.types.Object, *, size: int, uv_map: str | None = None) -> dict[str, npt.NDArray[Any]]:
    """
    Where each texel of ``obj``'s UV layout lies on its surface, for work done per texel (ray
    tests, masks): the world-space point at each texel's centre and the interpolated normal
    there, as the scene shows the object (modifiers applied). Nothing is made: no image, no data.

    :param size: The layout's width and height in texels, 1 to 16384.
    :param uv_map: The UV map (default: the active one).
    :return: ``position`` (size, size, 3), the points in world space; ``normal`` (size, size, 3),
        unit normals in world space; ``mask`` (size, size), True where a UV triangle covers the
        texel (position and normal are 0 elsewhere). Rows bottom first, as images store them.
    :raises TypeError: If ``obj`` is not a mesh object, or for ``size`` or ``uv_map`` of the wrong
        type.
    :raises ValueError: For a size out of range, a mesh without faces, or a missing UV map
        (naming ``uv_map``).
    """
    _mesh_object(obj, "obj")
    texels = whole(size, "size", low=1, high=_MAX_SIZE)
    if uv_map is not None:
        if not isinstance(cast(object, uv_map), str):
            raise TypeError(f"uv_map must be a UV map's name or None, not {shown(uv_map)}")
        if not uv_map:
            raise ValueError("uv_map must not be empty")
    with ExitStack() as cleanup:
        obj.update_tag(refresh={'DATA'})
        mesh, matrix = evaluated_mesh(obj, bpy.context.evaluated_depsgraph_get(), cleanup)
        if len(mesh.polygons) == 0:
            raise ValueError(f"{obj.name!r} has no faces")
        if uv_map is None:
            active = mesh.uv_layers.active
            if active is None:
                raise ValueError(f"uv_map: {obj.name!r} has no UV map")
            uv_map = active.name
        elif mesh.uv_layers.get(uv_map) is None:
            layers = ", ".join(layer.name for layer in mesh.uv_layers) or "none"
            raise ValueError(f"uv_map: {obj.name!r} has no UV map {uv_map!r} (UV maps: {layers})")
        result = _agent.bake_mesh_maps(mesh, uv_map, texels, texels, ("POSITION", "WORLD_NORMAL"), low_matrix=matrix,
                                       padding=0)
        co = world_positions(mesh, matrix)
    # POSITION is the point within the world bounding box of the vertices, 0..1 per axis.
    low, high = co.min(axis=0), co.max(axis=0)
    encoded = np.frombuffer(result.pop("POSITION"), dtype=np.float32).reshape(texels, texels, 4)
    mask = encoded[..., 3] > 0.0
    position = np.empty((texels, texels, 3))
    parts = [np.s_[start:start + _SAMPLED_ROWS] for start in range(0, texels, _SAMPLED_ROWS)]  # some rows at a time, for memory
    for rows in parts:
        np.multiply(encoded[rows][..., :3], high - low, out=position[rows])
        position[rows] += low
        position[rows][~mask[rows]] = 0.0
    del encoded  # its 16 bytes a texel are not needed while the normals are made
    encoded = np.frombuffer(result.pop("WORLD_NORMAL"), dtype=np.float32).reshape(texels, texels, 4)
    normal = np.empty((texels, texels, 3))
    for rows in parts:
        way = normal[rows]
        way[...] = encoded[rows][..., :3] * np.float32(2.0) - np.float32(1.0)
        way /= np.maximum(np.sqrt(np.einsum("ijk,ijk->ij", way, way)), 1e-12)[..., None]
        way[~mask[rows]] = 0.0
    return {"position": position, "normal": normal, "mask": mask}
