# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The bpy stubs leave many collection members untyped (foreach_get buffers, material slots).
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
HLOD proxies: one closed, low mesh with one baked texture standing in for a cluster of objects
seen from far away (Unreal's HLOD layers, Unity's and Godot's far LODs).
"""

from __future__ import annotations

import importlib
import math
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import number, shown, whole
from ..checkpoint import RolledBack, transaction
from ..parts import assign, has_parts, labels, transfer
from ..uv import unwrap
from .lod import triangle_count

__all__ = (
    "HLOD_RECORD",
    "merge_proxy",
)

#: The record a proxy keeps: {"sources", "ratio", "triangles", "source_triangles"}.
HLOD_RECORD = "agent_hlod"
#: The voxel remesh makes about this many times the proxy's triangles, for the decimation to
#: choose which to keep.
_HEADROOM = 8.0
#: The most triangles the voxel remesh may make (it bounds the voxel size from below).
_MOST_REMESH = 2_000_000
#: The least voxels the remesh puts across the thinnest object's smallest extent, so a thin piece
#: (a 25 cm kit wall) keeps its shape however few triangles the budget allows.
_ACROSS = 4.0
#: Extents under this share of the cluster's largest are a flat piece's float noise, not a
#: thickness the voxels must resolve (the flat piece drops out of the remesh as an open sheet does).
_FLAT = 1e-3
#: Decimations tried to come within ``_CLOSE`` of the triangle budget.
_TRIES = 6
_CLOSE = 0.02
_MOST_BAKE = 8192
_TEMP = "_agent_hlod_temp"


def _texture_module() -> Any:
    """``agent.ingest.texture``, imported when used: ``agent.ingest`` imports ``agent.rig``, which
    imports ``agent.toon``, which imports this package."""
    return importlib.import_module("..ingest.texture", __package__)


def _sources(objects: object) -> list[bpy.types.Object]:
    if isinstance(objects, str | bytes | bpy.types.Object) or not isinstance(objects, Sequence):
        raise TypeError(f"objects must be a list of mesh objects, not {shown(objects)}")
    found: list[bpy.types.Object] = []
    for obj in objects:
        if not isinstance(obj, bpy.types.Object) or not isinstance(obj.data, bpy.types.Mesh):
            kind = obj.type if isinstance(obj, bpy.types.Object) else type(obj).__name__
            label = repr(obj.name) if isinstance(obj, bpy.types.Object) else shown(obj)
            raise TypeError(f"objects must be mesh objects: {label} is {kind}")
        if obj.data.is_editmode:
            raise ValueError(f"{obj.name!r} is in Edit Mode: switch to Object Mode first")
        if obj not in found:
            found.append(obj)
    if not found:
        raise ValueError("objects is empty: give the objects the proxy stands in for")
    return found


def _world_mesh(obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph) -> bpy.types.Mesh:
    """``obj``'s evaluated mesh (modifiers and shape keys applied) in world space."""
    evaluated = obj.evaluated_get(depsgraph)
    mesh = bpy.data.meshes.new_from_object(evaluated, preserve_all_data_layers=True, depsgraph=depsgraph)
    mesh.transform(evaluated.matrix_world)
    if evaluated.matrix_world.determinant() < 0.0:
        mesh.flip_normals()
    return mesh


def _array(collection: Any, attribute: str, count: int, dtype: npt.DTypeLike) -> np.ndarray:
    values = np.zeros(count, dtype=dtype)
    collection.foreach_get(attribute, values)
    return values


def _joined(objects: Sequence[bpy.types.Object], depsgraph: bpy.types.Depsgraph, made: list[bpy.types.ID]
            ) -> tuple[bpy.types.Mesh, list[str | None]]:
    """
    One world-space mesh of the objects, for baking from: their material slots one after another,
    each object's active UV map in the active map (so a material without a UV Map node reads the
    UVs it reads on its own object), and their other UV maps by name. With it, each of its faces'
    part name (``agent.parts``; None for none).
    """
    names: list[str | None] = []
    co: list[np.ndarray] = []
    corner_verts: list[np.ndarray] = []
    sizes: list[np.ndarray] = []
    material_index: list[np.ndarray] = []
    materials: list[bpy.types.Material | None] = []
    active: list[np.ndarray] = []
    named: dict[str, list[tuple[int, np.ndarray]]] = {}
    corners = vertices = 0
    for obj in objects:
        mesh = _world_mesh(obj, depsgraph)
        made.append(mesh)
        verts, loops, faces = len(mesh.vertices), len(mesh.loops), len(mesh.polygons)
        # Not strict: a modifier (a Boolean) brings in another mesh's faces with that mesh's ids.
        names += labels(obj, mesh=mesh, strict=False) if has_parts(obj) else [None] * faces
        co.append(_array(mesh.vertices, "co", verts * 3, np.float32))
        corner_verts.append(_array(mesh.loops, "vertex_index", loops, np.int32) + vertices)
        sizes.append(_array(mesh.polygons, "loop_total", faces, np.int32))
        slots = [slot.material for slot in obj.material_slots] or [None]
        index = np.clip(_array(mesh.polygons, "material_index", faces, np.int32), 0, len(slots) - 1)
        material_index.append(index + len(materials))
        materials.extend(slots)
        layer = mesh.uv_layers.active
        active.append(_array(layer.uv, "vector", loops * 2, np.float32) if layer is not None
                      else np.zeros(loops * 2, dtype=np.float32))
        for each in mesh.uv_layers:
            named.setdefault(each.name, []).append((corners, _array(each.uv, "vector", loops * 2, np.float32)))
        corners += loops
        vertices += verts
    joined = bpy.data.meshes.new(_TEMP)
    made.append(joined)
    joined.vertices.add(vertices)
    joined.vertices.foreach_set("co", np.concatenate(co))
    joined.loops.add(corners)
    joined.loops.foreach_set("vertex_index", np.concatenate(corner_verts))
    counts = np.concatenate(sizes)
    joined.polygons.add(len(counts))
    joined.polygons.foreach_set("loop_start", (np.cumsum(counts) - counts).astype(np.int32))
    joined.polygons.foreach_set("material_index", np.concatenate(material_index))
    for material in materials:
        joined.materials.append(material)
    for name, values in (("_agent_active", [(0, np.concatenate(active))]), *named.items()):
        layer = joined.uv_layers.new(name=name, do_init=False)
        if layer is None:  # past the UV maps a mesh holds: those left out read the active map
            continue
        full = np.zeros(corners * 2, dtype=np.float32)
        for start, part in values:
            full[start * 2:start * 2 + len(part)] = part
        layer.uv.foreach_set("vector", full)
    joined.uv_layers.active_index = 0
    joined.update(calc_edges=True)
    return joined, names


def _area(mesh: bpy.types.Mesh) -> float:
    return float(_array(mesh.polygons, "area", len(mesh.polygons), np.float64).sum())


def _modified(mesh: bpy.types.Mesh, kind: Literal['REMESH', 'DECIMATE'], settings: dict[str, Any]) -> bpy.types.Mesh:
    """A new mesh: ``mesh`` through one modifier of ``kind`` with ``settings``."""
    temp = bpy.data.objects.new(_TEMP, mesh)
    scene = bpy.context.scene
    assert scene is not None
    scene.collection.objects.link(temp)
    try:
        modifier = temp.modifiers.new(kind.lower(), kind)
        for key, value in settings.items():
            setattr(modifier, key, value)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        depsgraph.update()
        return bpy.data.meshes.new_from_object(temp.evaluated_get(depsgraph), depsgraph=depsgraph)
    finally:
        bpy.data.objects.remove(temp)


def _remeshed(source: bpy.types.Mesh, budget: int, thinnest: float) -> bpy.types.Mesh:
    """``source`` voxel-remeshed (closed, its parts joined into one surface) fine enough to leave
    the decimation ``_HEADROOM`` times ``budget`` triangles to choose from, and ``_ACROSS`` voxels
    across ``thinnest`` (the smallest extent of any object in it)."""
    area = _area(source)
    size = math.sqrt(2.0 * area / (_HEADROOM * budget)) if area > 0.0 else 0.0
    size = min(size, thinnest / _ACROSS)
    size = max(size, math.sqrt(2.0 * area / _MOST_REMESH), 1e-4)
    return _modified(source, 'REMESH', {"mode": 'VOXEL', "voxel_size": size, "adaptivity": 0.0,
                                        "use_smooth_shade": False})


def _decimated(mesh: bpy.types.Mesh, budget: int) -> bpy.types.Mesh:
    """``mesh`` collapse-decimated to about ``budget`` triangles (within ``_CLOSE`` when it can)."""
    have = triangle_count(mesh)
    if have <= budget:
        copy = mesh.copy()
        assert copy is not None
        return copy
    ratio = budget / have
    best: bpy.types.Mesh | None = None
    for _ in range(_TRIES):
        reduced = _modified(mesh, 'DECIMATE', {"decimate_type": 'COLLAPSE', "ratio": min(ratio, 1.0)})
        count = triangle_count(reduced)
        if best is None or abs(count - budget) < abs(triangle_count(best) - budget):
            if best is not None:
                bpy.data.meshes.remove(best)
            best = reduced
        else:
            bpy.data.meshes.remove(reduced)
        if abs(count - budget) <= _CLOSE * budget or count == 0:
            break
        ratio *= budget / count
    assert best is not None
    return best


def _collections(obj: bpy.types.Object) -> list[bpy.types.Collection]:
    scene = bpy.context.scene
    assert scene is not None
    return list(obj.users_collection) or [scene.collection]


def _publish(image: bpy.types.Image, baked: Path, out_dir: Path | None) -> None:
    """Keep the baked image: moved into ``out_dir`` (replacing a file of its name), or, without
    one, packed into the blend file."""
    if out_dir is None:
        image.pack()
        image.filepath_raw = f"//{baked.name}"
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / baked.name
    _ = shutil.move(str(baked), str(final))
    image.filepath = str(final)
    image.reload()


def merge_proxy(objects: Sequence[bpy.types.Object], *, ratio: float = 0.1, bake_size: int = 1024,
                name: str = "HLOD", out_dir: str | None = None) -> bpy.types.Object:
    """
    One proxy mesh for a cluster of objects: world-space copies of their evaluated meshes joined,
    voxel-remeshed into one closed surface (overlapping parts merge, insides drop), then
    collapse-decimated to ``ratio`` of the objects' triangles (within 5 %), unwrapped
    (``uv.unwrap``) and given one material showing their base colours baked into its UVs
    (``agent.ingest.texture.transfer``). The objects are left as they are; the proxy goes into the first
    one's collections and records ``agent_hlod`` ({"sources": names, "ratio", "triangles",
    "source_triangles"}). Its object and mesh are named ``name`` the Blender way (``HLOD.001``
    when taken). The voxels are at most a quarter of the thinnest object's smallest extent, so thin
    pieces keep their shape (an extent under a thousandth of the cluster's largest counts as flat).
    The objects should be closed: an open sheet or a flat piece drops out. When the objects have
    parts (``agent.parts``), each proxy face takes the part of the nearest source face.

    :param objects: The mesh objects it stands in for.
    :param ratio: Its triangles as a share of theirs, over 0 to 1.
    :param bake_size: Its texture's width and height in pixels, 8 to 8192.
    :param out_dir: Folder the texture is written to (``<name>_base_color.png``, replacing a file
        of that name); without one it is packed into the blend file.
    :return: The proxy object.
    A call that raises leaves the file (and ``out_dir``) as it was.

    :raises TypeError: For objects that are not a list of mesh objects, or options of the wrong type.
    :raises ValueError: For no objects, an object in Edit Mode, options out of range, or objects
        the voxel remesh leaves nothing of.
    """
    sources = _sources(objects)
    share = number(ratio, "ratio", low=0.0, high=1.0, above=True)
    size = whole(bake_size, "bake_size", low=8, high=_MOST_BAKE)
    if not isinstance(cast(object, name), str) or not name:
        raise ValueError(f"name must be a name, not {shown(name)}")
    if out_dir is not None and (not isinstance(cast(object, out_dir), str | Path) or not str(out_dir)):
        raise ValueError(f"out_dir must be a folder path, not {shown(out_dir)}")
    folder = None if out_dir is None else Path(bpy.path.abspath(str(out_dir)))
    staging = Path(tempfile.mkdtemp(prefix="agent_hlod_"))
    try:
        with transaction():
            proxy, image = _build(sources, share, size, name, staging)
            _publish(image, staging / _texture_module().base_color_file(proxy.name), folder)
    except RolledBack as rolled:
        raise rolled.original from None
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return proxy


def _build(sources: list[bpy.types.Object], share: float, size: int, name: str, staging: Path
           ) -> tuple[bpy.types.Object, bpy.types.Image]:
    """``merge_proxy`` after its arguments are checked: the proxy and its texture, baked into
    ``staging``."""
    made: list[bpy.types.ID] = []
    temp: bpy.types.Object | None = None
    try:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        source, names = _joined(sources, depsgraph, made)
        have = triangle_count(source)
        budget = max(4, round(share * have))
        extents = [d for obj in sources for d in obj.evaluated_get(depsgraph).dimensions]
        largest = max(extents, default=0.0)
        thick = [d for d in extents if d > _FLAT * largest]
        remeshed = _remeshed(source, budget, min(thick, default=math.inf))
        made.append(remeshed)
        if not len(remeshed.polygons):
            raise ValueError(f"the voxel remesh of {', '.join(repr(o.name) for o in sources)} left nothing: "
                             f"give closed meshes")
        mesh = _decimated(remeshed, budget)
        mesh.name = name
        proxy = bpy.data.objects.new(name, mesh)
        for collection in _collections(sources[0]):
            collection.objects.link(proxy)
        _ = unwrap(proxy, texture_size=size, margin_px=max(2, size // 256))
        temp = bpy.data.objects.new(_TEMP, source)
        scene = bpy.context.scene
        assert scene is not None
        scene.collection.objects.link(temp)
        if any(names):  # the proxy's faces take the parts of the sources' nearest faces
            _ = assign(temp, names)
            _ = transfer(temp, proxy)
        baked = _texture_module().transfer(temp, proxy, size=size, out_dir=str(staging))
        proxy[HLOD_RECORD] = {"sources": [obj.name for obj in sources], "ratio": share,
                              "triangles": triangle_count(mesh), "source_triangles": have}
        return proxy, cast(bpy.types.Image, baked["image"])
    finally:
        if temp is not None:
            bpy.data.objects.remove(temp)
        for block in reversed(made):
            if isinstance(block, bpy.types.Mesh) and block.users == 0:
                bpy.data.meshes.remove(block)
