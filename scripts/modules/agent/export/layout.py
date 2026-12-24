# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Placement export: where a level's instances of each asset go, in an engine's axes and units,
grouped into grid cells, as a JSON file (``AGENT_LAYOUT``) and, for Unreal, a script that places
them as Hierarchical Instanced Static Mesh components.
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import number, shown
from .._result import returns
from .._staged import move_in
from ._records import armature_of, record
from ._unreal import layout_script
from .checks import TARGETS
from .engines import EXPORT_SETTINGS, to_engine

__all__ = (
    "LAYOUT_FORMAT",
    "export_layout",
)

#: The ``format`` of the files ``export_layout`` writes.
LAYOUT_FORMAT = "AGENT_LAYOUT"
#: Records marking an object as part of an asset (a collision hull, a socket), not a placement.
_HELPERS = ("agent_collision", "agent_socket")
#: Records marking an object as a stand-in for others (``hlod.HLOD_RECORD``,
#: ``impostor.IMPOSTOR_RECORD``): drawn far off in their place, not placed beside them.
_STAND_INS = ("agent_hlod", "agent_impostor")

Floats = npt.NDArray[np.float64]


def _gather(objects: object) -> list[bpy.types.Object]:
    if isinstance(objects, bpy.types.Collection):
        return sorted(objects.all_objects, key=lambda obj: obj.name)
    if isinstance(objects, bpy.types.Object):
        return [objects]
    if isinstance(objects, str | bytes) or not isinstance(objects, Sequence):
        raise TypeError(f"objects must be a collection or a list of objects, not {shown(objects)}")
    found: dict[str, bpy.types.Object] = {}
    for obj in objects:
        if not isinstance(obj, bpy.types.Object):
            raise TypeError(f"objects must be objects, not {shown(obj)}")
        found[obj.name] = obj
    return [found[name] for name in sorted(found)]


def _own_mesh(obj: bpy.types.Object) -> bool:
    """Whether ``obj`` is a mesh of its own, not a LOD level, collision hull or socket (which
    ``export_asset`` exports with the mesh they belong to), nor an HLOD proxy or impostor card
    (which stands in for meshes placed already)."""
    if obj.type != 'MESH' or obj.data is None or any(record(obj, key) is not None for key in (*_HELPERS, *_STAND_INS)):
        return False
    lod = record(obj, "agent_lod")
    return lod is None or int(lod.get("level", 0)) == 0


def _asset(obj: bpy.types.Object) -> str | None:
    """What ``obj`` places: the collection it instances, else its mesh; None for anything else
    (cameras, lights, empties, LOD levels, collision hulls, sockets, stand-ins) and for a mesh an
    armature deforms (``export_asset`` makes it a skeletal asset, which an instanced component
    cannot hold)."""
    if obj.instance_type == 'COLLECTION' and obj.instance_collection is not None:
        return obj.instance_collection.name
    if not _own_mesh(obj) or armature_of(obj) is not None:
        return None
    assert obj.data is not None
    return obj.data.name


def _placed(obj: bpy.types.Object) -> Floats:
    """Where ``obj`` puts its asset, as a 4 x 4 world matrix: its own, or for a collection instance,
    its own after the collection's instance offset (Blender draws the collection's objects moved
    back by it, and the asset's own export keeps them where they stand)."""
    world = np.array(obj.matrix_world, dtype=np.float64)
    if obj.instance_type == 'COLLECTION' and obj.instance_collection is not None:
        offset = np.identity(4)
        offset[:3, 3] = -np.array(obj.instance_collection.instance_offset, dtype=np.float64)
        world = world @ offset
    return world


def _default_name(obj: bpy.types.Object) -> str:
    """The name ``export_asset`` gives by default to an export of what ``obj`` places: for a mesh,
    ``obj`` itself; for a collection instance, the collection's objects (its first mesh object)."""
    raw = obj.name
    if obj.instance_type == 'COLLECTION' and obj.instance_collection is not None:
        meshes = [o for o in obj.instance_collection.all_objects if _own_mesh(o)]
        raw = meshes[0].name if meshes else obj.instance_collection.name
    for prefix in ("SM_", "SK_"):
        raw = raw.removeprefix(prefix)
    return bpy.path.clean_name(raw)


def _export_names(names: object, owners: Mapping[str, bpy.types.Object]) -> dict[str, str]:
    """Each asset's export name: ``names``' if given, else ``_default_name`` of its first placing
    object (by name)."""
    if names is None:
        names = {}
    if not isinstance(names, Mapping):
        raise TypeError(f"names must map assets to the names they were exported under, not {shown(names)}")
    given = cast(Mapping[object, object], names)
    out: dict[str, str] = {}
    for asset, export_name in given.items():
        if not isinstance(asset, str) or asset not in owners:
            raise ValueError(f"names gives {shown(asset)}, which the layout does not place (its assets: "
                             f"{', '.join(sorted(owners))})")
        if not isinstance(export_name, str) or not export_name.strip() or not bpy.path.clean_name(
                export_name).strip("_"):
            raise ValueError(f"names[{asset!r}] must be the name {asset!r} was exported under, not {shown(export_name)}")
        out[asset] = bpy.path.clean_name(export_name)
    return {asset: out.get(asset) or _default_name(owner) for asset, owner in sorted(owners.items())}


def _quaternion(rotation: Floats) -> list[float]:
    """The unit quaternion (x, y, z, w) of a rotation matrix (column vectors), w >= 0."""
    m = rotation
    trace = float(np.trace(m))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        q = ((m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s)
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = (0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s)
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = ((m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s)
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = ((m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s)
    values = np.array(q, dtype=np.float64)
    values /= np.linalg.norm(values)
    if values[3] < 0.0:
        values = -values
    return [float(v) for v in values]


def _transform(world: Floats, target: str) -> dict[str, list[float]]:
    """The world matrix ``world`` in ``target``'s axes and units: location, rotation (x, y, z, w)
    and scale. A mirroring transform keeps a proper rotation with every scale negated."""
    engine = to_engine(target)
    axes = engine / float(EXPORT_SETTINGS[target]["per_meter"])
    linear = axes @ world[:3, :3] @ axes.T
    scale = np.linalg.norm(linear, axis=0)
    scale[scale == 0.0] = 1.0
    rotation = linear / scale
    if np.linalg.det(rotation) < 0.0:
        rotation, scale = -rotation, -scale
    return {"location": (engine @ world[:3, 3]).tolist(), "rotation": _quaternion(rotation),
            "scale": [float(s) for s in scale]}


def _cell(world: Floats, size: float) -> list[int]:
    """The grid cell of the world matrix ``world``'s origin on Blender's ground plane:
    floor(x / size), floor(y / size)."""
    return [math.floor(float(world[0, 3]) / size), math.floor(float(world[1, 3]) / size)]


def _write(files: Sequence[tuple[Path, str]]) -> None:
    """Each (path, text) of ``files`` (paths in one folder) written whole, or none: every text
    goes to a staging folder beside them first, then all are moved in, in their order (the layout
    after its script); if a move fails, those moved are taken out again and the files they
    replaced put back (``_staged.move_in``). Folders made for them are removed again on failure."""
    folder = files[0][0].parent
    made: Path | None = None  # the outermost folder this call makes
    for candidate in (folder, *folder.parents):
        if candidate.exists():
            break
        made = candidate
    staging: Path | None = None
    try:
        folder.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".agent_layout_", dir=folder))
        for path, text in files:
            _ = (staging / path.name).write_text(text, encoding="utf-8")
        move_in(staging, folder, order=[path.name for path, _text in files])
    except BaseException:
        if made is not None:
            shutil.rmtree(made, ignore_errors=True)
        raise
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)


@returns("format", "target", "units", "cell_size", "assets", "placements", "cells", "skipped", "filepath",
         optional=("content", "script"),
         nested={"units": ("per_meter",), "assets": ("*",), "placements": ("asset", "transform", "cell"),
                 "cells": ("cell", "origin"), "content": ("*",)})
def export_layout(objects_or_collection: Sequence[bpy.types.Object] | bpy.types.Collection, filepath: str, *,
                  target: str = "UE5", cell_size: float = 128.0,
                  names: Mapping[str, str] | None = None) -> dict[str, Any]:
    """
    Write where each instance of each asset goes, for ``target``: the JSON file ``filepath``
    (``AGENT_LAYOUT``) and, for UE5, the Unreal Editor script ``import_<stem>.py`` beside it, which
    makes an actor per grid cell holding one Hierarchical Instanced Static Mesh component per asset
    (``layout_script``).

    An object places an asset when it instances a collection (the asset is the collection's
    name) or is a mesh (the asset is its mesh's name, so linked duplicates are one asset); other
    objects, LOD levels, collision hulls and sockets are skipped, and so are meshes an armature
    deforms (skeletal assets: spawn them as actors) and HLOD proxies and impostor cards (which
    stand in for meshes the level places). A collection gives every object
    in it and its children. A collection instance places its collection's objects where Blender
    shows them: at the instance's transform after the collection's instance offset.

    :param filepath: The ``.json`` file to write (its folder is made; a file there is replaced).
    :param target: ``UE5``, ``UNITY`` or ``GODOT``.
    :param cell_size: The grid's cell width in metres (Blender units) on Blender's ground plane.
    :param names: For UE5, the name each asset was exported under (``export_asset``'s ``name``),
        by asset; an asset not named gets ``export_asset``'s default for its objects: its first
        placing object's name (by name), or for a collection its first mesh object's, less an
        ``SM_``/``SK_`` prefix.
    :return: The file's contents: {"format", "target", "units": {"per_meter"}, "cell_size",
        "assets": {asset: count}, "placements": [{"asset", "transform": {"location", "rotation":
        quaternion (x, y, z, w), "scale"} in the engine's axes and units, "cell": [x, y]}],
        "cells": [{"cell", "origin": its corner in the engine}], "skipped": names, "content"
        (UE5): {asset: the static mesh path its own export's import script makes,
        ``/Game/<name>/SM_<name>`` for the name it was exported under}}, with "filepath" and, for
        UE5, "script". Both files are written, or neither changes.

    :raises TypeError: For objects that are neither a collection nor a list of objects, or
        ``names`` that is not a mapping.
    :raises ValueError: For a bad target, cell size or file path, a name for an asset the layout
        does not place or an empty one, or nothing to place.
    """
    if not isinstance(cast(object, target), str) or target.upper() not in TARGETS:
        raise ValueError(f"target must be one of {', '.join(TARGETS)}, not {shown(target)}")
    target = target.upper()
    size = number(cell_size, "cell_size", low=0.0, above=True)
    if not isinstance(cast(object, filepath), str) or not filepath.strip():
        raise ValueError(f"filepath must name a .json file, not {shown(filepath)}")
    path = Path(bpy.path.abspath(filepath))
    if path.suffix.lower() != ".json":
        raise ValueError(f"filepath must name a .json file, not {filepath!r}")
    objects = _gather(objects_or_collection)
    placements: list[dict[str, Any]] = []
    skipped: list[str] = []
    owners: dict[str, bpy.types.Object] = {}
    for obj in objects:
        asset = _asset(obj)
        if asset is None:
            skipped.append(obj.name)
            continue
        _ = owners.setdefault(asset, obj)  # objects come by name: the first by name
        world = _placed(obj)
        placements.append({"asset": asset, "transform": _transform(world, target), "cell": _cell(world, size)})
    if not placements:
        raise ValueError("nothing to place: give mesh objects or collection instances")
    export_names = _export_names(names, owners) if target == "UE5" else {}
    assets: dict[str, int] = {}
    for placement in placements:
        assets[placement["asset"]] = assets.get(placement["asset"], 0) + 1
    engine = to_engine(target)
    corners = sorted({tuple(p["cell"]) for p in placements})
    layout: dict[str, Any] = {
        "format": LAYOUT_FORMAT, "target": target,
        "units": {"per_meter": float(EXPORT_SETTINGS[target]["per_meter"])}, "cell_size": size,
        "assets": dict(sorted(assets.items())), "placements": placements,
        "cells": [{"cell": list(c), "origin": (engine @ np.array((c[0] * size, c[1] * size, 0.0))).tolist()}
                  for c in corners],
        "skipped": skipped,
    }
    if target == "UE5":
        layout["content"] = {asset: f"/Game/{export_names[asset]}/SM_{export_names[asset]}"
                             for asset in layout["assets"]}
    stem = bpy.path.clean_name(path.stem)
    script = path.with_name(f"import_{stem}.py") if target == "UE5" else None
    files: list[tuple[Path, str]] = []
    if script is not None:
        files.append((script, layout_script(layout, path.name, stem)))
    files.append((path, json.dumps(layout, indent=2)))
    _write(files)
    result = {**layout, "filepath": str(path)}
    if script is not None:
        result["script"] = str(script)
    return result
