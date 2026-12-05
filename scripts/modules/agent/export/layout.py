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
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import number, shown
from .._result import returns
from ._records import record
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


def _asset(obj: bpy.types.Object) -> str | None:
    """What ``obj`` places: the collection it instances, else its mesh; None for anything else
    (cameras, lights, empties, LOD levels, collision hulls, sockets)."""
    if obj.instance_type == 'COLLECTION' and obj.instance_collection is not None:
        return obj.instance_collection.name
    if obj.type != 'MESH' or obj.data is None or any(record(obj, key) is not None for key in _HELPERS):
        return None
    lod = record(obj, "agent_lod")
    if lod is not None and int(lod.get("level", 0)) != 0:
        return None
    return obj.data.name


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


def _transform(obj: bpy.types.Object, target: str) -> dict[str, list[float]]:
    """``obj``'s world transform in ``target``'s axes and units: location, rotation (x, y, z, w)
    and scale. A mirroring transform keeps a proper rotation with every scale negated."""
    engine = to_engine(target)
    axes = engine / float(EXPORT_SETTINGS[target]["per_meter"])
    world = np.array(obj.matrix_world, dtype=np.float64)
    linear = axes @ world[:3, :3] @ axes.T
    scale = np.linalg.norm(linear, axis=0)
    scale[scale == 0.0] = 1.0
    rotation = linear / scale
    if np.linalg.det(rotation) < 0.0:
        rotation, scale = -rotation, -scale
    return {"location": (engine @ world[:3, 3]).tolist(), "rotation": _quaternion(rotation),
            "scale": [float(s) for s in scale]}


def _cell(obj: bpy.types.Object, size: float) -> list[int]:
    """The grid cell of ``obj``'s origin on Blender's ground plane: floor(x / size), floor(y / size)."""
    x, y = obj.matrix_world.translation.x, obj.matrix_world.translation.y
    return [math.floor(x / size), math.floor(y / size)]


def _write(path: Path, text: str) -> None:
    """``text`` written to ``path`` whole (a temporary file beside it, then renamed)."""
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            _ = stream.write(text)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


@returns("format", "target", "units", "cell_size", "assets", "placements", "cells", "skipped", "filepath",
         optional=("content", "script"),
         nested={"units": ("per_meter",), "assets": ("*",), "placements": ("asset", "transform", "cell"),
                 "cells": ("cell", "origin"), "content": ("*",)})
def export_layout(objects_or_collection: Sequence[bpy.types.Object] | bpy.types.Collection, filepath: str, *,
                  target: str = "UE5", cell_size: float = 128.0) -> dict[str, Any]:
    """
    Write where each instance of each asset goes, for ``target``: the JSON file ``filepath``
    (``AGENT_LAYOUT``) and, for UE5, the Unreal Editor script ``import_<stem>.py`` beside it, which
    makes an actor per grid cell holding one Hierarchical Instanced Static Mesh component per asset
    (``layout_script``).

    An object places an asset when it instances a collection (the asset is the collection's
    name) or is a mesh (the asset is its mesh's name, so linked duplicates are one asset); other
    objects, LOD levels, collision hulls and sockets are skipped. A collection gives every object
    in it and its children.

    :param filepath: The ``.json`` file to write (its folder is made; a file there is replaced).
    :param target: ``UE5``, ``UNITY`` or ``GODOT``.
    :param cell_size: The grid's cell width in metres (Blender units) on Blender's ground plane.
    :return: The file's contents: {"format", "target", "units": {"per_meter"}, "cell_size",
        "assets": {asset: count}, "placements": [{"asset", "transform": {"location", "rotation":
        quaternion (x, y, z, w), "scale"} in the engine's axes and units, "cell": [x, y]}],
        "cells": [{"cell", "origin": its corner in the engine}], "skipped": names, "content"
        (UE5): {asset: the static mesh path its own export's import script makes,
        ``/Game/<asset>/SM_<asset>``}}, with "filepath" and, for UE5, "script".

    :raises TypeError: For objects that are neither a collection nor a list of objects.
    :raises ValueError: For a bad target, cell size or file path, or nothing to place.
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
    for obj in objects:
        asset = _asset(obj)
        if asset is None:
            skipped.append(obj.name)
            continue
        placements.append({"asset": asset, "transform": _transform(obj, target), "cell": _cell(obj, size)})
    if not placements:
        raise ValueError("nothing to place: give mesh objects or collection instances")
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
        layout["content"] = {asset: f"/Game/{bpy.path.clean_name(asset)}/SM_{bpy.path.clean_name(asset)}"
                             for asset in layout["assets"]}
    stem = bpy.path.clean_name(path.stem)
    script = path.with_name(f"import_{stem}.py") if target == "UE5" else None
    text = layout_script(layout, path.name, stem) if script is not None else None
    path.parent.mkdir(parents=True, exist_ok=True)
    _write(path, json.dumps(layout, indent=2))
    result = {**layout, "filepath": str(path)}
    if script is not None and text is not None:
        _write(script, text)
        result["script"] = str(script)
    return result
