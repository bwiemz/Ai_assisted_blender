# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
World Partition levels in Unreal (gap list 6, G67a): a level made in Unreal Editor 5.9 from
BlenderAgent's terrain and layout exports, its HLODs built, read back and judged, in a report that
reads like ``perf.report``'s: ``passed``, then each check's ``name``, ``passed``, ``value`` and
``limit``.

``build(heightmap_json, layout=..., masks=..., assets=...)`` makes the level ``/Game/World/<name>/<name>``
from Unreal's Open World template (``TEMPLATE``: World Partition, its runtime hash set, sky and
lights), afresh each run: an earlier level at that path is deleted first. Then, in one headless
editor run (``world_ue.py``, mode ``make``):

- The template's own landscape and HLOD actors are deleted, and a landscape is made from
  ``agent.terrain.export_heightmap``'s UE5 PNG and sidecar: the sidecar's scale; its location as
  the minimum corner, at the z the sidecar's ``z_formula`` gives level 32768; each side a whole
  number of components (at most ``MAX_COMPONENTS``), ``LAYOUTS`` giving the sections and quads,
  ``PROXY_GRID`` components a side per streaming proxy. Unreal's ``LandscapeEditorSubsystem``
  imports the heights into its edit layer ``EDIT_LAYER``, unresampled (the sizes match).
- Each mask (``agent.terrain.export_masks(..., bit_depth=8)``: 8-bit greyscale) paints a target
  layer of its name, with a layer info ``<name>_LayerInfo`` in the level's folder; a mask not the
  landscape's size is resampled to it.
- The asset exports' import scripts (``agent.export.export_asset``'s, for UE5 static meshes) run,
  so that the layout's meshes are in the project.
- Two HLOD layers are made in the level's folder, ``HL_<first>`` (instancing) and
  ``HL_<second>`` (merged mesh), and put in the level's HLOD setup (``UAgentWorldLibrary``: Unreal's
  Python cannot reach it; the gap list 6 decisions document, Task 162). An asset the layout
  places more than once goes to the instancing layer, one it places once to the merged mesh
  layer: each cell of the layout's grid gets an actor per layer, ``<name>_<x>_<y>_<layer>`` at the
  cell's corner, holding a Hierarchical Instanced Static Mesh component per asset with an
  instance per placement, as ``export_layout``'s own script places them, and its HLOD layer set.
  The level is saved.

Then the HLOD builder (``ue.run_commandlet``: ``HLOD_COMMANDLET`` with ``-Builder=HLOD_BUILDER``,
rendering offscreen) builds the level's HLOD actors, and a last editor run (mode ``read``) opens the
level, loads every actor and reads back the landscape, its layers, the placements, the HLOD setups
and the HLOD actors. A make that fails skips both.

The checks: ``made`` (the level, with no error); ``hlod_build`` (the builder ran to the end);
``read`` (the level read back, partitioned, with no error); ``resolution`` (the landscape's, the
heightmap's); ``extent`` (its size, the sidecar's extent within ``TOLERANCE`` of it);
``location`` (its lower corner, the sidecar's centre less half its extent, within ``TOLERANCE`` of
the extent); ``heights`` (its lowest and highest heights, the sidecar's within ``TOLERANCE`` of its
range); ``layers`` (each mask's layer, with its layer info, its mean weight within
``WEIGHT_TOLERANCE`` of the mask's); ``placements`` (every planned actor, no other, each with its
meshes' instance counts: in all the layout's placement count); ``assigned`` (each actor in its
planned HLOD layer);
``hlod_setups`` (both layers in an HLOD setup of the level's main partition); and per HLOD layer
holding actors, ``hlod.<layer>`` (at least one HLOD actor of it, labelled ``<layer>/<cell>``).

``build`` holds the GPU (``agent_labels.gpu.lock("unreal")``) for the three runs, first asking the
critic worker to unload its models, as ``gym.run`` does. Unreal runs as ``ue.run_script`` runs it:
sandboxed, on the engine's own Zen server (which must already run), alone (10-20 GB), the editor
runs with ``gym.CVARS``. ``plan`` and ``evaluate`` need neither Unreal nor Blender.

Distances are in Unreal's centimetres.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import struct
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fx  # beside this file (its PNG reader)
import gym  # beside this file; it puts scripts/modules (agent_labels) on the path
import roundtrip  # beside this file
import ue  # beside this file
from agent_labels import gpu  # scripts/modules

__all__ = ("EDIT_LAYER", "HLOD_BUILDER", "HLOD_COMMANDLET", "LAYOUTS", "MAX_COMPONENTS", "PROXY_GRID", "TEMPLATE",
           "TOLERANCE", "WEIGHT_TOLERANCE", "WORLD_FILE", "WORLD_FOLDER", "WORLD_FORMAT", "build", "evaluate", "plan")

#: Where the levels go: ``<WORLD_FOLDER>/<name>/<name>``, with their HLOD layers and layer infos.
WORLD_FOLDER = "/Game/World"
#: The template the level is made from: World Partition with the runtime hash set.
TEMPLATE = "/Engine/Maps/Templates/OpenWorld"
#: The ``format`` of ``build``'s report file.
WORLD_FORMAT = "AGENT_WORLD"
#: ``build``'s report file, in ``out``.
WORLD_FILE = "world.json"
#: How far the landscape's extent and height range may be from the sidecar's, as a fraction.
TOLERANCE = 0.01
#: How far a layer's mean weight may be from its mask's (0..1).
WEIGHT_TOLERANCE = 0.05
#: The most components a side of a World Partition landscape made by ``LandscapeEditorSubsystem``.
MAX_COMPONENTS = 16
#: Components a side per landscape streaming proxy.
PROXY_GRID = 2
#: The landscape's edit layer the heights and weights go into.
EDIT_LAYER = "Layer"
#: (sections a side per component, quads a side per section), in order of preference.
LAYOUTS = ((1, 63), (2, 63), (1, 127), (2, 127), (1, 255), (2, 255), (1, 31), (2, 31), (1, 15), (2, 15), (1, 7),
           (2, 7))
#: The commandlet building a level's HLODs, and its builder.
HLOD_COMMANDLET = "WorldPartitionBuilderCommandlet"
HLOD_BUILDER = "WorldPartitionHLODsBuilder"

_LAYOUT_FORMAT = "AGENT_LAYOUT"
_MANIFEST_FORMAT = "agent.export/1"
_NAME = re.compile(r"^[A-Za-z0-9_]+$")
_PNG = b"\x89PNG\r\n\x1a\n"


def _check(name: str, value: object, limit: object, passed: bool) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "value": value, "limit": limit}


def _mapping(value: object) -> Mapping[str, Any]:
    return cast(Mapping[str, Any], value) if isinstance(value, Mapping) else {}


def _list(value: object) -> list[Any]:
    return cast(list[Any], value) if isinstance(value, list) else []


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _numbers(value: object, count: int) -> list[float] | None:
    """``value`` as ``count`` finite numbers, or None."""
    found = [_number(item) for item in _list(value)]
    return [item for item in found if item is not None] if len(found) == count and None not in found else None


# --------------------------------------------------------------------------------------------
# The plan


def _load(value: object, what: str) -> tuple[Path, dict[str, Any]]:
    """The file at ``value`` and its JSON object, refused (naming ``what``) otherwise."""
    if not isinstance(value, (str, Path)):
        raise TypeError(f"{what} must be a path, not {type(value).__name__}")
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"{what}: no file at {path}")
    try:
        data = cast(object, json.loads(path.read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{what}: cannot read {path}: {error}") from None
    if not isinstance(data, dict):
        raise ValueError(f"{what}: {path} holds {type(data).__name__}, not a JSON object")  # noqa: TRY004  (a bad file, not a bad argument)
    return path, cast(dict[str, Any], data)


def _beside(path: Path, name: object, what: str, argument: str) -> Path:
    """The file ``name`` names beside ``path`` (a bare file name, as exports write them), refused
    (naming ``argument``) otherwise."""
    if not isinstance(name, str) or not name or Path(name).name != name or not (path.parent / name).is_file():
        raise ValueError(f"{argument}: {path}'s {what} {name!r} is not beside it")
    return path.parent / name


def _png_header(path: Path, what: str) -> tuple[int, int, int, int]:
    """A PNG's width, height, bit depth and colour type, refused (naming ``what``) otherwise."""
    try:
        with path.open("rb") as file:
            head = file.read(26)
    except OSError as error:
        raise ValueError(f"{what}: cannot read {path}: {error}") from None
    if len(head) < 26 or head[:8] != _PNG or head[12:16] != b"IHDR":
        raise ValueError(f"{what}: {path} is no PNG")
    width, height, depth, colour = struct.unpack(">IIBB", head[16:26])
    return int(width), int(height), int(depth), int(colour)


def _fit(width: int, height: int) -> tuple[int, int, list[int]]:
    """The first of ``LAYOUTS`` making each side a whole number of components, 1 to
    ``MAX_COMPONENTS``: its sections, quads and components a side."""
    for sections, quads in LAYOUTS:
        span = sections * quads
        if (width - 1) % span == 0 and (height - 1) % span == 0:
            components = [(width - 1) // span, (height - 1) // span]
            if all(1 <= count <= MAX_COMPONENTS for count in components):
                return sections, quads, components
    raise ValueError(f"heightmap_json: a {width} x {height} heightmap does not make a World Partition landscape of at "
                     f"most {MAX_COMPONENTS} components a side (export it at 505, 1009 or 2017 a side)")


def _landscape(value: object) -> tuple[Path, dict[str, Any]]:
    path, data = _load(value, "heightmap_json")
    if data.get("engine") != "UE5" or data.get("format") != "PNG16":
        raise ValueError(f"heightmap_json: {path} is no UE5 heightmap sidecar (export_heightmap(..., engine=\"UE5\"))")
    settings = _mapping(data.get("ue"))
    scale, location = _numbers(settings.get("scale"), 3), _numbers(settings.get("location"), 3)
    if scale is None or min(scale) <= 0.0:
        raise ValueError(f"heightmap_json: {path}'s ue.scale must be 3 numbers over 0, not {settings.get('scale')!r}")
    if location is None:
        raise ValueError(f"heightmap_json: {path}'s ue.location must be 3 numbers, not {settings.get('location')!r}")
    sizes: list[int] = []
    for key in ("width", "height"):
        size = data.get(key)
        if isinstance(size, bool) or not isinstance(size, int) or size < 2:
            raise ValueError(f"heightmap_json: {path}'s {key} must be a whole number of at least 2, not {size!r}")
        sizes.append(size)
    heights: list[float] = []
    for key in ("height_min_m", "height_max_m"):
        height = _number(data.get(key))
        if height is None:
            raise ValueError(f"heightmap_json: {path}'s {key} must be a number, not {data.get(key)!r}")
        heights.append(height)
    if heights[0] > heights[1]:
        raise ValueError(f"heightmap_json: {path}'s height_min_m is over its height_max_m")
    image = _beside(path, data.get("file"), "heightmap", "heightmap_json")
    width, height, depth, colour = _png_header(image, "heightmap_json")
    if [width, height] != sizes:
        raise ValueError(f"heightmap_json: {image.name} is {width} x {height}, not {sizes[0]} x {sizes[1]} as {path.name} says")
    if depth != 16 or colour != 0:
        raise ValueError(f"heightmap_json: {image.name} is no 16-bit greyscale PNG (bit depth {depth}, colour type {colour})")
    sections, quads, components = _fit(width, height)
    extent = [(width - 1) * scale[0], (height - 1) * scale[1]]
    return path, {"file": str(image), "resolution": [width, height], "components": components, "sections": sections,
                  "quads": quads, "grid": PROXY_GRID, "edit_layer": EDIT_LAYER,
                  "centre": [location[0] + extent[0] / 2.0, location[1] + extent[1] / 2.0, location[2]],
                  "scale": scale, "extent_cm": extent, "heights_cm": [heights[0] * 100.0, heights[1] * 100.0]}


def _name(given: object, default: str) -> str:
    """``given``, an asset-safe name, or ``default`` made one."""
    if given is None:
        return re.sub(r"[^A-Za-z0-9_]", "_", default) or "World"
    if not isinstance(given, str):
        raise TypeError(f"name must be a string, not {type(given).__name__}")
    if not _NAME.match(given):
        raise ValueError(f"name must be letters, digits and underscores (an asset's name), not {given!r}")
    return given


def _hlod_names(value: object) -> tuple[str, str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"hlod_layers must be two names, not {type(value).__name__}")
    names = list(value)
    if (len(names) != 2 or not all(isinstance(item, str) and _NAME.match(item) for item in names)
            or names[0] == names[1]):
        raise ValueError("hlod_layers must be two different names of letters, digits and _ (the instancing layer's, "
                         f"then the merged mesh layer's), not {value!r}")
    return str(names[0]), str(names[1])


def _layers(masks: object, resolution: list[int], folder: str) -> list[dict[str, Any]]:
    if masks is None:
        return []
    if not isinstance(masks, Mapping):
        raise TypeError("masks must map layer names to 8-bit greyscale PNGs (export_masks(..., bit_depth=8)), not "
                        f"{type(masks).__name__}")
    layers: list[dict[str, Any]] = []
    for name, file in sorted(cast(Mapping[object, object], masks).items(), key=lambda item: str(item[0])):
        if not isinstance(name, str) or not _NAME.match(name):
            raise ValueError(f"masks: {name!r} is no layer name (letters, digits and _)")
        if not isinstance(file, (str, Path)):
            raise TypeError(f"masks: {name}'s file must be a path, not {type(file).__name__}")
        path = Path(file).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"masks: {name}'s file {path} does not exist")
        width, height, depth, colour = _png_header(path, "masks")
        if colour != 0:
            raise ValueError(f"masks: {path.name} is not greyscale (PNG colour type {colour})")
        if depth != 8:
            raise ValueError(f"masks: {path.name} is {depth}-bit; Unreal paints layers from 8-bit masks: write them "
                             "with export_masks(..., bit_depth=8)")
        mean = float(fx._png(path).mean())  # pyright: ignore[reportPrivateUsage]  (the same PNG reader)
        layers.append({"name": name, "file": str(path), "resample": [width, height] != resolution, "mean": mean,
                       "info": f"{folder}/{name}_LayerInfo"})
    return layers


def _transform(value: object, where: str) -> dict[str, list[float]]:
    moved = _mapping(value)
    parts = {key: _numbers(moved.get(key), count) for key, count in (("location", 3), ("rotation", 4), ("scale", 3))}
    if any(part is None for part in parts.values()):
        raise ValueError(f"layout: {where}'s transform must have a location (3 numbers), rotation (a quaternion, 4) "
                         "and scale (3)")
    return cast(dict[str, list[float]], parts)


def _placements(value: object, name: str, hlod: Sequence[Mapping[str, Any]]) -> tuple[Path, list[dict[str, Any]], int]:
    """The layout's actors (per cell and HLOD layer) and its placement count."""
    path, data = _load(value, "layout")
    if data.get("format") != _LAYOUT_FORMAT:
        raise ValueError(f"layout: {path} is no {_LAYOUT_FORMAT} file (agent.export.export_layout)")
    if data.get("target") != "UE5":
        raise ValueError(f"layout: {path} places for {data.get('target')!r}, not UE5")
    placements = [_mapping(item) for item in _list(data.get("placements"))]
    if not placements:
        raise ValueError(f"layout: {path} has no placements")
    content = _mapping(data.get("content"))
    origins: dict[tuple[int, ...], list[float]] = {}
    for cell in map(_mapping, _list(data.get("cells"))):
        origin = _numbers(cell.get("origin"), 3)
        if origin is not None:
            origins[tuple(int(v) for v in _list(cell.get("cell")) if isinstance(v, int))] = origin
    assets = [str(item.get("asset")) for item in placements]
    missing = sorted({asset for asset in assets if not isinstance(content.get(asset), str)})
    if missing:
        raise ValueError(f"layout: {path}'s content names no static mesh for {', '.join(missing)}")
    counts = {asset: assets.count(asset) for asset in assets}
    groups: dict[tuple[tuple[int, ...], int], dict[str, list[dict[str, list[float]]]]] = {}
    for index, item in enumerate(placements):
        cell = tuple(v for v in _list(item.get("cell")) if isinstance(v, int) and not isinstance(v, bool))
        if len(cell) != 2 or cell not in origins:
            raise ValueError(f"layout: placement {index}'s cell {item.get('cell')!r} is not among its cells")
        layer = 0 if counts[assets[index]] > 1 else 1
        mesh = str(content[assets[index]])
        groups.setdefault((cell, layer), {}).setdefault(mesh, []).append(_transform(item.get("transform"),
                                                                                    f"placement {index}"))
    actors: list[dict[str, Any]] = []
    for (cell, layer), meshes in sorted(groups.items()):
        short = str(hlod[layer]["name"]).removeprefix("HL_")
        actors.append({"label": f"{name}_{cell[0]}_{cell[1]}_{short}", "cell": list(cell), "origin": origins[cell],
                       "hlod_layer": hlod[layer]["name"], "layer_path": hlod[layer]["path"],
                       "meshes": dict(sorted(meshes.items()))})
    return path, actors, len(placements)


def _assets(value: object) -> list[dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, (str, bytes, Path)) or not isinstance(value, Sequence):
        raise TypeError(f"assets must be a list of export manifests, not {type(value).__name__}")
    found: list[dict[str, Any]] = []
    for item in value:
        path, data = _load(item, "assets")
        if data.get("format") != _MANIFEST_FORMAT:
            raise ValueError(f"assets: {path} is no {_MANIFEST_FORMAT} export manifest (agent.export.export_asset)")
        if data.get("target") != "UE5" or data.get("kind") != "static":
            raise ValueError(f"assets: {path} exports a {data.get('kind')!r} asset for {data.get('target')!r}, not a "
                             "static mesh for UE5")
        name = data.get("name")
        if not isinstance(name, str) or not _NAME.match(name):
            raise ValueError(f"assets: {path} names no asset ({name!r})")
        script = _beside(path, data.get("script"), "import script", "assets")
        found.append({"manifest": str(path), "script": str(script), "mesh": f"/Game/{name}/SM_{name}"})
    return found


def plan(heightmap_json: str | Path, *, layout: str | Path | None = None, masks: Mapping[str, str | Path] | None = None,
         assets: Sequence[str | Path] | None = None, hlod_layers: Sequence[str] = ("Instanced", "Merged"),
         name: str | None = None) -> dict[str, Any]:
    """
    What ``build`` makes (module notes), checked, with no Unreal or Blender.

    :param heightmap_json: ``agent.terrain.export_heightmap``'s UE5 sidecar (the ``.json`` beside
        its PNG).
    :param layout: ``agent.export.export_layout``'s UE5 ``AGENT_LAYOUT`` file; None: no placements.
    :param masks: Layer name to mask: ``agent.terrain.export_masks(..., bit_depth=8)``'s result.
    :param assets: ``agent.export.export_asset`` manifests of UE5 static meshes, whose import
        scripts run first (the layout's meshes).
    :param hlod_layers: The two HLOD layers' names, less ``HL_``: the instancing layer's, then the
        merged mesh layer's.
    :param name: The level's name (letters, digits and underscores); None: the heightmap's.
    :return: ``name``, ``map``, ``folder``, ``template``, ``source`` (the sidecar), ``landscape``
        (``file``, ``resolution``, ``components``, ``sections``, ``quads``, ``grid``,
        ``edit_layer``, ``centre``, ``scale``, ``extent_cm`` and ``heights_cm``), ``layers``
        (``name``, ``file``, ``resample``, ``mean`` and ``info``), ``assets`` (``manifest``,
        ``script`` and ``mesh``), ``hlod_layers`` (``name``, ``type`` and ``path``), ``actors``
        (``label``, ``cell``, ``origin``, ``hlod_layer``, ``layer_path`` and ``meshes``: per mesh
        path its instances' transforms), ``placements`` (their count), ``by_mesh`` (the count per
        mesh) and ``layout`` (its file, or None).
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: For a file that is not what it should be (naming what it lacks), a
        heightmap that makes no World Partition landscape, a 16-bit or colour mask, or a name that
        is no asset's.
    """
    source, landscape = _landscape(heightmap_json)
    level = _name(name, source.stem)
    folder = f"{WORLD_FOLDER}/{level}"
    instancing, merged = _hlod_names(hlod_layers)
    hlod = [{"name": f"HL_{instancing}", "type": "INSTANCING", "path": f"{folder}/HL_{instancing}.HL_{instancing}"},
            {"name": f"HL_{merged}", "type": "MESH_MERGE", "path": f"{folder}/HL_{merged}.HL_{merged}"}]
    layers = _layers(masks, cast(list[int], landscape["resolution"]), folder)
    layout_file, actors, count = (None, [], 0) if layout is None else _placements(layout, level, hlod)
    by_mesh: dict[str, int] = {}
    for actor in actors:
        for mesh, moved in cast(dict[str, list[Any]], actor["meshes"]).items():
            by_mesh[mesh] = by_mesh.get(mesh, 0) + len(moved)
    return {"name": level, "map": f"{folder}/{level}", "folder": folder, "template": TEMPLATE, "source": str(source),
            "landscape": landscape, "layers": layers, "assets": _assets(assets), "hlod_layers": hlod,
            "actors": actors, "placements": count, "by_mesh": dict(sorted(by_mesh.items())),
            "layout": None if layout_file is None else str(layout_file)}


# --------------------------------------------------------------------------------------------
# The verdict


def _landscape_checks(land: Mapping[str, Any], planned: Mapping[str, Any]) -> list[dict[str, Any]]:
    want = _mapping(planned.get("landscape"))
    checks = [_check("resolution", land.get("resolution"), want.get("resolution"),
                     bool(land) and land.get("resolution") == want.get("resolution"))]
    bounds = _mapping(land.get("bounds"))
    low, high = _numbers(bounds.get("min"), 3), _numbers(bounds.get("max"), 3)
    extent = cast(list[float], want.get("extent_cm"))
    error = (None if low is None or high is None
             else max(abs((high[i] - low[i]) - extent[i]) / extent[i] for i in range(2)))
    checks.append(_check("extent", error, TOLERANCE, error is not None and error <= TOLERANCE))
    # Where it sits: its lower corner against the sidecar's centre less half the extent, as a
    # fraction of the extent (a corner taken for the centre moves it by half).
    centre = cast(list[float], want.get("centre"))
    error = None if low is None else max(abs(low[i] - (centre[i] - extent[i] / 2.0)) / extent[i] for i in range(2))
    checks.append(_check("location", error, TOLERANCE, error is not None and error <= TOLERANCE))
    heights = _mapping(land.get("heights"))
    lowest, highest = _number(heights.get("min")), _number(heights.get("max"))
    span = cast(list[float], want.get("heights_cm"))
    error = (None if lowest is None or highest is None
             else max(abs(lowest - span[0]), abs(highest - span[1])) / max(span[1] - span[0], 1.0))
    checks.append(_check("heights", error, TOLERANCE, error is not None and error <= TOLERANCE))
    read = _mapping(land.get("layers"))
    means: dict[str, float | None] = {}
    good = bool(land)
    for layer in map(_mapping, _list(planned.get("layers"))):
        got = _mapping(read.get(str(layer.get("name"))))
        mean = _number(got.get("mean"))
        means[str(layer.get("name"))] = mean
        good = (good and got.get("info") is True and mean is not None
                and abs(mean - float(layer.get("mean", 0.0))) <= WEIGHT_TOLERANCE)
    checks.append(_check("layers", means, {str(layer.get("name")): layer.get("mean")
                                           for layer in map(_mapping, _list(planned.get("layers")))}, good))
    return checks


def _placement_checks(read: Mapping[str, Any], planned: Mapping[str, Any]) -> list[dict[str, Any]]:
    have = bool(read)
    found = {str(_mapping(item).get("label")): _mapping(item) for item in _list(read.get("placements"))}
    actors = [_mapping(actor) for actor in _list(planned.get("actors"))]
    total = sum(int(count) for item in found.values() for count in _mapping(item.get("meshes")).values()
                if isinstance(count, int) and not isinstance(count, bool))
    same = set(found) == {str(actor.get("label")) for actor in actors} and all(
        dict(_mapping(_mapping(found.get(str(actor.get("label")))).get("meshes")))
        == {mesh: len(_list(moved)) for mesh, moved in _mapping(actor.get("meshes")).items()} for actor in actors)
    wrong = [str(actor.get("label")) for actor in actors
             if _mapping(found.get(str(actor.get("label")))).get("hlod_layer") != actor.get("layer_path")]
    return [_check("placements", total, planned.get("placements"), have and same and total == planned.get("placements")),
            _check("assigned", wrong, [], have and not wrong)]


def _hlod_checks(read: Mapping[str, Any], planned: Mapping[str, Any]) -> list[dict[str, Any]]:
    setups = _mapping(read.get("setups"))
    partitions = _list(setups.get("partitions"))
    main: Mapping[str, Any] = _mapping(partitions[0]) if partitions else {}
    held = {str(layer) for setup in _list(main.get("setups")) for layer in _list(_mapping(setup).get("layers"))}
    layers = [_mapping(layer) for layer in _list(planned.get("hlod_layers"))]
    missing = [str(layer.get("path")) for layer in layers if layer.get("path") not in held]
    checks = [_check("hlod_setups", missing, [], setups.get("ok") is True and not missing)]
    labels = [str(_mapping(actor).get("label")) for actor in _list(read.get("hlod_actors"))]
    used = {_mapping(actor).get("hlod_layer") for actor in _list(planned.get("actors"))}
    for layer in layers:
        if layer.get("name") in used:
            count = sum(label.startswith(f"{layer.get('name')}/") for label in labels)
            checks.append(_check(f"hlod.{layer.get('name')}", count, 1, count >= 1))
    return checks


def evaluate(record: Mapping[str, Any], planned: Mapping[str, Any]) -> dict[str, Any]:
    """
    The record of a ``build`` run (``made`` and ``read``, ``world_ue.py``'s, and ``hlods``, the
    HLOD builder's ``returncode``, ``errors`` and ``seconds``) of a level ``plan`` planned, judged
    (module notes): ``passed`` and ``checks``. Needs neither Unreal nor Blender.
    """
    made, hlods, read = (_mapping(record.get(key)) for key in ("made", "hlods", "read"))
    made_errors = _list(made.get("errors"))
    checks = [_check("made", made_errors or made.get("map"), planned.get("map"),
                     made.get("map") == planned.get("map") and not made_errors),
              _check("hlod_build", hlods.get("returncode"), 0, bool(hlods) and hlods.get("returncode") == 0)]
    read_errors = _list(read.get("errors"))
    checks.append(_check("read", read_errors or read.get("partitioned"), "a partitioned level, with no error",
                         bool(read) and not read_errors and read.get("partitioned") is True))
    checks += _landscape_checks(_mapping(read.get("landscape")), planned)
    checks += _placement_checks(read, planned)
    checks += _hlod_checks(read, planned)
    return {"passed": all(check["passed"] for check in checks), "checks": checks}


# --------------------------------------------------------------------------------------------
# The run


def _readback(path: Path, run: ue.UERun) -> dict[str, Any]:
    """What a ``world_ue.py`` run wrote to ``path``, or a record of its failing to."""
    if path.is_file():
        try:
            got = cast(object, json.loads(path.read_text(encoding="utf-8")))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            got = f"unreadable: {error}"
        if isinstance(got, dict):
            return cast(dict[str, Any], got)
        return {"map": None, "errors": [f"Unreal wrote {got!r}, not a JSON object"]}
    reason = (f"Unreal wrote nothing back (exit code {run.returncode}, log {run.log}): "
              f"{'; '.join(run.errors[:3])}")
    return {"map": None, "errors": [reason]}


def build(heightmap_json: str | Path, *, layout: str | Path | None = None, masks: Mapping[str, str | Path] | None = None,
          assets: Sequence[str | Path] | None = None, hlod_layers: Sequence[str] = ("Instanced", "Merged"),
          name: str | None = None, project: str | Path | None = None, out: str | Path | None = None) -> dict[str, Any]:
    """
    Make ``/Game/World/<name>/<name>`` in Unreal (module notes), build its HLODs and read it back,
    judged (``evaluate``). Arguments are refused before Unreal starts. The level is made afresh:
    an earlier one at its path is deleted first. A make that fails skips the HLOD build and the
    read; their checks then fail.

    :param heightmap_json: As ``plan``; so are ``layout``, ``masks``, ``assets``, ``hlod_layers``
        and ``name``.
    :param project: The Unreal project's folder; None: ``roundtrip.DEFAULT_PROJECT``.
    :param out: The folder for ``world.json``; None: ``world/<name>`` beside the heightmap.
    :return: ``evaluate``'s ``passed`` and ``checks``, with ``map`` (the level's package),
        ``logs`` (``make``, ``hlods`` and ``read``: each run's log, copied into ``out`` as
        ``<run>.log``; None for a run skipped) and
        ``path`` (``world.json``, which also holds the plan and the record).
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: As ``plan``.
    :raises RuntimeError: If the engine's own Zen server is not running or the plugin does not
        build.
    """
    planned = plan(heightmap_json, layout=layout, masks=masks, assets=assets, hlod_layers=hlod_layers, name=name)
    for label, value in (("project", project), ("out", out)):
        if value is not None and not isinstance(cast(object, value), (str, Path)):
            raise TypeError(f"{label} must be a folder, not {type(value).__name__}")
    source = Path(str(planned["source"]))
    folder = Path(out).expanduser().resolve() if out is not None else source.parent / "world" / str(planned["name"])
    logs: dict[str, str | None] = {"make": None, "hlods": None, "read": None}
    record: dict[str, Any] = {"made": None, "hlods": None, "read": None}
    folder.mkdir(parents=True, exist_ok=True)

    def keep(step: str, run: ue.UERun) -> None:
        """``run``'s log copied into ``out`` as ``<step>.log``: the make and the read are both
        ``world_ue.py`` runs, whose logs have one name."""
        kept = folder / f"{step}.log"
        if run.log.is_file():
            _ = shutil.copyfile(run.log, kept)
        logs[step] = str(kept if kept.is_file() else run.log)

    scratch = Path(tempfile.mkdtemp(prefix="agent_world_"))
    try:
        spec = scratch / "spec.json"
        _ = spec.write_text(json.dumps(planned, indent=1), encoding="utf-8")
        with gpu.lock("unreal"):
            gym._unload_critic()  # pyright: ignore[reportPrivateUsage]  (the gym's courtesy to the critic, the same worker)
            project_file = ue.make_project(Path(project or roundtrip.DEFAULT_PROJECT).expanduser(),
                                           plugins=(roundtrip.PLUGIN,))
            gym._build(project_file)  # pyright: ignore[reportPrivateUsage]  (the same plugin, the same retry)
            for mode in ("make", "read"):
                if mode == "read":
                    made = _mapping(record["made"])
                    if made.get("map") != planned["map"] or _list(made.get("errors")):
                        break
                    hlods = ue.run_commandlet(project_file, HLOD_COMMANDLET,
                                              [str(planned["map"]), f"-Builder={HLOD_BUILDER}"], render=True)
                    keep("hlods", hlods)
                    record["hlods"] = {"returncode": hlods.returncode, "errors": hlods.errors[:20],
                                       "seconds": round(hlods.seconds, 1)}
                listing = scratch / f"{mode}.json"
                run = ue.run_script(project_file, HERE / "world_ue.py",
                                    args={"spec": str(spec), "out": str(listing), "mode": mode}, render=True,
                                    cvars=gym.CVARS)
                keep(mode, run)
                record["made" if mode == "make" else "read"] = _readback(listing, run)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    verdict = evaluate(record, planned)
    result = {**verdict, "map": planned["map"], "logs": logs}
    world_file = folder / WORLD_FILE
    _ = world_file.write_text(json.dumps({"format": WORLD_FORMAT, "version": 1, "plan": planned, **result,
                                          "readback": record}, indent=1) + "\n", encoding="utf-8")
    return {**result, "path": str(world_file)}
