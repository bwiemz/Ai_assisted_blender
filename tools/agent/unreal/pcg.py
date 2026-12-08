# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
PCG graphs in Unreal that read BlenderAgent's exports (gap list 6, G67b): a level made in Unreal
Editor 5.9 holding a PCG volume per export, each generating its graph, the instances counted and
judged, in a report that reads like ``world.build``'s: ``passed``, then each check's ``name``,
``passed``, ``value`` and ``limit``.

``build(layout=..., points=..., gameplay=..., assets=...)`` makes the level
``/Game/PCG/<name>/<name>`` (not partitioned), afresh each run: an earlier level and earlier graphs
at its paths are deleted as files just before Unreal starts, once the plugin has built and the
engine's Zen is found running. Each file given gets a graph ``PCG_<name>_<Kind>`` (``Layout``,
``Points`` or ``Gameplay``) in the level's folder: an Agent JSON node (``UPCGAgentJsonSettings``,
the BlenderAgentRuntime plugin's) reading the file, then per branch an attribute filter (``Kind``
equal to the branch's kind) and a Static Mesh Spawner, its output the graph's. Each graph is set
on a PCG volume ``<name>_<Kind>`` covering the file's points (``VOLUME_MARGIN`` beyond them),
generated on demand.

- ``layout`` (``agent.export.export_layout``, for UE5): one branch, Kind ``placement``, its spawner
  taking each point's mesh from its ``Mesh`` attribute: the static mesh the placed asset's own
  export makes (``/Game/<asset>/SM_<asset>``).
- ``points`` (``agent.terrain.export_points``, for UE5): a branch per Kind its points hold (Kind
  ``point`` when they hold none), spawning the Kind's mesh: ``meshes``'s, else
  ``DEFAULT_MESHES``'s (cones for foliage, cylinders for props), else ``FALLBACK_MESH``.
- ``gameplay`` (``agent.gameplay.export_gameplay``, for UE5): debug meshes at its markers, a branch
  per marker kind (``ledge``, ``vault``, ``grapple``, ``climbable`` or ``tag``) the file holds and
  ``meshes`` or ``DEFAULT_MESHES`` gives a mesh: by default cubes at ledges and spheres at grapple
  points.

In one headless editor run (``pcg_ue.py``) the level is made, the asset exports' import scripts run
(so that the layout's meshes are in the project), the graphs and volumes are made, each volume
generates its graph (``UAgentPCGLibrary``: Unreal's Python cannot start a generation; the gap list
6 decisions document, Task 163), its instances are counted per static mesh, and the level and
graphs are saved.

The checks: ``made`` (the level, with no error) and per graph ``graph.<kind>`` (generated, within
``GENERATE_TIMEOUT``, with as many instances of each mesh as the file has points of the kinds that
spawn it: in all, the graph's ``count``) and ``transforms.<kind>`` (each planned instance held where
the node puts its point, as ``world`` judges a placement: within ``world.PLACE_TOLERANCE`` of its
location and ``world.SCALE_TOLERANCE`` of its scale; within ``world.ANGLE_TOLERANCE`` of its turn,
or for a ledge or vault of the turn taking X along it and for a grapple point of the turn taking Z
along its normal, the node's choice of roll about them left free).

Each file is read as the Agent JSON node reads it (``PCGAgentJsonSettings.cpp``; ``world`` reads a
layout the same way), every marker kind of a gameplay file too, spawned or not: a value the node
refuses is refused here, naming where it is in the file, in the node's words.

``build`` holds the GPU (``agent_labels.gpu.lock("unreal")``) for the run, first asking the critic
worker to unload its models, as ``gym.run`` does. Unreal runs as ``ue.run_script`` runs it:
sandboxed, on the engine's own Zen server (which must already run), alone (10-20 GB), with
``gym.CVARS``. ``plan`` and ``evaluate`` need neither Unreal nor Blender.

Distances are in Unreal's centimetres.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import gym  # beside this file; it puts scripts/modules (agent_labels) on the path
import roundtrip  # beside this file
import ue  # beside this file
from agent_labels import gpu  # scripts/modules
from world import (  # world.py's own: the same files, the same checks, the same run's readback
    _IDENTITY,  # pyright: ignore[reportPrivateUsage]
    _assets,  # pyright: ignore[reportPrivateUsage]
    _check,  # pyright: ignore[reportPrivateUsage]
    _list,  # pyright: ignore[reportPrivateUsage]
    _load,  # pyright: ignore[reportPrivateUsage]
    _mapping,  # pyright: ignore[reportPrivateUsage]
    _name,  # pyright: ignore[reportPrivateUsage]
    _number,  # pyright: ignore[reportPrivateUsage]
    _readback,  # pyright: ignore[reportPrivateUsage]
    _Reader,  # pyright: ignore[reportPrivateUsage]
    _unit,  # pyright: ignore[reportPrivateUsage]
    _unmatched,  # pyright: ignore[reportPrivateUsage]
)

__all__ = ("DEFAULT_MESHES", "FALLBACK_MESH", "GENERATE_TIMEOUT", "PCG_FILE", "PCG_FOLDER", "PCG_FORMAT",
           "VOLUME_EXTENT", "VOLUME_MARGIN", "build", "evaluate", "plan")

#: Where the levels go: ``<PCG_FOLDER>/<name>/<name>``, with their graphs.
PCG_FOLDER = "/Game/PCG"
#: The ``format`` of ``build``'s report file.
PCG_FORMAT = "AGENT_PCG"
#: ``build``'s report file, in ``out``.
PCG_FILE = "pcg.json"
#: The static mesh a Kind spawns unless ``meshes`` says otherwise: debug meshes at gameplay
#: markers, stand-ins for scattered foliage and props.
DEFAULT_MESHES: Mapping[str, str] = MappingProxyType({
    "ledge": "/Engine/BasicShapes/Cube", "grapple": "/Engine/BasicShapes/Sphere",
    "foliage": "/Engine/BasicShapes/Cone", "prop": "/Engine/BasicShapes/Cylinder"})
#: What a points file's Kind spawns when neither ``meshes`` nor ``DEFAULT_MESHES`` names its mesh.
FALLBACK_MESH = "/Engine/BasicShapes/Cube"
#: Seconds the graphs may take to generate, all together.
GENERATE_TIMEOUT = 120.0
#: How far (cm) a volume reaches beyond its file's points.
VOLUME_MARGIN = 100.0
#: Half a side (cm) of a PCG volume at scale 1: its brush is a 200 cm cube.
VOLUME_EXTENT = 100.0

#: Per file: its format, the function writing it and the graph's suffix.
_SOURCES = {"layout": ("AGENT_LAYOUT", "agent.export.export_layout", "Layout"),
            "points": ("AGENT_POINTS", "agent.terrain.export_points", "Points"),
            "gameplay": ("AGENT_GAMEPLAY", "agent.gameplay.export_gameplay", "Gameplay")}
#: The gameplay marker kinds, each with its list in the file, in the order the Agent JSON node reads them.
_MARKERS = {"ledge": "ledges", "vault": "vaults", "grapple": "grapple_points", "climbable": "climbable", "tag": "tags"}
#: A static mesh's package path, such as ``/Engine/BasicShapes/Cube``.
_MESH = re.compile(r"(/[A-Za-z0-9_]+){2,}")
#: A name PCG reads as an attribute: letters, digits and _, not starting with a digit.
_ATTRIBUTE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
#: A direction no component of which is over this is none (Unreal's FVector::IsNearlyZero).
_NEARLY_ZERO = 1e-4
#: An instance's scale where the node gives its point none.
_UNIT_SCALE = (1.0, 1.0, 1.0)


# --------------------------------------------------------------------------------------------
# The plan


def _meshes(value: object) -> dict[str, str]:
    """Each Kind's mesh: ``DEFAULT_MESHES`` with ``value``'s over them."""
    found = dict(DEFAULT_MESHES)
    if value is None:
        return found
    if not isinstance(value, Mapping):
        raise TypeError(f"meshes must map kinds to static meshes, not {type(value).__name__}")
    for kind, mesh in cast(Mapping[object, object], value).items():
        if not isinstance(kind, str):
            raise TypeError(f"meshes: a kind must be a string, not {type(kind).__name__}")
        if not isinstance(mesh, str):
            raise TypeError(f"meshes: {kind!r}'s mesh must be a string, not {type(mesh).__name__}")
        if not kind:
            raise ValueError("meshes: a kind must not be empty")
        if not _MESH.fullmatch(mesh):
            raise ValueError(f"meshes: {kind!r}'s mesh must be a static mesh's package path, such as "
                             f"{FALLBACK_MESH}, not {mesh!r}")
        found[kind] = mesh
    return found


def _source(value: object, kind: str) -> tuple[Path, dict[str, Any]]:
    """The file ``value`` (argument ``kind``) and its JSON object: of its format, written for UE5."""
    path, data = _load(value, kind)
    form, writer, _suffix = _SOURCES[kind]
    if data.get("format") != form:
        raise ValueError(f"{kind}: {path} is no {form} file ({writer})")
    if data.get("target") != "UE5":
        raise ValueError(f"{kind}: {path} is written for {data.get('target')!r}, not UE5: export it with target=\"UE5\"")
    return path, data


def _volume(positions: Sequence[Sequence[float]]) -> dict[str, list[float]]:
    """A volume's location and scale, covering ``positions`` and ``VOLUME_MARGIN`` beyond them."""
    low = [min(position[axis] for position in positions) for axis in range(3)]
    high = [max(position[axis] for position in positions) for axis in range(3)]
    return {"location": [(a + b) / 2.0 for a, b in zip(low, high, strict=True)],
            "scale": [((b - a) / 2.0 + VOLUME_MARGIN) / VOLUME_EXTENT for a, b in zip(low, high, strict=True)]}


def _expected(branches: Sequence[Mapping[str, Any]], counts: Mapping[str, int]) -> dict[str, int]:
    """Instances per mesh: each branch's kind's count, on its mesh."""
    found: Counter[str] = Counter()
    for branch in branches:
        found[str(branch["mesh"])] += counts[str(branch["kind"])]
    return dict(sorted(found.items()))


def _instances(branches: Sequence[Mapping[str, Any]], placed: Mapping[str, Sequence[dict[str, Any]]]) -> dict[
        str, list[dict[str, Any]]]:
    """Instances per mesh: each branch's kind's points (``placed``), where they put its mesh."""
    found: dict[str, list[dict[str, Any]]] = {}
    for branch in branches:
        found.setdefault(str(branch["mesh"]), []).extend(placed[str(branch["kind"])])
    return dict(sorted(found.items()))


def _still(location: Sequence[float], rotation: Sequence[float] = _IDENTITY,
           scale: Sequence[float] = _UNIT_SCALE) -> dict[str, Any]:
    """A point the node makes at ``location``, turned by ``rotation`` and scaled by ``scale``."""
    return {"location": list(location), "rotation": list(rotation), "scale": list(scale)}


def _along(location: Sequence[float], key: str, direction: Sequence[float]) -> dict[str, Any]:
    """A point the node makes at ``location`` turned so that its X (``key`` ``x_axis``) or Z
    (``z_axis``) runs along ``direction``; not turned for a direction of no length."""
    unit = _unit(direction)
    if unit is None or all(abs(value) <= _NEARLY_ZERO for value in direction):
        return _still(location)
    return {"location": list(location), key: unit, "scale": list(_UNIT_SCALE)}


def _layout_graph(value: object) -> tuple[Path, dict[str, Any]]:
    path, data = _source(value, "layout")
    read = _Reader("layout", path)
    placements = read.list(data, "placements", required=True)
    if not placements:
        raise ValueError(f"layout: {path} has no placements")
    content = data.get("content")
    if not isinstance(content, Mapping):
        raise read.fail("content", "expected each asset's static mesh (a layout exported for UE5)")
    meshes = cast(Mapping[str, object], content)
    instances: dict[str, list[dict[str, Any]]] = {}
    for index, item in enumerate(placements):
        where = f"placements[{index}]"
        placement = read.object(item, where)
        asset = read.string(placement, "asset", where)
        moved = read.transform(placement, where)
        _ = read.numbers(placement.get("cell"), 2, f"{where}.cell")
        mesh = meshes.get(asset)
        if not isinstance(mesh, str) or not mesh:
            raise read.fail(where, f"the asset {asset} has no static mesh in content")
        instances.setdefault(mesh.split(".")[0], []).append(_still(moved["location"], moved["rotation"], moved["scale"]))
    positions = [instance["location"] for listed in instances.values() for instance in listed]
    return path, {"count": len(placements), "branches": [{"kind": "placement", "attribute": "Mesh"}],
                  "expected": {mesh: len(listed) for mesh, listed in sorted(instances.items())},
                  "instances": dict(sorted(instances.items())), "volume": _volume(positions)}


def _columns(read: _Reader, data: Mapping[str, Any], count: int) -> dict[str, list[Any]]:
    """A points file's attributes, read as the node reads them: each a list of ``count`` strings
    (as its first value is), or of ``count`` finite numbers; ``Kind`` strings."""
    if "attributes" not in data:
        return {}
    attributes = data["attributes"]
    if not isinstance(attributes, Mapping):
        raise read.fail("attributes", "expected an object of lists")
    columns: dict[str, list[Any]] = {}
    for name, values in cast(Mapping[object, object], attributes).items():
        if not isinstance(name, str) or not _ATTRIBUTE.fullmatch(name):
            raise read.fail("attributes", f"{name} is not an attribute name (letters, digits and _, not starting with "
                                          "a digit)")
        if not isinstance(values, list) or len(cast(list[object], values)) != count:
            raise read.fail(f"attributes.{name}", f"expected {count} values, one per point")
        listed = cast(list[object], values)
        strings = not listed or isinstance(listed[0], str)
        if name == "Kind" and not strings:
            raise read.fail("attributes.Kind", "expected strings")
        for index, item in enumerate(listed):
            if strings and not isinstance(item, str):
                raise read.fail(f"attributes.{name}[{index}]", "expected a string, as the values before it")
            if not strings and _number(item) is None:
                raise read.fail(f"attributes.{name}[{index}]", "expected a finite number (only numbers or only strings)")
        columns[name] = cast(list[Any], listed)
    return columns


def _points_graph(value: object, meshes: Mapping[str, str]) -> tuple[Path, dict[str, Any]]:
    path, data = _source(value, "points")
    read = _Reader("points", path)
    rows = read.list(data, "points", required=True)
    if not rows:
        raise ValueError(f"points: {path} has no points")
    positions = [read.numbers(row, 3, f"points[{index}]") for index, row in enumerate(rows)]
    kinds = [str(kind) for kind in _columns(read, data, len(rows)).get("Kind", ["point"] * len(rows))]
    placed: dict[str, list[dict[str, Any]]] = {}
    for kind, position in zip(kinds, positions, strict=True):
        placed.setdefault(kind, []).append(_still(position))
    counts = {kind: len(listed) for kind, listed in placed.items()}
    branches = [{"kind": kind, "mesh": meshes.get(kind, FALLBACK_MESH)} for kind in sorted(counts)]
    return path, {"count": len(rows), "branches": branches, "expected": _expected(branches, counts),
                  "instances": _instances(branches, placed), "volume": _volume(positions)}


def _markers(read: _Reader, data: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Every gameplay marker, read as the node reads them (all kinds, spawned or not, in its order),
    as the point it makes, per kind: a ledge or vault at its middle turned X along it, a grapple point
    turned Z along its normal, a climbable wall at its box's centre, a tag as it is placed."""
    found: dict[str, list[dict[str, Any]]] = {kind: [] for kind in _MARKERS}
    for kind in ("ledge", "vault"):
        key = _MARKERS[kind]
        for index, item in enumerate(read.list(data, key, required=False)):
            where = f"{key}[{index}]"
            marker = read.object(item, where)
            _ = read.string(marker, "object", where)
            start, end = read.vector(marker, "start", where), read.vector(marker, "end", where)
            _ = read.vector(marker, "normal", where)
            if kind == "vault":
                _ = (read.number(marker, "height", where), read.number(marker, "depth", where))
            middle = [(a + b) / 2.0 for a, b in zip(start, end, strict=True)]
            found[kind].append(_along(middle, "x_axis", [b - a for a, b in zip(start, end, strict=True)]))
    for index, item in enumerate(read.list(data, "grapple_points", required=False)):
        where = f"grapple_points[{index}]"
        marker = read.object(item, where)
        position, normal = read.vector(marker, "position", where), read.vector(marker, "normal", where)
        _ = read.number(marker, "visible_from", where)
        found["grapple"].append(_along(position, "z_axis", normal))
    for index, item in enumerate(read.list(data, "climbable", required=False)):
        where = f"climbable[{index}]"
        marker = read.object(item, where)
        _ = (read.string(marker, "object", where), read.number(marker, "faces", where))
        low, high = read.vector(marker, "min", where), read.vector(marker, "max", where)
        found["climbable"].append(_still([(a + b) / 2.0 for a, b in zip(low, high, strict=True)]))
    for index, item in enumerate(read.list(data, "tags", required=False)):
        where = f"tags[{index}]"
        marker = read.object(item, where)
        _ = (read.string(marker, "object", where), read.string(marker, "kind", where))
        location = read.vector(marker, "location", where)
        rotation = read.rotation(marker, "rotation", where)
        found["tag"].append(_still(location, rotation, read.vector(marker, "scale", where)))
    return found


def _gameplay_graph(value: object, meshes: Mapping[str, str]) -> tuple[Path, dict[str, Any]]:
    path, data = _source(value, "gameplay")
    placed = _markers(_Reader("gameplay", path), data)
    spawned = [kind for kind in sorted(_MARKERS) if kind in meshes]
    counts = {kind: len(placed[kind]) for kind in spawned if placed[kind]}
    positions = [point["location"] for kind in counts for point in placed[kind]]
    if not counts:
        raise ValueError(f"gameplay: {path} has no markers of the kinds with a mesh ({', '.join(spawned)}); "
                         "meshes gives the others theirs")
    branches = [{"kind": kind, "mesh": meshes[kind]} for kind in sorted(counts)]
    return path, {"count": sum(counts.values()), "branches": branches, "expected": _expected(branches, counts),
                  "instances": _instances(branches, placed), "volume": _volume(positions)}


def plan(*, layout: str | Path | None = None, points: str | Path | None = None, gameplay: str | Path | None = None,
         assets: Sequence[str | Path] | None = None, meshes: Mapping[str, str] | None = None,
         name: str | None = None) -> dict[str, Any]:
    """
    What ``build`` will make of the files (module notes), with no Unreal: each is read and checked
    here, so that a bad one is refused before Unreal starts.

    :param layout: An ``AGENT_LAYOUT`` file for UE5 (``agent.export.export_layout``).
    :param points: An ``AGENT_POINTS`` file for UE5 (``agent.terrain.export_points``).
    :param gameplay: An ``AGENT_GAMEPLAY`` file for UE5 (``agent.gameplay.export_gameplay``).
    :param assets: The layout's meshes' exports (``agent.export.export_asset`` manifests, UE5 static
        meshes), whose import scripts run first; None: the meshes are in the project already.
    :param meshes: Kinds' static meshes (package paths, such as ``/Engine/BasicShapes/Cube``), over
        ``DEFAULT_MESHES``.
    :param name: The level's name (letters, digits and _); None: the first file's, made one.
    :return: ``name``, ``map`` (the level's package), ``folder``, ``assets`` (each export's
        ``manifest``, ``script`` and ``mesh``), ``timeout`` and ``graphs``: per file given, in the
        order layout, points, gameplay, its ``kind``, ``name``, ``path`` (the graph's package),
        ``label`` (its volume's), ``file``, ``format``, ``count`` (the points it spawns at),
        ``branches`` (each one's ``kind`` and its ``mesh``, or the ``attribute`` holding each point's),
        ``expected`` (instances per mesh package), ``instances`` (per mesh package each instance's
        ``location``, ``scale`` and ``rotation``, normalised, or for a ledge or vault ``x_axis`` and
        for a grapple point ``z_axis``: the unit direction the node turns X or Z along) and
        ``volume`` (``location`` and ``scale``).
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: If no file is given, or for a file that is missing, of another format or
        engine, holding nothing to spawn or malformed; for a bad name, mesh or asset export.
    """
    kind_meshes = _meshes(meshes)
    given = [(kind, value) for kind, value in (("layout", layout), ("points", points), ("gameplay", gameplay))
             if value is not None]
    if not given:
        raise ValueError("pass at least one of layout, points or gameplay: the files the graphs read")
    read: list[tuple[str, Path, dict[str, Any]]] = []
    for kind, value in given:
        if kind == "layout":
            path, graph = _layout_graph(value)
        elif kind == "points":
            path, graph = _points_graph(value, kind_meshes)
        else:
            path, graph = _gameplay_graph(value, kind_meshes)
        read.append((kind, path, graph))
    title = _name(name, read[0][1].stem)
    folder = f"{PCG_FOLDER}/{title}"
    graphs: list[dict[str, Any]] = []
    for kind, path, graph in read:
        form, _writer, suffix = _SOURCES[kind]
        graph_name = f"PCG_{title}_{suffix}"
        graphs.append({"kind": kind, "name": graph_name, "path": f"{folder}/{graph_name}", "label": f"{title}_{suffix}",
                       "file": str(path), "format": form, **graph})
    return {"name": title, "map": f"{folder}/{title}", "folder": folder, "assets": _assets(assets),
            "timeout": GENERATE_TIMEOUT, "graphs": graphs}


# --------------------------------------------------------------------------------------------
# The verdict


def evaluate(record: Mapping[str, Any], planned: Mapping[str, Any]) -> dict[str, Any]:
    """
    The record of a ``build`` run (``pcg_ue.py``'s: ``map``, ``errors`` and per graph name its
    ``generated``, ``meshes``, instances per mesh package, and ``transforms``, each instance's per
    mesh package) of what ``plan`` planned, judged (module notes): ``passed`` and ``checks``, a
    ``transforms.<kind>`` check's value the count of planned instances ``unmatched`` and the
    ``first`` of them. Needs neither Unreal nor Blender.
    """
    errors = _list(record.get("errors"))
    checks = [_check("made", errors or record.get("map"), planned.get("map"),
                     record.get("map") == planned.get("map") and not errors)]
    made = _mapping(record.get("graphs"))
    for graph in map(_mapping, _list(planned.get("graphs"))):
        got = _mapping(made.get(str(graph.get("name"))))
        expected = dict(_mapping(graph.get("expected")))
        meshes = dict(_mapping(got.get("meshes")))
        checks.append(_check(f"graph.{graph.get('kind')}", {"generated": got.get("generated"), "meshes": meshes}
                             if got else None, expected, got.get("generated") is True and meshes == expected))
        moved = _mapping(got.get("transforms"))
        unmatched = [{"mesh": mesh, **item} for mesh, wanted in _mapping(graph.get("instances")).items()
                     for item in _unmatched(_list(wanted), _list(moved.get(mesh)))]
        checks.append(_check(f"transforms.{graph.get('kind')}",
                             {"unmatched": len(unmatched), "first": unmatched[0] if unmatched else None},
                             {"unmatched": 0}, bool(got) and "transforms" in got and not unmatched))
    return {"passed": all(check["passed"] for check in checks), "checks": checks}


# --------------------------------------------------------------------------------------------
# The run


def _earlier(project_file: Path, planned: Mapping[str, Any]) -> list[Path]:
    """The files of an earlier build of ``planned`` in the project: its level's and its graphs'."""
    content = project_file.parent / "Content"
    packages = [(str(planned["map"]), ".umap"), *((str(graph["path"]), ".uasset") for graph in planned["graphs"])]
    return [content / f"{package.removeprefix('/Game/')}{suffix}" for package, suffix in packages]


def build(*, layout: str | Path | None = None, points: str | Path | None = None, gameplay: str | Path | None = None,
          assets: Sequence[str | Path] | None = None, meshes: Mapping[str, str] | None = None,
          name: str | None = None, project: str | Path | None = None, out: str | Path | None = None) -> dict[str, Any]:
    """
    Make ``/Game/PCG/<name>/<name>`` in Unreal with a generated PCG graph per file (module notes),
    judged (``evaluate``). Arguments are refused before Unreal starts. The level and its graphs are
    made afresh: the files of earlier ones at their paths (the level's ``.umap``, each graph's
    ``.uasset``, in the project's ``Content``) are deleted once the plugin has built and the
    engine's Zen is found running, just before Unreal starts; other files there stay. A call that
    stops before then deletes nothing and makes no ``out`` folder.

    :param layout: As ``plan``; so are ``points``, ``gameplay``, ``assets``, ``meshes`` and ``name``.
    :param project: The Unreal project's folder; None: ``roundtrip.DEFAULT_PROJECT``.
    :param out: The folder for ``pcg.json`` and the run's log; None: ``pcg/<name>`` beside the first
        file.
    :return: ``evaluate``'s ``passed`` and ``checks``, with ``map`` (the level's package), ``graphs``
        (each graph's package, by kind), ``log`` (the run's log, copied into ``out`` as
        ``pcg.log``) and ``path`` (``pcg.json``, which also holds the plan and the record).
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: As ``plan``.
    :raises RuntimeError: If the engine's own Zen server is not running or the plugin does not
        build.
    """
    planned = plan(layout=layout, points=points, gameplay=gameplay, assets=assets, meshes=meshes, name=name)
    for label, value in (("project", project), ("out", out)):
        if value is not None and not isinstance(cast(object, value), (str, Path)):
            raise TypeError(f"{label} must be a folder, not {type(value).__name__}")
    first = Path(str(planned["graphs"][0]["file"]))
    folder = Path(out).expanduser().resolve() if out is not None else first.parent / "pcg" / str(planned["name"])
    scratch = Path(tempfile.mkdtemp(prefix="agent_pcg_"))
    try:
        spec, listing = scratch / "spec.json", scratch / "pcg.json"
        _ = spec.write_text(json.dumps(planned, indent=1), encoding="utf-8")
        with gpu.lock("unreal"):
            gym._unload_critic()  # pyright: ignore[reportPrivateUsage]  (the gym's courtesy to the critic, the same worker)
            project_file = ue.make_project(Path(project or roundtrip.DEFAULT_PROJECT).expanduser(),
                                           plugins=(roundtrip.PLUGIN,))
            gym._build(project_file)  # pyright: ignore[reportPrivateUsage]  (the same plugin, the same retry)
            ue._need_zen()  # pyright: ignore[reportPrivateUsage]  (run_script's own check, made before the deletes)
            # Deleted as files, Unreal not running: in 5.9 the editor's own delete of a level holding
            # PCG volumes unloads it but leaves its file (the gap list 6 decisions document, Task 163).
            # Only once nothing is left that can stop the run before Unreal starts.
            for earlier in _earlier(project_file, planned):
                earlier.unlink(missing_ok=True)
            run = ue.run_script(project_file, HERE / "pcg_ue.py", args={"spec": str(spec), "out": str(listing)},
                                render=True, cvars=gym.CVARS)
        folder.mkdir(parents=True, exist_ok=True)
        kept = folder / "pcg.log"
        if run.log.is_file():
            _ = shutil.copyfile(run.log, kept)
        log = str(kept if kept.is_file() else run.log)
        record = _readback(listing, run)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    verdict = evaluate(record, planned)
    result = {**verdict, "map": planned["map"], "log": log,
              "graphs": {str(graph["kind"]): str(graph["path"]) for graph in planned["graphs"]}}
    report = folder / PCG_FILE
    _ = report.write_text(json.dumps({"format": PCG_FORMAT, "version": 1, "plan": planned, **result,
                                      "readback": record}, indent=1) + "\n", encoding="utf-8")
    return {**result, "path": str(report)}
