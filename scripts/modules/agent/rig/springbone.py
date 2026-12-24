# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Spring bones for hair, cloth strips and tails: collision capsules fitted to the body
(``fit_capsules``), spring settings on bone chains (``set_spring``), their export for game
engines (``export_springbones``: VRMC_springBone 1.0, or UE axes and units) and a preview
simulation with the VRM algorithm (``simulate_springs``).

Colliders and springs live on the armature object, as JSON in ``armature["agent_colliders"]``
and ``armature["agent_springs"]``.
"""

from __future__ import annotations

import itertools
import json
import math
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Quaternion, Vector

from .._numbers import finite, number, shown, whole
from .._result import returns
from ..export.engines import EXPORT_SETTINGS, to_engine
from .builder import _editing, _object_mode  # pyright: ignore[reportPrivateUsage]

__all__ = (
    "Capsule",
    "SpringSettings",
    "clear_colliders",
    "clear_springs",
    "export_springbones",
    "fit_capsules",
    "set_colliders",
    "set_spring",
    "simulate_springs",
)

Array = npt.NDArray[np.float64]

_COLLIDERS = "agent_colliders"
_SPRINGS = "agent_springs"
_MAX_NAME = 63  # Bone names hold 63 bytes.
# Blender (x, y, z) -> glTF (x, z, -y): the glTF exporter's +Y-up conversion. It conjugates every
# node's transform by it, so vectors in a bone's local space convert the same way.
_GLTF = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


_LAST_FRAME = 1048574  # Blender's last frame: the most frames to simulate


@dataclass
class Capsule:
    """A collision capsule in its bone's rest space (Y along the bone, armature units): the
    segment ``head``-``tail`` swept by ``radius``; a sphere when they are the same point."""

    bone: str
    radius: float
    head: Vector
    tail: Vector


@dataclass
class SpringSettings:
    """VRM spring-bone settings, shared by a chain's joints. ``gravity_dir`` is in world space;
    ``hit_radius`` (the joints' collision radius) in armature units."""

    stiffness: float = 1.0
    drag: float = 0.4
    gravity_power: float = 0.0
    gravity_dir: tuple[float, float, float] = (0.0, 0.0, -1.0)
    hit_radius: float = 0.02


def _armature(obj: bpy.types.Object) -> bpy.types.Armature:
    if not isinstance(obj.data, bpy.types.Armature):
        raise TypeError(f"{obj.name!r} is not an armature object (type {obj.type})")
    return obj.data


def _load(armature_obj: bpy.types.Object, prop: str) -> list[dict[str, Any]]:
    text = armature_obj.get(prop)
    return json.loads(text) if isinstance(text, str) else []


def _capsules(armature_obj: bpy.types.Object) -> list[Capsule]:
    return [Capsule(c["bone"], c["radius"], Vector(c["head"]), Vector(c["tail"]))
            for c in _load(armature_obj, _COLLIDERS)]


def _check_bones(armature_obj: bpy.types.Object, names: Sequence[str]) -> None:
    data = _armature(armature_obj)
    unknown = sorted({n for n in names if n not in data.bones})
    if unknown:
        raise ValueError(f"{armature_obj.name!r} has no bones {', '.join(unknown)}")


def set_colliders(armature_obj: bpy.types.Object, capsules: Sequence[Capsule]) -> None:
    """
    Store collision capsules on the armature, replacing the colliders of their bones (a bone
    may have several).

    :raises TypeError: For a non-armature.
    :raises ValueError: For unknown bones, a radius not above 0 or non-finite points.
    """
    _check_bones(armature_obj, [c.bone for c in capsules])
    for c in capsules:
        if not (finite(c.radius) and c.radius > 0.0):
            raise ValueError(f"capsule of {c.bone!r}: radius must be above 0, not {shown(c.radius)}")
        if not all(finite(x) for x in (*c.head.to_tuple(), *c.tail.to_tuple())):
            raise ValueError(f"capsule of {c.bone!r}: points must be finite")
    _store_colliders(armature_obj, capsules, {c.bone for c in capsules})


def _store_colliders(armature_obj: bpy.types.Object, capsules: Sequence[Capsule], replaced: set[str]) -> None:
    kept = [c for c in _capsules(armature_obj) if c.bone not in replaced]
    armature_obj[_COLLIDERS] = json.dumps([
        {"bone": c.bone, "radius": c.radius, "head": list(c.head.to_tuple()), "tail": list(c.tail.to_tuple())}
        for c in [*kept, *capsules]])


def clear_colliders(armature_obj: bpy.types.Object, bones: Sequence[str] | None = None) -> int:
    """
    Remove the colliders of ``bones`` (by name, whether or not the bones still exist), or all.

    :return: How many were removed.
    :raises TypeError: For a non-armature.
    """
    _armature(armature_obj)
    before = _capsules(armature_obj)
    gone = {c.bone for c in before} if bones is None else set(bones)
    _store_colliders(armature_obj, [], gone)
    return len(before) - len(_capsules(armature_obj))


def fit_capsules(
    mesh_obj: bpy.types.Object,
    armature_obj: bpy.types.Object,
    bones: Sequence[str] | None = None,
    *,
    weight_threshold: float = 0.5,
    radius_percentile: float = 60.0,
) -> list[Capsule]:
    """
    Fit a collision capsule to each bone's part of the skinned ``mesh_obj`` (at rest) and store
    them (``set_colliders``).

    A bone's part is the vertices it weighs at least ``weight_threshold``; in the bone's rest
    space the capsule's axis runs along the bone (Y) through their median, its radius is the
    ``radius_percentile`` of their distances from the axis, and it spans them lengthwise.

    :param bones: Default: the deform bones that are not in springs, skipping bones with fewer
        than 4 vertices (whose old capsules are removed).
    :raises TypeError: If the objects are not a mesh and an armature.
    :raises ValueError: For unknown bones, a named bone with fewer than 4 vertices, or a bad
        threshold or percentile.
    """
    if not isinstance(mesh_obj.data, bpy.types.Mesh):
        raise TypeError(f"{mesh_obj.name!r} is not a mesh object (type {mesh_obj.type})")
    data = _armature(armature_obj)
    if not 0.0 < weight_threshold <= 1.0:
        raise ValueError(f"weight_threshold must be in (0, 1], not {weight_threshold}")
    if not 0.0 <= radius_percentile <= 100.0:
        raise ValueError(f"radius_percentile must be in [0, 100], not {radius_percentile}")
    explicit = bones is not None
    if bones is not None:
        names = list(bones)
        _check_bones(armature_obj, names)
    else:
        springy = {j for s in _load(armature_obj, _SPRINGS) for j in s["joints"]}
        names = [b.name for b in data.bones if b.use_deform and b.name not in springy]
    capsules = _fit(mesh_obj, armature_obj, names, weight_threshold, radius_percentile, explicit=explicit)
    # Bones fitted or skipped alike lose their old capsules: the colliders match the mesh now.
    _store_colliders(armature_obj, capsules, set(names))
    return capsules


def _part_weights(mesh_obj: bpy.types.Object, parts: Sequence[tuple[str, Sequence[str]]]) -> tuple[Array, Array]:
    """
    The skinned ``mesh_obj``'s vertices in world space at rest, and each part's weight on each of
    them (a column per part ``(bone, bones)``: its bones' weights added).
    """
    mesh = cast(bpy.types.Mesh, mesh_obj.data)
    count = len(mesh.vertices)
    local = np.zeros(count * 3)
    mesh.vertices.foreach_get("co", local)
    m = np.array(mesh_obj.matrix_world)
    world = local.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
    columns: dict[str, list[int]] = {}
    for k, (_, weighing) in enumerate(parts):
        for name in weighing:
            columns.setdefault(name, []).append(k)
    group_columns = {g.index: columns[g.name] for g in mesh_obj.vertex_groups if g.name in columns}
    weights = np.zeros((count, len(parts)))
    for v in mesh.vertices:
        for element in v.groups:
            for k in group_columns.get(element.group, ()):
                weights[v.index, k] += element.weight
    return world, weights


def _fit(mesh_obj: bpy.types.Object, armature_obj: bpy.types.Object, names: Sequence[str],
         weight_threshold: float, radius_percentile: float, *, explicit: bool) -> list[Capsule]:
    """
    The capsules ``fit_capsules`` fits to ``names``' parts of the skinned ``mesh_obj``; nothing is
    stored. A bone with fewer than 4 vertices, or all on its axis, raises with ``explicit`` and is
    skipped without.
    """
    data = _armature(armature_obj)
    world, weights = _part_weights(mesh_obj, [(name, (name,)) for name in names])
    capsules: list[Capsule] = []
    for k, name in enumerate(names):
        chosen = weights[:, k] >= weight_threshold
        if int(chosen.sum()) < 4:
            if explicit:
                raise ValueError(f"bone {name!r} weighs fewer than 4 vertices {weight_threshold} or more")
            continue
        frame = np.array(armature_obj.matrix_world @ data.bones[name].matrix_local)
        points = (world[chosen] - frame[:3, 3]) @ np.linalg.inv(frame[:3, :3]).T
        cx, cz = float(np.median(points[:, 0])), float(np.median(points[:, 2]))
        radius = float(np.percentile(np.hypot(points[:, 0] - cx, points[:, 2] - cz), radius_percentile))
        if radius <= 1e-6:
            if explicit:
                raise ValueError(f"bone {name!r}'s vertices are all on its axis")
            continue
        y0, y1 = float(points[:, 1].min()), float(points[:, 1].max())
        ends = (y0 + radius, y1 - radius) if y1 - y0 > 2.0 * radius else ((y0 + y1) / 2.0,) * 2
        capsules.append(Capsule(name, radius, Vector((cx, ends[0], cz)), Vector((cx, ends[1], cz))))
    return capsules


def _settings(settings: SpringSettings) -> dict[str, Any]:
    gravity = np.array(settings.gravity_dir, dtype=np.float64)
    values = (settings.stiffness, settings.drag, settings.gravity_power, settings.hit_radius)
    if gravity.shape != (3,) or not (np.isfinite(gravity).all() and all(finite(v) for v in values)):
        raise ValueError(f"spring settings must be finite, with a 3D gravity_dir: {settings}")
    if min(settings.stiffness, settings.gravity_power, settings.hit_radius) < 0.0:
        raise ValueError(f"stiffness, gravity_power and hit_radius must not be negative: {settings}")
    if not 0.0 <= settings.drag <= 1.0:
        raise ValueError(f"drag must be in [0, 1], not {settings.drag}")
    length = float(np.linalg.norm(gravity))
    if length < 1e-9:
        raise ValueError("gravity_dir is zero")
    return {"stiffness": settings.stiffness, "drag": settings.drag, "gravity_power": settings.gravity_power,
            "gravity_dir": (gravity / length).tolist(), "hit_radius": settings.hit_radius}


def set_spring(
    armature_obj: bpy.types.Object,
    bones: Sequence[str],
    settings: SpringSettings,
    *,
    name: str | None = None,
) -> list[str]:
    """
    Make the chain ``bones`` (root first, each the child of the one before) a spring with
    ``settings``, colliding with all of the armature's colliders. Springs with the same name or
    sharing a bone with it are replaced.

    As in VRM, a spring's last joint only marks where the chain ends, so a tip bone
    ``<last bone>_tip`` (not deforming, continuing the last bone for half its length) is added
    unless there is one; the spring's joints are the bones and the tip.

    :param name: Default: the first bone's name.
    :return: The joints, root first.
    :raises TypeError: For a non-armature.
    :raises ValueError: For no or unknown bones, bones that are not a chain, bad settings, or a
        tip bone name that is too long or taken by a bone that is not the last bone's child.
    """
    data = _armature(armature_obj)
    chain = list(bones)
    if not chain:
        raise ValueError("no bones")
    _check_bones(armature_obj, chain)
    for parent, child in itertools.pairwise(chain):
        actual = data.bones[child].parent
        if actual is None or actual.name != parent:
            raise ValueError(f"{child!r} is not a child of {parent!r}: the bones must be a chain")
    values = _settings(settings)
    for parent, child in itertools.pairwise(chain):
        if (data.bones[child].head_local - data.bones[parent].head_local).length < 1e-6:
            raise ValueError(f"{child!r} starts where {parent!r} does: a spring joint needs length")
    tip = f"{chain[-1]}_tip"
    if len(tip.encode()) > _MAX_NAME:
        raise ValueError(f"the tip bone name {tip!r} would be longer than {_MAX_NAME} bytes")
    if tip in data.bones:
        tip_parent = data.bones[tip].parent
        if tip_parent is None or tip_parent.name != chain[-1]:
            raise ValueError(f"bone {tip!r} exists but is not a child of {chain[-1]!r}")
    else:
        with _object_mode(), _editing(armature_obj) as editing:
            last = editing.edit_bones[chain[-1]]
            bone = editing.edit_bones.new(tip)
            bone.head = last.tail
            bone.tail = last.tail + (last.tail - last.head) * 0.5
            bone.roll = last.roll
            bone.parent = last
            bone.use_connect = True
            bone.use_deform = False
            for collection in last.collections:
                collection.assign(bone)
    joints = [*chain, tip]
    spring_name = name if name is not None else chain[0]
    springs = [s for s in _load(armature_obj, _SPRINGS)
               if s["name"] != spring_name and not set(s["joints"]) & set(joints)]
    springs.append({"name": spring_name, "joints": joints, **values})
    armature_obj[_SPRINGS] = json.dumps(springs)
    return joints


def clear_springs(armature_obj: bpy.types.Object, names: Sequence[str] | None = None) -> int:
    """
    Remove the springs called ``names``, or all (their tip bones stay).

    :return: How many were removed.
    :raises TypeError: For a non-armature.
    """
    _armature(armature_obj)
    springs = _load(armature_obj, _SPRINGS)
    kept = [] if names is None else [s for s in springs if s["name"] not in set(names)]
    armature_obj[_SPRINGS] = json.dumps(kept)
    return len(springs) - len(kept)


def _springs(armature_obj: bpy.types.Object) -> list[dict[str, Any]]:
    springs = _load(armature_obj, _SPRINGS)
    data = _armature(armature_obj)
    for s in springs:
        gone = [j for j in s["joints"] if j not in data.bones]
        if gone:
            raise ValueError(f"spring {s['name']!r} uses bones that are gone: {', '.join(gone)} "
                             "(see clear_springs)")
    return springs


def _check_collider_bones(armature_obj: bpy.types.Object, capsules: Sequence[Capsule]) -> None:
    data = _armature(armature_obj)
    gone = sorted({c.bone for c in capsules if c.bone not in data.bones})
    if gone:
        raise ValueError(f"colliders of bones that are gone: {', '.join(gone)} (see clear_colliders)")


def _point(matrix: Array, p: Vector) -> Array:
    return matrix[:3, :3] @ np.array(p.to_tuple()) + matrix[:3, 3]


#: A GLB's chunk types (glTF 2.0, "Binary glTF Layout").
_GLB_JSON, _GLB_MAGIC = 0x4E4F534A, b"glTF"
_VRMC = "VRMC_springBone"


def _read_gltf(path: Path) -> tuple[dict[str, Any], bytes | None]:
    """A ``.gltf`` file's JSON, or a GLB's JSON chunk and every byte after it (None for ``.gltf``)."""
    try:
        raw = path.read_bytes()
    except OSError as ex:
        raise ValueError(f"into_gltf: cannot read {str(path)!r}: {ex}") from ex
    rest: bytes | None = None
    try:
        if raw[:4] == _GLB_MAGIC:
            if len(raw) < 20:
                raise ValueError("it is cut short")
            version, length = struct.unpack_from("<II", raw, 4)
            size, kind = struct.unpack_from("<II", raw, 12)
            if version != 2 or length != len(raw) or kind != _GLB_JSON or 20 + size > len(raw):
                raise ValueError("its header or JSON chunk is not glTF 2.0's")
            loaded = cast(object, json.loads(raw[20:20 + size]))
            rest = raw[20 + size:]
        else:
            loaded = cast(object, json.loads(raw.decode("utf-8")))
    except (ValueError, UnicodeDecodeError, struct.error) as ex:
        raise ValueError(f"into_gltf: {str(path)!r} is not a glTF 2.0 file ({ex})") from ex
    if not isinstance(loaded, dict) or not cast(dict[str, Any], loaded).get("asset"):
        raise ValueError(f"into_gltf: {str(path)!r} is not a glTF 2.0 file (no asset)")
    return cast(dict[str, Any], loaded), rest


def _write_gltf(path: Path, document: Mapping[str, Any], rest: bytes | None) -> None:
    """Write ``document`` back: a GLB's JSON chunk padded with spaces to 4 bytes, ``rest`` as it was."""
    if rest is None:
        path.write_text(json.dumps(document, indent=2), encoding="utf-8")
        return
    chunk = json.dumps(document, separators=(",", ":")).encode("utf-8")
    chunk += b" " * (-len(chunk) % 4)
    path.write_bytes(_GLB_MAGIC + struct.pack("<II", 2, 20 + len(chunk) + len(rest))
                     + struct.pack("<II", len(chunk), _GLB_JSON) + chunk + rest)


def _gltf_nodes(document: Mapping[str, Any]) -> dict[str, int]:
    """Node index by name, a skin's joints first (a mesh node may share a bone's name)."""
    nodes = cast(list[dict[str, Any]], document.get("nodes") or [])
    skins = cast(list[dict[str, Any]], document.get("skins") or [])
    joints = [int(j) for skin in skins for j in cast(list[int], skin.get("joints") or [])]
    index: dict[str, int] = {}
    for i in [*joints, *range(len(nodes))]:
        name = nodes[i].get("name") if 0 <= i < len(nodes) else None
        if isinstance(name, str):
            index.setdefault(name, i)
    return index


def _vrmc(springs: Sequence[Mapping[str, Any]], capsules: Sequence[Capsule], node: Mapping[str, int]
          ) -> dict[str, Any]:
    """The ``VRMC_springBone`` 1.0 object, each bone's node index from ``node``."""
    colliders: list[dict[str, Any]] = []
    for c in capsules:
        offset = (_GLTF @ np.array(c.head.to_tuple())).tolist()
        if (c.tail - c.head).length < 1e-9:
            shape: dict[str, Any] = {"sphere": {"offset": offset, "radius": c.radius}}
        else:
            shape = {"capsule": {"offset": offset, "radius": c.radius,
                                 "tail": (_GLTF @ np.array(c.tail.to_tuple())).tolist()}}
        colliders.append({"node": node[c.bone], "shape": shape})
    return {
        "specVersion": "1.0",
        "colliders": colliders,
        "colliderGroups": [{"name": "all", "colliders": list(range(len(colliders)))}] if colliders else [],
        "springs": [{
            "name": s["name"],
            "joints": [{"node": node[j], "hitRadius": s["hit_radius"], "stiffness": s["stiffness"],
                        "gravityPower": s["gravity_power"], "gravityDir": (_GLTF @ np.array(s["gravity_dir"])).tolist(),
                        "dragForce": s["drag"]} for j in s["joints"]],
            "colliderGroups": [0] if colliders else [],
        } for s in springs],
    }


@returns("colliders", "springs",  # VRMC_springBone, or AGENT_UE:
          optional=("specVersion", "colliderGroups", "agent_nodes", "format", "version", "conventions"))
def export_springbones(armature_obj: bpy.types.Object, filepath: str | Path | None, *,
                       format: str = "VRMC_springBone", into_gltf: str | Path | None = None) -> dict[str, Any]:
    """
    Write the armature's springs and colliders as JSON, and return the same data.

    - ``"VRMC_springBone"``: the VRMC_springBone 1.0 extension's object (``specVersion``,
      ``colliders``, ``colliderGroups``, ``springs``), plus ``agent_nodes``: the bone names in
      node-index order, to remap the indices to the glTF file's nodes by name. Shapes are in
      each bone's local space and ``gravityDir`` in world space, both in glTF's Y-up axes, as
      Blender's glTF exporter writes the bones. Every spring collides with every collider.
    - ``"AGENT_UE"``: the same content for Unreal, by bone name, in armature (component) space
      at rest, in UE's axes (Blender (x, y, z) = UE (x, -y, z)) and centimetres (armature units
      times 100). Stiffness and gravity power stay as in Blender (armature units per second): a
      consumer in centimetres multiplies them by 100, as the BlenderAgentRuntime plugin's node
      does (``conventions["rates"]``).

    With ``into_gltf`` (a ``.gltf`` file or a GLB), the ``VRMC_springBone`` object goes into that
    file, in place: its node indices are the file's nodes of the same names (no
    ``agent_nodes``), it replaces any in the file's ``extensions``, and ``extensionsUsed`` lists
    it. A GLB's binary chunk is kept byte for byte. ``filepath`` may then be None: no JSON file.
    A deform-only export leaves out bones that deform nothing, such as springs' tips:
    ``agent.export.export_asset(springs=True)`` keeps them.

    :raises TypeError: For a non-armature, a ``filepath`` or ``into_gltf`` that is not a path,
        or no ``filepath`` without ``into_gltf``.
    :raises ValueError: For an unknown format, springs or colliders whose bones are gone, or
        with ``into_gltf``: another format, a file that is not glTF 2.0, or bones it has no node
        for.
    """
    data = _armature(armature_obj)
    for name, path in (("filepath", filepath), ("into_gltf", into_gltf)):
        if path is not None and not isinstance(cast(object, path), (str, Path)):  # MCP callers send any JSON type
            raise TypeError(f"{name} must be a path, not {shown(path)}")
    if filepath is None and into_gltf is None:
        raise TypeError("filepath must be a path (or None with into_gltf)")
    if format not in (_VRMC, "AGENT_UE"):
        raise ValueError(f"format must be 'VRMC_springBone' or 'AGENT_UE', not {format!r}")
    if into_gltf is not None and format != _VRMC:
        raise ValueError(f"into_gltf: only the VRMC_springBone format goes into a glTF file, not {format!r}")
    springs = _springs(armature_obj)
    capsules = _capsules(armature_obj)
    _check_collider_bones(armature_obj, capsules)
    result: dict[str, Any]
    if into_gltf is not None:
        gltf = Path(into_gltf)
        document, rest = _read_gltf(gltf)
        nodes = _gltf_nodes(document)
        wanted = [*(c.bone for c in capsules), *(j for s in springs for j in s["joints"])]
        missing = sorted({bone for bone in wanted if bone not in nodes})
        if missing:
            raise ValueError(f"into_gltf: {str(gltf)!r} has no nodes for bones {', '.join(missing)} (a deform-only "
                             "export leaves out bones that deform nothing; export_asset(springs=True) keeps them)")
        result = _vrmc(springs, capsules, nodes)
        extensions = cast(dict[str, Any], document.setdefault("extensions", {}))
        extensions[_VRMC] = result
        used = cast(list[str], document.setdefault("extensionsUsed", []))
        if _VRMC not in used:
            used.append(_VRMC)
        _write_gltf(gltf, document, rest)
    elif format == _VRMC:
        bones = [b.name for b in data.bones]
        result = {**_vrmc(springs, capsules, {name: i for i, name in enumerate(bones)}), "agent_nodes": bones}
    else:
        engine = to_engine("UE5")  # every file for an engine converts through it
        per_meter = float(EXPORT_SETTINGS["UE5"]["per_meter"])

        def rest_matrix(bone: str) -> Array:
            return np.array(data.bones[bone].matrix_local)

        def direction(world: Sequence[float]) -> list[float]:
            v = (engine / per_meter) @ np.array(world)
            return (v / np.linalg.norm(v)).tolist()

        result = {
            "format": "AGENT_UE",
            "version": 1,
            "conventions": {
                "space": "armature (component) space at rest, UE axes: Blender (x, y, z) = UE (x, -y, z)",
                "units": "centimetres (armature units x 100)",
                "gravity_dir": "unit vector in UE world axes",
                "rates": "stiffness and gravity_power as in Blender, armature units per second: x 100 for centimetres",
            },
            "colliders": [{"bone": c.bone, "radius": c.radius * per_meter,
                           "head": (engine @ _point(rest_matrix(c.bone), c.head)).tolist(),
                           "tail": (engine @ _point(rest_matrix(c.bone), c.tail)).tolist()} for c in capsules],
            "springs": [{"name": s["name"], "bones": s["joints"], "stiffness": s["stiffness"], "drag": s["drag"],
                         "gravity_power": s["gravity_power"], "gravity_dir": direction(s["gravity_dir"]),
                         "hit_radius": s["hit_radius"] * per_meter} for s in springs],
        }
    if filepath is not None:
        Path(filepath).write_text(json.dumps(result, indent=2))
    return result


def _closest_on_segment(p: Array, a: Array, b: Array) -> Array:
    axis = b - a
    length2 = float(axis @ axis)
    t = 0.0 if length2 < 1e-18 else min(1.0, max(0.0, float((p - a) @ axis) / length2))
    return a + t * axis


def _rotation(m: Matrix) -> Quaternion:
    return m.to_quaternion().normalized()


class _Chain:
    """One spring's state through the simulation, in armature space."""

    joints: list[str]
    stiffness: float
    drag: float
    hit: float
    gravity: Array
    parent: str | None
    relative: list[Matrix]
    axis: list[Array]
    length: list[float]
    current: list[Array]
    previous: list[Array]

    def __init__(self, armature_obj: bpy.types.Object, spring: dict[str, Any]) -> None:
        data = _armature(armature_obj)
        self.joints = spring["joints"]
        self.stiffness = spring["stiffness"]
        self.drag = spring["drag"]
        self.hit = spring["hit_radius"]
        to_armature = _rotation(armature_obj.matrix_world.to_3x3()).inverted()
        self.gravity = np.array((to_armature @ Vector(spring["gravity_dir"])).to_tuple()) * spring["gravity_power"]
        rest = [data.bones[j].matrix_local.copy() for j in self.joints]
        parent = data.bones[self.joints[0]].parent
        self.parent = parent.name if parent is not None else None
        # Each joint's rest matrix relative to its parent's (the first: to its non-spring parent).
        self.relative = [(parent.matrix_local.inverted() @ rest[0]) if parent is not None else rest[0]]
        self.relative += [rest[i - 1].inverted() @ rest[i] for i in range(1, len(rest))]
        # Each simulated joint's tail (the next joint's head) in its own rest space.
        self.axis = []
        self.length = []
        for i in range(len(rest) - 1):
            tail = np.array((rest[i].inverted() @ rest[i + 1].translation).to_tuple())
            length = float(np.linalg.norm(tail))
            if length < 1e-6:
                raise ValueError(f"spring {spring['name']!r}: {self.joints[i + 1]!r} starts where "
                                 f"{self.joints[i]!r} does")
            self.length.append(length)
            self.axis.append(tail / length)
        self.current = []
        self.previous = []

    def step(self, pose: bpy.types.Pose, dt: float, external: Array,
             colliders: Sequence[tuple[Array, Array, float]]) -> tuple[float, float, list[Quaternion]]:
        """Advance one step; return the deepest penetration, the largest angle from rest
        (radians) and each joint's local rotation."""
        frame = (pose.bones[self.parent].matrix if self.parent is not None else Matrix.Identity(4)) @ self.relative[0]
        first = not self.current
        penetration = angle = 0.0
        local: list[Quaternion] = []
        for i, length in enumerate(self.length):
            head = np.array(frame.translation.to_tuple())
            rest_rotation = _rotation(frame.to_3x3())
            rest_dir = np.array((rest_rotation @ Vector(self.axis[i].tolist())).to_tuple())
            if first:
                self.current.append(head + rest_dir * length)
                self.previous.append(self.current[i].copy())
            inertia = (self.current[i] - self.previous[i]) * (1.0 - self.drag)
            tail = self.current[i] + inertia + rest_dir * self.stiffness * dt + (self.gravity * dt + external)
            tail = self._constrain(head, tail, length, rest_dir, colliders)
            for a, b, radius in colliders:
                reach = radius + self.hit
                penetration = max(penetration, reach - float(np.linalg.norm(tail - _closest_on_segment(tail, a, b))))
            self.previous[i], self.current[i] = self.current[i], tail
            direction = (tail - head) / length
            turn = Vector(rest_dir.tolist()).rotation_difference(Vector(direction.tolist()))
            # atan2 rather than acos of the dot product, which loses small angles to rounding.
            angle = max(angle, math.atan2(float(np.linalg.norm(np.cross(rest_dir, direction))),
                                          float(rest_dir @ direction)))
            local.append(rest_rotation.inverted() @ turn @ rest_rotation)
            posed = Matrix.LocRotScale(head.tolist(), turn @ rest_rotation, None)
            if i + 1 < len(self.relative):
                frame = posed @ self.relative[i + 1]
        return penetration, angle, local

    def _constrain(self, head: Array, tail: Array, length: float, rest_dir: Array,
                   colliders: Sequence[tuple[Array, Array, float]]) -> Array:
        """Keep the bone's length and its tail out of the colliders."""
        def at_length(p: Array) -> Array:
            offset = p - head
            norm = float(np.linalg.norm(offset))
            return head + (offset / norm if norm > 1e-12 else rest_dir) * length

        tail = at_length(tail)
        # A capsule's closest point moves as the tail does: a few rounds settle it.
        for _ in range(4):
            moved = False
            for a, b, radius in colliders:
                closest = _closest_on_segment(tail, a, b)
                reach = radius + self.hit
                if float(np.linalg.norm(tail - closest)) < reach - 1e-9:
                    tail = _out_of_sphere(head, length, tail, closest, reach, rest_dir)
                    moved = True
            if not moved:
                break
        return tail


def _out_of_sphere(head: Array, length: float, tail: Array, center: Array, reach: float, fallback: Array) -> Array:
    """The point nearest ``tail`` that is ``length`` from ``head`` and ``reach`` from ``center``
    (on the circle where the two spheres cut), or, if they do not cut, the tail pushed straight
    out of the second and put back at its length."""
    axis = center - head
    distance = float(np.linalg.norm(axis))
    if distance < 1e-12 or distance >= length + reach or distance <= abs(length - reach):
        away = tail - center
        norm = float(np.linalg.norm(away))
        pushed = center + (away / norm if norm > 1e-12 else fallback) * reach
        offset = pushed - head
        norm = float(np.linalg.norm(offset))
        return head + (offset / norm if norm > 1e-12 else fallback) * length
    u = axis / distance
    along = (distance**2 + length**2 - reach**2) / (2.0 * distance)
    radius = math.sqrt(max(length**2 - along**2, 0.0))
    side = (tail - head) - float((tail - head) @ u) * u
    if float(np.linalg.norm(side)) < 1e-12:
        side = fallback - float(fallback @ u) * u
    if float(np.linalg.norm(side)) < 1e-12:
        side = np.cross(u, (1.0, 0.0, 0.0) if abs(u[0]) < 0.9 else (0.0, 1.0, 0.0))
    return head + u * along + side / float(np.linalg.norm(side)) * radius


def _key_rotation(pose_bone: bpy.types.PoseBone, rotation: Quaternion, frame: float) -> None:
    mode = pose_bone.rotation_mode
    if mode == 'QUATERNION':
        pose_bone.rotation_quaternion = rotation
        path = "rotation_quaternion"
    elif mode == 'AXIS_ANGLE':
        axis, angle = rotation.to_axis_angle()
        pose_bone.rotation_axis_angle.foreach_set((angle, *axis.to_tuple()))
        path = "rotation_axis_angle"
    else:
        pose_bone.rotation_euler = rotation.to_euler(mode, pose_bone.rotation_euler)
        path = "rotation_euler"
    pose_bone.keyframe_insert(path, frame=frame, group=pose_bone.name)


def _channelbag(animation: bpy.types.AnimData) -> Any:
    """The active action's channels for this ID (Blender's layered actions), if any."""
    from bpy_extras import anim_utils

    if animation.action is None or animation.action_slot is None:
        return None
    return anim_utils.action_get_channelbag_for_slot(animation.action, animation.action_slot)


def _bake(armature_obj: bpy.types.Object, keys: Sequence[tuple[float, str, Quaternion]], joints: set[str]) -> str:
    """Key the spring joints' rotations into a new active action ``SpringBake``: a copy of the
    current action without the joints' rotation curves, so the body animation stays. On failure
    the armature's animation and pose are as before."""
    pose = armature_obj.pose
    assert pose is not None
    created = armature_obj.animation_data is None
    animation = armature_obj.animation_data or armature_obj.animation_data_create()
    assert animation is not None
    source = animation.action
    saved: dict[str, tuple[Quaternion, Any, list[float]]] = {}
    for j in joints:
        axis_angle = [0.0] * 4
        pose.bones[j].rotation_axis_angle.foreach_get(axis_angle)
        saved[j] = (pose.bones[j].rotation_quaternion.copy(), pose.bones[j].rotation_euler.copy(), axis_angle)
    action = source.copy() if source is not None else bpy.data.actions.new("SpringBake")
    assert isinstance(action, bpy.types.Action)
    try:
        action.name = "SpringBake"
        animation.action = action
        bag = _channelbag(animation)
        if bag is not None:  # An earlier bake's keys would mix in.
            paths = {f'pose.bones["{bpy.utils.escape_identifier(j)}"].{channel}' for j in joints
                     for channel in ("rotation_quaternion", "rotation_euler", "rotation_axis_angle")}
            for curve in [c for c in bag.fcurves if c.data_path in paths]:
                bag.fcurves.remove(curve)
        for frame, joint, q in keys:
            _key_rotation(pose.bones[joint], q, frame)
    except Exception:
        animation.action = source
        bpy.data.actions.remove(action)
        if created:
            armature_obj.animation_data_clear()
        for j, (quaternion, euler, axis_angle) in saved.items():
            pose.bones[j].rotation_quaternion, pose.bones[j].rotation_euler = quaternion, euler
            pose.bones[j].rotation_axis_angle.foreach_set(axis_angle)
        raise
    return action.name


@returns("max_penetration", "max_angle_from_rest", "tips", "action")
def simulate_springs(
    armature_obj: bpy.types.Object,
    *,
    frames: int = 120,
    fps: float | None = None,
    wind: Sequence[float] = (0.0, 0.0, 0.0),
    bake: bool = False,
) -> dict[str, Any]:
    """
    Preview the springs over ``frames`` steps from the current (whole) frame, with the VRM spring-bone
    algorithm: each joint's tail keeps its velocity times (1 - drag), is pulled toward its rest
    direction (in its parent's simulated orientation) by stiffness, falls by gravity and drifts
    with ``wind``, keeps its bone's length and is pushed out of the colliders. The rest of the
    armature plays its animation, so springs follow the body.

    Simulated in armature space: for a scaled armature, distances are in armature units.

    :param fps: Steps per second (default: the scene's frame rate, one step per frame). At
        another rate the body is sampled between frames (subframes) and keys land between them.
    :param wind: A world-space force (distance per second), added like gravity.
    :param bake: Key the spring bones' rotations, in their rotation modes, into a new action
        ``SpringBake`` (a copy of the armature's action without those bones' rotation curves,
        so the body animation stays, and an earlier bake's keys do not mix in), made the active
        one. If baking fails, the armature's animation is as before.
    :return: ``{"max_penetration", "max_angle_from_rest", "tips", "action"}``: the deepest a
        joint got into a collider (beyond the collider radius plus the joint's hit radius); the
        largest angle in degrees between a joint and its rest direction (relative to its
        parent); each spring's tip in world space at the last step; the baked action's name
        (``None`` without ``bake``).
    :raises TypeError: For a non-armature.
    :raises ValueError: For no springs, springs or colliders whose bones are gone (see
        ``clear_springs`` and ``clear_colliders``), a spring joint of no length, or bad frames,
        fps or wind.
    """
    _armature(armature_obj)
    springs = _springs(armature_obj)
    if not springs:
        raise ValueError(f"{armature_obj.name!r} has no springs (see set_spring)")
    scene = bpy.context.scene
    scene_fps = scene.render.fps / scene.render.fps_base
    frames = whole(frames, "frames", low=1, high=_LAST_FRAME)
    rate = scene_fps if fps is None else number(fps, "fps", low=0.0, above=True)
    wind_vector = np.array(wind, dtype=np.float64)
    if wind_vector.shape != (3,) or not np.isfinite(wind_vector).all():
        raise ValueError(f"wind must be a finite 3D vector, not {tuple(wind)}")
    capsules = _capsules(armature_obj)
    _check_collider_bones(armature_obj, capsules)
    chains = [_Chain(armature_obj, s) for s in springs]
    if armature_obj.pose is None:
        bpy.context.view_layer.update()
    pose = armature_obj.pose
    if pose is None:
        raise ValueError(f"{armature_obj.name!r} has no pose (is it in the view layer?)")

    start, subframe = scene.frame_current, scene.frame_subframe
    dt = 1.0 / rate
    to_armature = _rotation(armature_obj.matrix_world.to_3x3()).inverted()
    external = np.array((to_armature @ Vector(wind_vector.tolist())).to_tuple()) * dt
    penetration = angle = 0.0
    keys: list[tuple[float, str, Quaternion]] = []
    try:
        for f in range(frames):
            frame = start + f * scene_fps / rate
            at = math.floor(frame + 1e-6)
            scene.frame_set(at, subframe=max(frame - at, 0.0))
            colliders = []
            for c in capsules:
                m = np.array(pose.bones[c.bone].matrix)
                colliders.append((_point(m, c.head), _point(m, c.tail), c.radius))
            for chain in chains:
                deepest, widest, local = chain.step(pose, dt, external, colliders)
                penetration, angle = max(penetration, deepest), max(angle, widest)
                keys += [(frame, joint, q) for joint, q in zip(chain.joints, local, strict=False)]
    finally:
        scene.frame_set(start, subframe=subframe)

    to_world = armature_obj.matrix_world
    tips = {s["name"]: list((to_world @ Vector(chain.current[-1].tolist())).to_tuple())
            for s, chain in zip(springs, chains, strict=True)}
    action_name = None
    if bake:
        action_name = _bake(armature_obj, keys, {j for chain in chains for j in chain.joints[:-1]})
        scene.frame_set(start, subframe=subframe)
    return {"max_penetration": max(penetration, 0.0), "max_angle_from_rest": math.degrees(angle), "tips": tips,
            "action": action_name}
