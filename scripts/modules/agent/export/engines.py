# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Engine exports: an asset (static or skinned meshes with their LOD levels, collision and sockets,
its actions and its texture set) written the way Unreal Engine 5, Unity or Godot imports it, with
a manifest of what was written and what the engine should find there, and ``verify`` to read the
files back and check.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import importlib.util
import json
import math
import os
import re
import shutil
import struct
import tempfile
from collections.abc import Callable, Container, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import _agent
import bpy
import numpy as np
import numpy.typing as npt
from bpy_extras import anim_utils

from .. import _weights
from .._result import returns
from .._staged import move_in
from ..anim_layers import BASE, layer_of, unmerged
from ..normals import smooth_normals_to_attribute
from ..texture._png import write_png
from ..texture.layers import CHANNELS
from ..texture.pack import export_texture_set, pack
from ..uv import LIGHTMAP_RECORD
from ._read import FileScene
from ._read import read as read_file
from ._records import armature_of, owned, record
from ._unit_bones import scaled as unit_bones_scaled
from ._unreal import unreal_script
from .checks import (
    FILE_FORMAT,
    TARGETS,
    UE_ROOT,
    Issue,
    _gaze_modifiers,  # pyright: ignore[reportPrivateUsage] (one finder for the export and its check)
    check,
    file_roots,
    kept_bones,
    ue_root_node,
)
from .collision import COLLISION_KINDS, add_socket, make_collision, socket_args
from .lod import make_lods

__all__ = ("EXPORT_SETTINGS", "MANIFEST_FORMAT", "export_asset", "to_engine", "verify")

MANIFEST_FORMAT = "agent.export/1"

_FBX_COMMON: dict[str, Any] = {
    "axis_forward": "-Z",
    "axis_up": "Y",
    "use_mesh_modifiers": True,
    "mesh_smooth_type": 'FACE',  # smoothing groups: Unreal warns without them
    "use_tspace": True,
    "use_triangles": True,  # triangulated as Blender shows it, not as each importer would
    "add_leaf_bones": False,
    "primary_bone_axis": 'Y',
    "secondary_bone_axis": 'X',
    "use_armature_deform_only": True,
    "armature_nodetype": 'NULL',
    "path_mode": 'STRIP',  # the texture set travels as its own files
    "embed_textures": False,
    "use_custom_props": False,
}

#: Per engine: the file format and the exporter's settings, how Blender's metres and axes land in
#: the engine (``blender_to_engine`` rows times ``per_meter``), and how that engine's importer reads
#: an FBX file's axes and units (``fbx_import``), which ``verify`` uses to read files back.
EXPORT_SETTINGS: dict[str, dict[str, Any]] = {
    "UE5": {
        # Unreal: Z up, X forward, left-handed, 1 unit = 1 cm. Its FBX importer turns the file's
        # axis system into Z up, front -Y, right-handed (FFbxImporter::ConvertScene) and mirrors Y,
        # so a model facing Blender's -Y faces +Y there, as Unreal's skeletal meshes do. Blender's
        # "All Local" scaling writes UnitScaleFactor 1 (centimetres) with the 100x on the root
        # nodes: 1 m reads 100 units whether or not the import's "Convert Scene Unit" is on.
        "format": FILE_FORMAT["UE5"],
        "fbx": {**_FBX_COMMON, "apply_unit_scale": True, "apply_scale_options": 'FBX_SCALE_NONE',
                "bake_space_transform": False},
        "per_meter": 100.0,
        "blender_to_engine": ((1, 0, 0), (0, -1, 0), (0, 0, 1)),
        "fbx_import": {"up": (0, 0, 1), "front": (0, -1, 0), "mirror": (1, -1, 1), "per_cm": 1.0},
        # Unreal skips a top-level armature node of this name in a Blender FBX instead of making
        # it an extra root bone above the real one (an armature with several root bones gets
        # UE_ROOT instead, which Unreal keeps as their root).
        "armature_node": "Armature",
        "lod_files": True,
    },
    "UNITY": {
        # Unity: Y up, Z forward, left-handed, 1 unit = 1 m. Its FBX importer turns the file's axes
        # into Y up, front +Z and mirrors X. "FBX All" scaling writes UnitScaleFactor 100 (metres)
        # and no scale on nodes, which "Convert Units" (on by default) reads as 1 unit per metre.
        # Static meshes bake Blender's Z up into their data ("Apply Transform"), so they import
        # without a -90 degree X turn; Blender's exporter cannot do that for armatures. LOD levels
        # go in the one file as <mesh>_LOD0, _LOD1...: Unity makes a LOD Group from those names.
        "format": FILE_FORMAT["UNITY"],
        "fbx": {**_FBX_COMMON, "apply_unit_scale": True, "apply_scale_options": 'FBX_SCALE_ALL',
                "bake_space_transform": True},
        "per_meter": 1.0,
        "blender_to_engine": ((-1, 0, 0), (0, 0, 1), (0, -1, 0)),
        "fbx_import": {"up": (0, 1, 0), "front": (0, 0, 1), "mirror": (-1, 1, 1), "per_cm": 0.01},
        "armature_node": None,
        "lod_files": False,
    },
    "GODOT": {
        # Godot: Y up, right-handed, 1 unit = 1 m, models facing +Z (Vector3.MODEL_FRONT): glTF's
        # own axes, which Godot's importer keeps. A "-convcolonly" name suffix makes a node a
        # convex collision shape only. Godot makes its own LODs of each mesh as well.
        "format": FILE_FORMAT["GODOT"],
        "gltf": {"export_format": 'GLB', "export_yup": True, "export_apply": True, "export_tangents": True,
                 "export_def_bones": True, "export_skins": True, "export_morph": True, "export_extras": False,
                 "export_image_format": 'NONE'},
        "per_meter": 1.0,
        "blender_to_engine": ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
        "armature_node": None,
        "lod_files": True,
    },
}

#: Unity's and Godot's texture sets: map name to (components to sources, components written as
#: 1 - value, bit depth; 0 keeps the source's). ``detail_mask`` is 1.
_ENGINE_TEXTURES: dict[str, dict[str, tuple[dict[str, str], tuple[str, ...], int]]] = {
    "UNITY": {
        "Albedo": ({"R": "base_color.R", "G": "base_color.G", "B": "base_color.B"}, (), 8),
        "Normal": ({"R": "normal.R", "G": "normal.G", "B": "normal.B"}, (), 0),  # OpenGL (green up), as baked
        # HDRP's mask map: metallic, occlusion, detail mask, smoothness (URP's metallic map reads R and A).
        "MaskMap": ({"R": "metallic", "G": "ao", "B": "detail_mask", "A": "roughness"}, ("A",), 8),
    },
    "GODOT": {
        "albedo": ({"R": "base_color.R", "G": "base_color.G", "B": "base_color.B"}, (), 8),
        "normal": ({"R": "normal.R", "G": "normal.G", "B": "normal.B"}, (), 0),  # OpenGL, as baked
        "orm": ({"R": "ao", "G": "roughness", "B": "metallic"}, (), 8),  # ORMMaterial3D
    },
}

#: Issues ``export_asset`` will not export past: the engine would show them broken.
_BLOCKING = frozenset(("SCALE_NEGATIVE", "MULTIPLE_ROOT_BONES", "TOO_MANY_INFLUENCES"))
_GODOT_COLLISION = "-convcolonly"
#: The mark ``agent.scene_scale.freeze_rigs`` leaves on frozen meshes and armatures.
_FROZEN = "agent_frozen"


# ---------------------------------------------------------------------------------------------
# What is exported


@dataclass
class _Asset:
    meshes: list[bpy.types.Object]
    armature: bpy.types.Object | None
    kind: str  # "static" or "skeletal"


def _is_helper(obj: bpy.types.Object) -> bool:
    if record(obj, "agent_collision") is not None or record(obj, "agent_socket") is not None:
        return True
    lod = record(obj, "agent_lod")
    return lod is not None and int(lod.get("level", 0)) != 0


def _gather(objects: object) -> _Asset:
    if isinstance(objects, bpy.types.Object):
        items: list[object] = [objects]
    elif isinstance(objects, (str, bytes)) or not isinstance(objects, Iterable):
        raise TypeError(f"objects must be a list of objects, not {type(objects).__name__}")
    else:
        items = list(objects)
    meshes: list[bpy.types.Object] = []
    armatures: list[bpy.types.Object] = []
    for obj in items:
        if not isinstance(obj, bpy.types.Object):
            raise TypeError(f"objects must hold objects, not {type(obj).__name__}")
        if _is_helper(obj):
            continue  # LOD levels, collision and sockets come with their object
        if obj.type == 'MESH':
            if obj not in meshes:
                meshes.append(obj)
        elif obj.type == 'ARMATURE':
            if obj not in armatures:
                armatures.append(obj)
        else:
            raise ValueError(f"{obj.name!r} is a {obj.type.lower()}: an asset is meshes and at most one armature")
    if not meshes:
        raise ValueError("no meshes to export")
    for mesh in meshes:
        armature = armature_of(mesh)
        if armature is not None and armature not in armatures:
            armatures.append(armature)
    if len(armatures) > 1:
        raise ValueError(f"an asset has one skeleton, not {len(armatures)} ({', '.join(a.name for a in armatures)})")
    armature = armatures[0] if armatures else None
    if armature is not None and not any(armature_of(m) is armature for m in meshes):
        raise ValueError(f"armature {armature.name!r} deforms none of the meshes")
    for obj in (*meshes, *armatures):
        if obj.mode == 'EDIT':
            raise ValueError(f"{obj.name!r} is in Edit mode, whose changes live in a separate copy; "
                             "switch to Object mode")
        if _FROZEN in obj:
            raise ValueError(f"{obj.name!r} is frozen by agent.scene_scale.freeze_rigs; a frozen mesh holds a "
                             "pose the skin would deform again: thaw_rigs first")
    return _Asset(meshes, armature, "skeletal" if armature is not None else "static")


def _lightmap(asset: _Asset, lods: object) -> dict[str, int] | None:
    """
    The lightmap UVs ``agent.uv.lightmap`` gave a static asset's meshes, for the engine:
    {"uv_index": their UV channel, "resolution": the finest}; None when no mesh has them, or for
    a skeletal asset (lit as a movable mesh). With ``lods`` True (the LOD levels already made go
    with the export), each of those levels must have them too, on the same channel.

    :raises ValueError: When some of the meshes have them and others not, or on different
        channels, or a LOD level going with the export lacks them (made before them).
    """
    if asset.kind != "static":
        return None
    found: dict[str, tuple[int, int]] = {}
    names: dict[str, str] = {}
    for obj in asset.meshes:
        mesh = cast(bpy.types.Mesh, obj.data)
        stored = mesh.get(LIGHTMAP_RECORD)
        if stored is None or not hasattr(stored, "get"):
            continue
        name = stored.get("uv_map")
        index = mesh.uv_layers.find(name) if isinstance(name, str) else -1
        if index >= 0 and isinstance(name, str):
            found[obj.name] = (index, int(stored.get("resolution", 0)))
            names[obj.name] = name
    if not found:
        return None
    missing = [obj.name for obj in asset.meshes if obj.name not in found]
    if missing:
        raise ValueError(f"lightmap UVs (agent.uv.lightmap) on {', '.join(sorted(found))} but not on "
                         f"{', '.join(missing)}: give every mesh of the asset them, or none")
    channels = {index for index, _resolution in found.values()}
    if len(channels) > 1:
        raise ValueError(f"the asset's lightmap UVs are on UV channels {sorted(channels)}: Unreal reads one; "
                         f"put them on one channel (agent.uv.lightmap puts them second)")
    channel = channels.pop()
    if lods is True:  # the levels already made go with it (new ones are made from the meshes as they are)
        for obj in asset.meshes:
            for level in owned(obj.name, "agent_lod"):
                data = record(level, "agent_lod")
                if level is obj or data is None or level.type != 'MESH' or int(data.get("level", 0)) < 1:
                    continue
                if cast(bpy.types.Mesh, level.data).uv_layers.find(names[obj.name]) != channel:
                    raise ValueError(f"LOD level {level.name!r} of {obj.name!r} has no lightmap UVs "
                                     f"({names[obj.name]!r}) on UV channel {channel}: it was made before "
                                     "agent.uv.lightmap; run make_lods again (or export with lods=False)")
    return {"uv_index": channel, "resolution": max(resolution for _index, resolution in found.values())}


def _asset_name(name: object, asset: _Asset) -> str:
    if name is None:
        raw = asset.meshes[0].name
        for prefix in ("SM_", "SK_"):
            raw = raw.removeprefix(prefix)
    elif isinstance(name, str):
        raw = name
    else:
        raise TypeError(f"name must be a string, not {type(name).__name__}")
    stem = bpy.path.clean_name(raw)
    if not raw.strip() or not stem.strip("_"):
        raise ValueError(f"name must contain letters or digits, not {raw!r}")
    return stem


def _bone_slot(action: bpy.types.Action, armature: bpy.types.Object) -> bpy.types.ActionSlot | None:
    """The slot of ``action`` that animates bones ``armature`` has, if any (its own slot first)."""
    data = armature.data
    assert isinstance(data, bpy.types.Armature)
    found: bpy.types.ActionSlot | None = None
    for slot in action.slots:
        if slot.target_id_type not in ('OBJECT', 'UNSPECIFIED'):
            continue
        bag = anim_utils.action_get_channelbag_for_slot(action, slot)
        if bag is None:
            continue
        for curve in bag.fcurves:
            path = curve.data_path
            if path.startswith('pose.bones["') and path[len('pose.bones["'):].split('"]', 1)[0] in data.bones:
                if slot.name_display == armature.name:
                    return slot
                found = found or slot
                break
    return found


def _actions(asset: _Asset, animations: object) -> list[tuple[bpy.types.Action, bpy.types.ActionSlot]]:
    if animations is None:
        if asset.armature is None:
            return []
        out: list[tuple[bpy.types.Action, bpy.types.ActionSlot]] = []
        for action in sorted(bpy.data.actions, key=lambda a: a.name):
            if layer_of(action) not in (None, BASE):
                continue  # a layer is not a take; its stack's Base stands for them all
            slot = _bone_slot(action, asset.armature)
            if slot is not None:
                out.append((action, slot))
        _refuse_layers(out, asset.armature)
        return out
    if animations is False:
        return []
    if isinstance(animations, (str, bpy.types.Action)):
        animations = [animations]
    if isinstance(animations, bytes) or not isinstance(animations, Iterable):
        raise TypeError(f"animations must be action names, not {type(animations).__name__}")
    items = list(cast(Iterable[object], animations))
    if items and asset.armature is None:
        raise ValueError("animations need an armature: the asset has none")
    chosen: list[tuple[bpy.types.Action, bpy.types.ActionSlot]] = []
    for item in items:
        action = item if isinstance(item, bpy.types.Action) else bpy.data.actions.get(item) if isinstance(item, str) else None
        if action is None:
            raise ValueError(f"no action {item!r}")
        assert asset.armature is not None
        slot = _bone_slot(action, asset.armature)
        if slot is None:
            raise ValueError(f"action {action.name!r} animates no bone of {asset.armature.name!r}")
        if all(action is not a for a, _ in chosen):
            chosen.append((action, slot))
    _refuse_layers(chosen, asset.armature)
    return chosen


def _refuse_layers(actions: Sequence[tuple[bpy.types.Action, bpy.types.ActionSlot]],
                   armature: bpy.types.Object | None) -> None:
    """An animation layer, or a Base under tracks that play, is not the take that plays: merge first."""
    if armature is None:
        return
    for action, _ in actions:
        reason = unmerged(action, armature)
        if reason is not None:
            raise ValueError(reason)


def _frames(action: bpy.types.Action) -> tuple[int, int]:
    start, end = (float(v) for v in action.frame_range)
    first = math.floor(start + 1e-6)
    return first, max(first, math.ceil(end - 1e-6))


def _morph_carriers(meshes: Sequence[bpy.types.Object], action: bpy.types.Action
                    ) -> list[tuple[bpy.types.Object, bpy.types.ActionSlot, list[str]]]:
    """The meshes whose shape keys ``action`` animates (a slot for shape keys named after theirs,
    as ``agent.motion.combat.smear`` keys a smear), each with that slot and the keys it animates
    (after the basis, in the mesh's order).

    :raises ValueError: For such a mesh whose shape keys are in NLA tweak mode, or with a material
        linked to the object: Blender's FBX exporter writes a copy of that mesh, whose keys play
        nothing.
    """
    found: list[tuple[bpy.types.Object, bpy.types.ActionSlot, list[str]]] = []
    for obj in meshes:
        mesh = obj.data
        keys = mesh.shape_keys if isinstance(mesh, bpy.types.Mesh) else None
        if keys is None:
            continue
        slot = next((s for s in action.slots if s.target_id_type == 'KEY' and s.name_display == keys.name), None)
        bag = anim_utils.action_get_channelbag_for_slot(action, slot) if slot is not None else None
        if slot is None or bag is None:
            continue
        paths = {curve.data_path for curve in bag.fcurves}
        names = [block.name for block in keys.key_blocks[1:]
                 if f'key_blocks["{bpy.utils.escape_identifier(block.name)}"].value' in paths]
        if not names:
            continue
        if keys.animation_data is not None and keys.animation_data.use_tweak_mode:
            raise ValueError(f"{obj.name!r}'s shape keys are in NLA tweak mode: leave it to export {action.name!r}, "
                             "which plays them")
        if any(slot.link == 'OBJECT' for slot in obj.material_slots):
            raise ValueError(f"{obj.name!r} has a material linked to the object: Blender's FBX exporter writes a "
                             f"copy of such a mesh, whose shape keys would not play {action.name!r}; link its "
                             "materials to the mesh data")
        found.append((obj, slot, names))
    return found


def _morph_targets(objects: Sequence[bpy.types.Object], file_format: str) -> list[str]:
    """The shape keys of ``objects`` the exporter writes as morph targets, in order, each name
    once: every key after the basis for FBX; for glTF those not muted and not relative to
    themselves."""
    names: list[str] = []
    for obj in objects:
        mesh = obj.data
        if not isinstance(mesh, bpy.types.Mesh) or mesh.shape_keys is None:
            continue
        for block in mesh.shape_keys.key_blocks[1:]:
            if file_format == "GLTF" and (block.mute or block.relative_key == block):
                continue
            if block.name not in names:
                names.append(block.name)
    return names


def _levels(meshes: Sequence[bpy.types.Object]) -> list[dict[str, Any]]:
    """The LOD levels ``make_lods`` made of every mesh, level 1 up; the same levels for each."""
    chains: list[dict[int, tuple[bpy.types.Object, dict[str, Any]]]] = []
    for mesh in meshes:
        levels: dict[int, tuple[bpy.types.Object, dict[str, Any]]] = {}
        for other in owned(mesh.name, "agent_lod"):
            data = record(other, "agent_lod")
            if other is mesh or data is None or other.type != 'MESH' or int(data.get("level", 0)) < 1:
                continue
            levels[int(data["level"])] = (other, data)
        chains.append(levels)
    numbers = [sorted(chain) for chain in chains]
    if any(n != numbers[0] for n in numbers):
        raise ValueError("the meshes have different LOD levels "
                         f"({', '.join(f'{m.name}: {n}' for m, n in zip(meshes, numbers, strict=True))}): give "
                         "each the same make_lods ratios")
    if numbers[0] != list(range(1, len(numbers[0]) + 1)):
        raise ValueError(f"LOD levels must run 1, 2, 3..., not {numbers[0]}: run make_lods again")
    return [{"level": level, "objects": [chain[level][0] for chain in chains], "ratio": float(chains[0][level][1]["ratio"]),
             "screen_size": float(chains[0][level][1]["screen_size"])} for level in numbers[0]]


# ---------------------------------------------------------------------------------------------
# What the engine should find


def _fbx_applies_modifiers(obj: bpy.types.Object) -> bool:
    """Whether the FBX exporter writes ``obj``'s evaluated mesh (its shape keys' mix, without the
    keys): it has a modifier besides Armature shown in the viewport or in renders."""
    return any(not isinstance(m, bpy.types.ArmatureModifier) and (m.show_viewport or m.show_render)
               for m in obj.modifiers)


def _stored(points: bpy.types.bpy_prop_collection[Any], count: int) -> np.ndarray:
    """The ``co`` of ``count`` vertices or shape-key points, as stored."""
    out = np.zeros(count * 3, dtype=np.float64)
    points.foreach_get("co", out)
    return out


def _rest_mesh(obj: bpy.types.Object, file_format: str) -> tuple[np.ndarray, int]:
    """
    World-space vertex positions of ``obj`` as the exporter writes them, and its triangle count:
    with its modifiers but not its skinning. A mesh with shape keys is written as its stored
    positions while the exporter keeps the keys, else as their mix with the modifiers. FBX keeps
    them unless a modifier besides Armature is shown in the viewport or renders. glTF keeps them
    without modifiers, or when its evaluated mesh still has them (deforming modifiers only),
    and then writes the keys' basis as stored, those modifiers' movement left out.
    """
    paused = [m for m in obj.modifiers if isinstance(m, bpy.types.ArmatureModifier) and m.show_viewport]
    for modifier in paused:
        modifier.show_viewport = False
    try:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)  # as glTF evaluates it
        assert mesh is not None
        try:
            positions = _stored(mesh.vertices, len(mesh.vertices))
            sides = np.zeros(len(mesh.polygons), dtype=np.int64)
            mesh.polygons.foreach_get("loop_total", sides)
            triangles = int(np.sum(sides - 2))
            evaluated_keeps_keys = mesh.shape_keys is not None
        finally:
            evaluated.to_mesh_clear()
    finally:
        for modifier in paused:
            modifier.show_viewport = True
    data = obj.data
    if isinstance(data, bpy.types.Mesh) and data.shape_keys is not None:
        if file_format == "FBX" and not _fbx_applies_modifiers(obj):
            positions = _stored(data.vertices, len(data.vertices))
        elif file_format == "GLTF" and (not obj.modifiers or evaluated_keeps_keys):
            positions = _stored(data.shape_keys.reference_key.data, len(data.vertices))
    matrix = np.array(obj.matrix_world, dtype=np.float64)
    return positions.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3], triangles


def to_engine(target: str) -> np.ndarray:
    """
    The 3×3 matrix taking Blender world coordinates (metres, Z up) to ``target``'s (its axes and
    units: ``EXPORT_SETTINGS``' ``blender_to_engine`` rows times ``per_meter``). Every file
    written for an engine converts through it.

    :param target: ``UE5``, ``UNITY`` or ``GODOT``.
    :raises TypeError: If ``target`` is not a string.
    :raises ValueError: For another target (named, with the targets there are).
    """
    if not isinstance(cast(object, target), str):
        raise TypeError(f"target must be one of {', '.join(EXPORT_SETTINGS)}, not {type(target).__name__}")
    settings = EXPORT_SETTINGS.get(target)
    if settings is None:
        raise ValueError(f"target must be one of {', '.join(EXPORT_SETTINGS)}, not {target!r}")
    return np.array(settings["blender_to_engine"], dtype=np.float64) * float(settings["per_meter"])


def _expect_mesh(obj: bpy.types.Object, node: str, target: str) -> dict[str, Any]:
    """A mesh node's engine-space bounds, triangle count and marker vertex: the one furthest to
    Blender's front (-Y), then highest, then furthest to +X, which a mirrored or turned import
    moves wherever the mesh is not symmetric that way."""
    world, triangles = _rest_mesh(obj, str(EXPORT_SETTINGS[target]["format"]))
    out: dict[str, Any] = {"node": node, "object": obj.name, "triangles": triangles}
    if len(world) == 0:
        return out
    engine = world @ to_engine(target).T
    span = float(np.max(np.ptp(world, axis=0))) or 1.0
    rounded = np.round(world / (span * 1e-6))
    marker = int(np.lexsort((-rounded[:, 0], -rounded[:, 2], rounded[:, 1]))[0])
    out["bounds"] = [engine.min(axis=0).tolist(), engine.max(axis=0).tolist()]
    out["marker"] = engine[marker].tolist()
    # A mirror in X or Y, or a half turn about Z, that maps the marker onto another vertex would
    # put a vertex where the marker should be: on such a mesh the marker cannot show it.
    point = world[marker]
    images = point * np.array([[-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [-1.0, -1.0, 1.0]])
    gaps = np.min(np.linalg.norm(world[None, :, :] - images[:, None, :], axis=2), axis=1)
    out["marker_telling"] = bool(np.all(gaps > 1e-4 * span))
    return out


def _bones(armature: bpy.types.Object, file_format: str, exported: Sequence[bpy.types.Object]) -> dict[str, Any]:
    """The bones a file holds (``checks.kept_bones``): how many, and its root bones."""
    data = armature.data
    assert isinstance(data, bpy.types.Armature)
    carriers = {o.parent_bone for o in exported if o.parent is armature and o.parent_type == 'BONE'}
    return {"count": len(kept_bones(data, file_format, carriers)), "roots": file_roots(data, file_format, carriers)}


def _rig_scale(armature: bpy.types.Object) -> np.ndarray:
    """The armature's world scale on each axis, evaluated as the FBX exporter evaluates it."""
    world = np.array(armature.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world)
    return np.linalg.norm(world[:3, :3], axis=0)


# ---------------------------------------------------------------------------------------------
# Scene state for the export


def _layer_objects(view_layer: bpy.types.ViewLayer) -> list[bpy.types.Object]:
    """The view layer's objects. Until the layer syncs (a depsgraph update), objects removed since
    show up as None: those are skipped."""
    return [obj for obj in cast(Iterable[bpy.types.Object | None], view_layer.objects) if obj is not None]


#: An F-Curve data path ending in a custom property: ``pose.bones["arm"]["grip"]``.
_ITEM_PATH = re.compile(r'(.*)\["((?:[^"\\]|\\.)*)"\]')


def _channel(owner: bpy.types.ID, path: str) -> tuple[Any, str, bool]:
    """Where the F-Curve data path ``path`` on ``owner`` leads: the struct holding the value, the
    property's name (or the custom property's key), and whether it is a custom property."""
    found = _ITEM_PATH.fullmatch(path)
    if found is not None:
        head, name, item = found.group(1), bpy.utils.unescape_identifier(found.group(2)), True
    else:
        head, _, name = path.rpartition(".")
        item = False
    return (owner.path_resolve(head) if head else owner), name, item


def _is_array(value: object) -> bool:
    """Whether a property's ``value`` is an array (a vector, a colour, an array custom property)."""
    return not isinstance(value, str) and hasattr(value, "__len__") and hasattr(value, "__setitem__")


def _channel_value(owner: bpy.types.ID, path: str, index: int) -> object:
    """The value the F-Curve of ``path`` and ``index`` animates on ``owner``."""
    holder, name, item = _channel(owner, path)
    value = cast(object, holder[name] if item else getattr(holder, name))
    return cast(Sequence[object], value)[index] if _is_array(value) else value


def _set_channel(owner: bpy.types.ID, path: str, index: int, value: object) -> None:
    """Set what the F-Curve of ``path`` and ``index`` animates on ``owner`` to ``value``."""
    holder, name, item = _channel(owner, path)
    current = cast(object, holder[name] if item else getattr(holder, name))
    if _is_array(current):
        cast(Any, current)[index] = value
    elif item:
        holder[name] = value
    else:
        setattr(holder, name, value)


class _Session:
    """Scene state an export changes for a while (selection, visibility, names, the frame range,
    the armature's action and pose, the channels its actions animate), put back by ``restore``."""

    def __init__(self) -> None:
        self.scene: bpy.types.Scene = bpy.context.scene
        self.view_layer: bpy.types.ViewLayer = bpy.context.view_layer
        self.selected: list[bpy.types.Object] = [o for o in _layer_objects(self.view_layer) if o.select_get()]
        self.active: bpy.types.Object | None = self.view_layer.objects.active
        self.frames: tuple[int, int, int] = (self.scene.frame_start, self.scene.frame_end, self.scene.frame_current)
        self.subframe: float = self.scene.frame_subframe
        self.names: list[tuple[bpy.types.Object, str]] = []
        self.hidden: dict[bpy.types.Object, tuple[bool, bool, bool]] = {}
        self.animation: tuple[bpy.types.Object, bool, Any, Any, bool] | None = None
        #: Each pose bone's channels before the first action played: unassigning an action leaves
        #: its last evaluated pose on the bones.
        self.pose: dict[str, tuple[Any, Any, Any, Any]] = {}
        self.axis_angles: npt.NDArray[np.float32] | None = None
        #: The armature's channels the actions played animate (data path, index) and their values
        #: before the first action animating each played: a bone's custom property, its B-Bone
        #: values, the armature object's own transform.
        self.channels: dict[tuple[str, int], object] = {}
        #: Steps putting back what the export changed on its own (``later``), run last first.
        self.undo: list[Callable[[], object]] = []
        #: A toon export: FBX colours as stored, the active one first (the outline normals).
        self.toon: bool = False
        #: ``unit_bones``: the armature and its node's scale, moved into its bones in the files.
        self.unit_bones: tuple[bpy.types.Object, float] | None = None

    def later(self, step: Callable[[], object]) -> None:
        """Run ``step`` in ``restore``: register it before making the change it undoes."""
        self.undo.append(step)

    def rename(self, obj: bpy.types.Object, name: str) -> None:
        if obj.name == name:
            return
        other = bpy.data.objects.get(name)
        if other is not None:
            aside = f"{name}.agent_export"
            count = 0
            while bpy.data.objects.get(aside) is not None:
                count += 1
                aside = f"{name}.agent_export{count}"
            self.names.append((other, other.name))
            other.name = aside
        self.names.append((obj, obj.name))
        obj.name = name
        if obj.name != name:
            raise ValueError(f"could not name {obj.name!r} {name!r} for the export (linked data?)")

    def select(self, objects: Sequence[bpy.types.Object]) -> None:
        for obj in _layer_objects(self.view_layer):
            if obj.select_get():
                obj.select_set(False)
        for obj in objects:
            if self.view_layer.objects.get(obj.name) is None:
                raise ValueError(f"{obj.name!r} is not in the current view layer")
            if obj not in self.hidden:
                self.hidden[obj] = (obj.hide_get(), obj.hide_viewport, obj.hide_select)
            obj.hide_viewport = False
            obj.hide_select = False  # an unselectable object would be left out of the file
            obj.hide_set(False)
            obj.select_set(True)
            if not obj.visible_get():
                raise ValueError(f"{obj.name!r} is hidden by its collection: show the collection to export it")
            if not obj.select_get():
                raise ValueError(f"{obj.name!r} cannot be selected for the export (its collection is unselectable?)")
        self.view_layer.objects.active = objects[0] if objects else None

    def play(self, armature: bpy.types.Object, action: bpy.types.Action, slot: bpy.types.ActionSlot,
             frames: tuple[int, int]) -> None:
        data = armature.animation_data
        if data is not None and data.use_tweak_mode:
            raise ValueError(f"{armature.name!r} is in NLA tweak mode: leave it to export actions")
        if self.animation is None:
            self.animation = (armature, data is not None, data.action if data else None,
                              data.action_slot if data else None, data.use_nla if data else True)
            pose = armature.pose
            if pose is not None:  # The channels themselves, as agent._posing keeps them.
                self.pose = {bone.name: (bone.location.copy(), bone.rotation_quaternion.copy(),
                                         bone.rotation_euler.copy(), bone.scale.copy()) for bone in pose.bones}
                self.axis_angles = np.zeros(len(pose.bones) * 4, dtype=np.float32)
                pose.bones.foreach_get("rotation_axis_angle", self.axis_angles)
        bag = anim_utils.action_get_channelbag_for_slot(action, slot)
        for curve in bag.fcurves if bag is not None else ():
            key = (curve.data_path, curve.array_index)
            if key not in self.channels:
                try:
                    self.channels[key] = _channel_value(armature, *key)
                except (AttributeError, IndexError, KeyError, TypeError, ValueError):
                    continue  # a path that leads nowhere: the action animates nothing there
        data = armature.animation_data or armature.animation_data_create()
        assert data is not None
        data.use_nla = False
        data.action = action
        data.action_slot = slot
        self.scene.frame_start, self.scene.frame_end = frames

    def play_keys(self, obj: bpy.types.Object, action: bpy.types.Action, slot: bpy.types.ActionSlot) -> None:
        """Play ``action``'s ``slot`` on ``obj``'s shape keys; ``restore`` puts back what they played
        and their values (unassigning an action leaves its last evaluated values on them)."""
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh) and mesh.shape_keys is not None
        keys = mesh.shape_keys
        data = keys.animation_data
        had = data is not None
        before = (data.action, data.action_slot, data.use_nla) if data is not None else None
        values = [block.value for block in keys.key_blocks]

        def undo() -> None:
            now = keys.animation_data
            if before is None:
                if now is not None:
                    keys.animation_data_clear()
            elif now is not None:
                now.action = before[0]
                if before[0] is not None and before[1] is not None:
                    now.action_slot = before[1]
                now.use_nla = before[2]
            for block, value in zip(keys.key_blocks, values, strict=False):
                block.value = value

        self.later(undo)
        data = keys.animation_data if had else keys.animation_data_create()
        assert data is not None
        data.use_nla = False
        data.action = action
        data.action_slot = slot

    def restore(self) -> None:
        """Put back what the export changed, each part on its own: when one fails the rest still
        run, and the first failure is raised at the end."""
        errors: list[Exception] = []

        def attempt(step: Callable[[], object]) -> None:
            try:
                _ = step()
            except Exception as ex:  # noqa: BLE001 - every step runs; the first failure is raised below
                errors.append(ex)

        for step in reversed(self.undo):
            attempt(step)
        if self.animation is not None:  # before the pose, which is put back from its own copy
            for (path, index), value in self.channels.items():
                attempt(lambda path=path, index=index, value=value: _set_channel(
                    cast(Any, self.animation)[0], path, index, value))
        attempt(self._restore_animation)
        attempt(lambda: setattr(self.scene, "frame_start", self.frames[0]))
        attempt(lambda: setattr(self.scene, "frame_end", self.frames[1]))
        if (self.scene.frame_current, self.scene.frame_subframe) != (self.frames[2], self.subframe):
            attempt(lambda: self.scene.frame_set(self.frames[2], subframe=self.subframe))
        for obj, name in reversed(self.names):
            attempt(lambda obj=obj, name=name: setattr(obj, "name", name))
        for obj, (hidden, disabled, _) in self.hidden.items():
            attempt(lambda obj=obj, disabled=disabled: setattr(obj, "hide_viewport", disabled))
            attempt(lambda obj=obj, hidden=hidden: obj.hide_set(hidden))
        for obj in _layer_objects(self.view_layer):
            if obj.select_get():
                attempt(lambda obj=obj: obj.select_set(False))
        for obj in self.selected:
            attempt(lambda obj=obj: self._reselect(obj))
        for obj, (_, _, unselectable) in self.hidden.items():
            attempt(lambda obj=obj, unselectable=unselectable: setattr(obj, "hide_select", unselectable))
        attempt(lambda: setattr(self.view_layer.objects, "active", self.active))
        if errors:
            raise errors[0]

    @staticmethod
    def _reselect(obj: bpy.types.Object) -> None:
        """Select ``obj`` again, unselectable or not (it was selected before the export)."""
        unselectable = obj.hide_select
        obj.hide_select = False
        try:
            obj.select_set(True)
        finally:
            obj.hide_select = unselectable

    def _restore_animation(self) -> None:
        if self.animation is None:
            return
        armature, had, action, slot, use_nla = self.animation
        data = armature.animation_data
        if data is not None:
            if had:
                data.action = action
                if action is not None and slot is not None:
                    data.action_slot = slot
                data.use_nla = use_nla
            else:
                armature.animation_data_clear()
        pose = armature.pose
        if pose is not None and self.axis_angles is not None and len(pose.bones) * 4 == len(self.axis_angles):
            pose.bones.foreach_set("rotation_axis_angle", self.axis_angles)
            for bone in pose.bones:
                if bone.name in self.pose:
                    bone.location, bone.rotation_quaternion, bone.rotation_euler, bone.scale = self.pose[bone.name]


def _wrote(result: object, path: Path) -> None:
    if result != {'FINISHED'} or not path.is_file():
        raise RuntimeError(f"the exporter did not write {path.name!r} ({result})")


def _selecting(objects: Sequence[bpy.types.Object]) -> contextlib.AbstractContextManager[object]:
    """The context's selection said outright: it is otherwise the window's scene's, which is another one than the
    scene exported when that was overridden, and the exporters would write an empty file."""
    return bpy.context.temp_override(selected_objects=list(objects))


def _write(session: _Session, target: str, path: Path, objects: Sequence[bpy.types.Object], *, animate: bool = False,
           static: bool = True, triangulate: bool = True) -> None:
    settings = EXPORT_SETTINGS[target]
    session.select(objects)
    if settings["format"] == "GLTF":
        with _selecting(objects):
            _wrote(bpy.ops.export_scene.gltf(filepath=str(path), use_selection=True, export_animations=animate,
                                             export_animation_mode='ACTIVE_ACTIONS', export_force_sampling=True,
                                             **settings["gltf"]), path)
        return
    options = dict(settings["fbx"])
    if session.toon:
        # The outline normals (0.5 n + 0.5) as stored, and first: Unreal reads one colour set.
        options["colors_type"] = 'LINEAR'
        options["prioritize_active_color"] = True
    if not static:
        options["bake_space_transform"] = False  # Blender's exporter does not support it with armatures
    if not triangulate:
        options["use_triangles"] = False
    types = cast(Any, {obj.type for obj in objects})  # the operator's enum set: object types
    unit = session.unit_bones if session.unit_bones is not None and session.unit_bones[0] in objects else None
    with _selecting(objects), contextlib.nullcontext() if unit is None else unit_bones_scaled(*unit):
        _wrote(bpy.ops.export_scene.fbx(filepath=str(path), use_selection=True, object_types=types,
                                        bake_anim=animate, bake_anim_use_all_bones=True,
                                        bake_anim_use_nla_strips=False, bake_anim_use_all_actions=False,
                                        bake_anim_force_startend_keying=True, bake_anim_step=1.0,
                                        bake_anim_simplify_factor=0.0, **options), path)


# ---------------------------------------------------------------------------------------------
# Textures


def _png_header(path: Path) -> tuple[int, int, int]:
    """A PNG file's width, height and bit depth."""
    with path.open("rb") as file:
        head = file.read(26)
    if len(head) < 26 or head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        raise ValueError(f"{str(path)!r} is not a PNG file")
    width, height = struct.unpack(">II", head[16:24])
    return int(width), int(height), int(head[24])


def _textures(textures: object, target: str, stem: str, folder: Path, preset: str = "UE_STANDARD") -> dict[str, str]:
    """Write the engine's texture set into ``folder``: map name to file name."""
    if textures is None:
        return {}
    if not isinstance(textures, Mapping):
        raise TypeError(f"textures must map baked channels to files, not {type(textures).__name__}")
    baked = {str(k): v for k, v in cast(Mapping[object, object], textures).items()}
    for key, value in baked.items():
        if not isinstance(value, str):
            raise TypeError(f"texture {key!r} must be a file path, not {type(value).__name__}")
    paths = cast(dict[str, str], baked)
    if "base_color" not in paths:
        raise ValueError("a texture set needs the base_color map")
    if target == "UE5":
        written = export_texture_set(paths, str(folder), stem, preset=preset)
        return {key: Path(path).name for key, path in written.items()}
    for key, value in paths.items():
        if key not in CHANNELS:
            raise ValueError(f"unknown baked map {key!r} for {target}; maps: {', '.join(CHANNELS)}")
        if "<UDIM>" in value:
            raise ValueError(f"{target} texture sets are single images, not UDIM tiles ({key}: {value!r})")
    width, height, _ = _png_header(Path(bpy.path.abspath(paths["base_color"])))
    out: dict[str, str] = {}
    for suffix, (layout, invert, depth) in _ENGINE_TEXTURES[target].items():
        names = {source.split(".")[0] for source in layout.values()}
        if "normal" in names and "normal" not in paths:
            continue
        sources: dict[str, str | float] = {}
        for source in names:
            if source in paths:
                sources[source] = paths[source]
            elif source == "detail_mask":
                sources[source] = 1.0
            else:
                sources[source] = float(cast(float, CHANNELS[source][1]))
        if depth == 0:
            depth = 16 if _png_header(Path(bpy.path.abspath(paths["normal"])))[2] == 16 else 8
        file_name = f"{stem}_{suffix}.png"
        _ = pack(sources, layout, str(folder / file_name), size=(width, height), bit_depth=depth, invert=invert)
        out[suffix] = file_name
    return out


# ---------------------------------------------------------------------------------------------
# Toon


#: UV maps an engine mesh may have (Unreal's MAX_MESH_TEXTURE_COORDS_MD, Blender's limit too).
_MOST_UV_MAPS = 8
#: UV channels M_AgentToon can read the face mask from (``tools/agent/unreal/build_toon_master.py``'s
#: ``MASK_CHANNELS``): channels 0-3.
_FACE_MASK_CHANNELS = 4
#: ILM channels ``agent.toon`` reads (``ANIME_LIGHTMAP``'s R, G and A; B, metallic, it does not).
_TOON_ILM_CHANNELS = ("specular_mask", "shadow_threshold", "ramp_id")


@dataclass
class _Toon:
    """A toon export: each mesh's ``ToonSettings``, the mesh whose settings make the asset's
    contract (the first with a face SDF, else the first), that contract, each mesh's own
    (``agent.toon.contract``; the primary's is ``contract``), and the UV channels of the face mask
    and of the alpha (-1 without one), set while exporting."""

    settings: dict[bpy.types.Object, Any]
    primary: bpy.types.Object
    contract: dict[str, Any]
    mask_index: int = -1
    alpha_index: int = -1
    contracts: dict[bpy.types.Object, dict[str, Any]] = field(default_factory=dict)


def _own_base_colour(settings: Mapping[bpy.types.Object, Any], mesh: bpy.types.Object,
                     primary: bpy.types.Object) -> bool:
    """Whether ``mesh``'s toon base colour is an image other than the primary's (an eye's own),
    which its material instance keeps; else it shades with the texture set's base colour."""
    own: object = settings[mesh].base_color
    return mesh is not primary and isinstance(own, str) and own != settings[primary].base_color


def _toon_module() -> Any:
    """``agent.toon``, imported when used: it imports this package for the engine axes."""
    return importlib.import_module("..toon", __package__)


def _physics_module() -> Any:
    """``agent.rig.physics``, imported when used: it imports this package for the engine axes."""
    return importlib.import_module("..rig.physics", __package__)


#: The engine VAT manifest's format (``export_asset``'s ``vat``).
VAT_FORMAT = "AGENT_VAT"


@dataclass
class _VatSource:
    """A VAT mesh to export (``export_asset``'s ``vat``): the mesh, ``export_vat``'s manifest and its folder."""

    obj: bpy.types.Object
    data: dict[str, Any]
    folder: Path


def _vat_source(asset: _Asset) -> _VatSource:
    """The asset's VAT mesh and its ``export_vat`` manifest, refused (ValueError, ``vat: ...``)
    unless the asset is that one mesh, as the manifest describes it, its textures still there."""
    if asset.armature is not None or len(asset.meshes) != 1:
        raise ValueError("vat: export the one mesh agent.vfx.export_vat made, on its own (a static asset), not "
                         f"{len(asset.meshes)} mesh(es)" + (" with an armature" if asset.armature is not None else ""))
    obj = asset.meshes[0]
    reference = cast(object, obj.get("agent_vat"))
    if not isinstance(reference, str) or not reference:
        raise ValueError(f"vat: {obj.name!r} is not a mesh agent.vfx.export_vat made (it has no agent_vat)")
    path = Path(bpy.path.abspath(reference))
    try:
        loaded = cast(object, json.loads(path.read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as ex:
        raise ValueError(f"vat: {obj.name!r}'s VAT manifest {str(path)!r} cannot be read ({ex}): run export_vat again"
                         ) from ex
    data = cast(dict[str, Any], loaded) if isinstance(loaded, dict) else {}
    if data.get("version") != 1 or data.get("object") != obj.name:
        raise ValueError(f"vat: {str(path)!r} is not the VAT manifest of {obj.name!r}: run export_vat again")
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    if data.get("vertex_count") != len(mesh.vertices) or mesh.uv_layers.find(str(data.get("uv_map"))) < 0:
        raise ValueError(f"vat: {obj.name!r} is no longer the mesh its VAT was baked for (its vertices or its "
                         f"{data.get('uv_map')!r} UV map changed): run export_vat again")
    for key in ("position", "normal"):
        name = cast(dict[str, object], data.get(key) or {}).get("exr")
        if not isinstance(name, str) or not (path.parent / name).is_file():
            raise ValueError(f"vat: the VAT's {key} texture {name!r} is not beside its manifest {str(path)!r}: "
                             "run export_vat again")
    return _VatSource(obj, data, path.parent)


def _write_vat(source: _VatSource, target: str, stem: str, staging: Path) -> dict[str, str]:
    """``source``'s textures and engine manifest written into ``staging``: the manifest's ``vat``."""
    data = source.data
    mesh = source.obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    linear = np.array(source.obj.matrix_world, dtype=np.float64)[:3, :3]
    axes = np.array(EXPORT_SETTINGS[target]["blender_to_engine"], dtype=np.float64)
    files = {"file": f"{stem}.vat.json", "position": f"T_{stem}_VATPos.exr", "normal": f"T_{stem}_VATNrm.exr"}
    for key in ("position", "normal"):
        _ = shutil.copyfile(source.folder / str(data[key]["exr"]), staging / files[key])
    engine = {"format": VAT_FORMAT, "version": 1, "target": target,
              **{key: data[key] for key in ("mode", "vertex_count", "frame_count", "frame_start", "frame_end", "fps",
                                            "width", "height", "rows_per_frame")},
              "uv_channel": mesh.uv_layers.find(str(data["uv_map"])),
              "offset_axes": (to_engine(target) @ linear).tolist(),
              "normal_axes": (axes @ np.linalg.inv(linear).T).tolist(),
              "offset_bounds": [data["bounds_min"], data["bounds_max"]],
              "position": files["position"], "normal": files["normal"]}
    (staging / files["file"]).write_text(json.dumps(engine, indent=1) + "\n", encoding="utf-8")
    return files


def _cloth_data(meshes: list[bpy.types.Object], cloth: Mapping[str, str]) -> dict[str, Any]:
    """``export_cloth``'s data for ``export_asset``'s ``cloth``, its refusals naming ``cloth`` (the
    argument they are about), not ``cloths`` (``export_cloth``'s own)."""
    try:
        return cast(dict[str, Any], _physics_module().export_cloth(meshes, None, cloths=cloth))
    except (TypeError, ValueError) as ex:
        said = str(ex)
        raise type(ex)("cloth" + said.removeprefix("cloths") if said.startswith("cloths") else f"cloth: {said}") from ex


def _chains_module() -> Any:
    """``agent.rig.chains``, imported when used, as ``_physics_module``."""
    return importlib.import_module("..rig.chains", __package__)


def _spring_bones(asset: _Asset) -> list[str]:
    """The bones of the skeleton's springs and of its colliders, which deform in the files of
    ``export_asset(springs=True)`` (an engine reads a collider off its bone's node), its springs
    and colliders checked."""
    if asset.armature is None:
        raise ValueError("springs: a static asset has no springs; export the meshes with the armature that "
                         "deforms them")
    springbone = importlib.import_module("..rig.springbone", __package__)
    springs = cast(list[dict[str, Any]], springbone._springs(asset.armature))  # the package's own reader
    if not springs:
        raise ValueError(f"springs: {asset.armature.name!r} has no springs; add them with agent.rig.set_spring")
    capsules = springbone._capsules(asset.armature)
    springbone._check_collider_bones(asset.armature, capsules)
    return list(dict.fromkeys([*(str(bone) for spring in springs for bone in spring["joints"]),
                               *(str(capsule.bone) for capsule in capsules)]))


def _write_springs(asset: _Asset, target: str, stem: str, staging: Path, manifest: dict[str, Any]) -> None:
    """The springs' file: UE5's ``<stem>.springs.json`` (``AGENT_UE``), Unity's (``VRMC_springBone``),
    or for Godot the main glTF file, holding the ``VRMC_springBone`` extension."""
    springbone = importlib.import_module("..rig.springbone", __package__)
    if target == "GODOT":
        manifest["springs"] = next(item["path"] for item in manifest["files"] if item["role"] == "mesh")
        _ = springbone.export_springbones(asset.armature, None, into_gltf=str(staging / manifest["springs"]))
        return
    manifest["springs"] = f"{stem}.springs.json"
    _ = springbone.export_springbones(asset.armature, str(staging / manifest["springs"]),
                                      format="AGENT_UE" if target == "UE5" else "VRMC_springBone")


def _combat_module() -> Any:
    return importlib.import_module("..motion.combat", __package__)


def _ragdoll(asset: _Asset) -> tuple[Any, Any]:
    """The skeleton's stored ragdoll, bodies and joints, for ``export_asset(physics=True)``."""
    if asset.armature is None:
        raise ValueError("physics: a static asset has no ragdoll; export the meshes with the armature that "
                         "deforms them")
    stored = _physics_module()._stored(asset.armature)  # the package's own reader
    if stored is None:
        raise ValueError(f"physics: {asset.armature.name!r} has no ragdoll; make one with "
                         "agent.rig.physics.ragdoll first")
    return stored


def _checked_physics(asset: _Asset, ragdoll: tuple[Any, Any] | None, target: str) -> str | None:
    """The physics file's text for ``ragdoll`` (``export_physics``, which checks its bones, bodies
    and joints against the rig), written before the export makes anything: None without one."""
    if ragdoll is None:
        return None
    assert asset.armature is not None  # _ragdoll refused a static asset
    with tempfile.TemporaryDirectory(prefix=".agent_physics_") as scratch:
        written = Path(scratch) / "physics.json"
        _ = _physics_module().export_physics(asset.armature, *ragdoll, str(written), target=target)
        return written.read_text(encoding="utf-8")


def _check_events(actions: Sequence[tuple[bpy.types.Action, Any]]) -> None:
    """Refuse, before the export makes anything, an action whose move's markers lie outside the
    frames it exports (``combat._engine_events`` raises then: the action changed since ``mark``)."""
    if not actions:
        return
    scene = bpy.context.scene
    fps = scene.render.fps / scene.render.fps_base
    combat = _combat_module()
    for action, _ in actions:
        _ = combat._engine_events(action, *_frames(action), fps)  # the module's own writer


def _float_attribute(obj: bpy.types.Object, name: str) -> bpy.types.FloatAttribute | None:
    """``obj``'s float attribute ``name`` on points or corners, else None."""
    found = next((a for a in cast(bpy.types.Mesh, obj.data).attributes if a.name == name), None)
    if isinstance(found, bpy.types.FloatAttribute) and found.domain in {'POINT', 'CORNER'}:
        return found
    return None


def _alpha_channel(meshes: Sequence[bpy.types.Object], settings: Mapping[bpy.types.Object, Any], mask: int) -> int:
    """The UV channel the alpha goes in for every mesh with an ``alpha_attribute``: after the face
    mask's (``mask``), else after every mesh's UV maps; -1 when none has one."""
    if not any(settings[mesh].alpha_attribute is not None for mesh in meshes):
        return -1
    return mask + 1 if mask >= 0 else max(len(cast(bpy.types.Mesh, mesh.data).uv_layers) for mesh in meshes)


def _toon_check(meshes: Sequence[bpy.types.Object], textures: object, target: str) -> tuple[_Toon, dict[str, str]]:
    """
    Check a toon export before anything is made: every mesh set up, none cut by the base colour's
    alpha that shades with the texture set's base colour, the images the contract needs on disk (its ILM image too: the engine gets that file, as ``agent.toon`` shades with it,
    so baked ILM channels may not be given as well), the alpha attributes there, and the face
    mask, the alpha and the highlight maps within M_AgentToon's UV channels. Returns the plan,
    and the baked maps with ``face_sdf`` taken from the SDF image's file when not given.
    """
    if target != "UE5":
        raise ValueError(f"toon=True exports for UE5 only (the M_AgentToon master material), not {target}")
    if textures is None:
        raise ValueError("toon=True needs textures: the baked maps (base_color; face_sdf for a face SDF)")
    if not isinstance(textures, Mapping):
        raise TypeError(f"textures must map baked channels to files, not {type(textures).__name__}")
    maps = {str(k): v for k, v in cast(Mapping[object, Any], textures).items()}
    toon = _toon_module()
    settings: dict[bpy.types.Object, Any] = {}
    for mesh in meshes:
        found: Any = toon.settings_of(mesh)
        if found is None:
            raise ValueError(f"toon=True: {mesh.name!r} has no toon settings: agent.toon.setup it first")
        settings[mesh] = found
        _toon_uv_check(mesh, found)
    primary = next((m for m in meshes if settings[m].sdf is not None and settings[m].face_group is not None), meshes[0])
    for mesh in meshes:
        if settings[mesh].alpha_from_base_color and not _own_base_colour(settings, mesh, primary):
            raise ValueError(f"toon=True: {mesh.name!r} cuts by its base colour's alpha (alpha_from_base_color), but "
                             f"its engine base colour is the texture set's (the primary mesh {primary.name!r}'s): "
                             "export it beside a mesh of its own image, or cut it by an alpha_attribute")
    contract = cast(dict[str, Any], toon.contract(primary, target=target))
    for key, entry in cast(dict[str, dict[str, Any]], contract["textures"]).items():
        if key == "BaseColor" or (key == "SDF" and "face_sdf" in maps):
            continue  # from the texture set
        if key == "ILM":
            given = [channel for channel in _TOON_ILM_CHANNELS if channel in maps]
            if given:
                raise ValueError(f"toon=True: textures {given} would replace the ILM image of {primary.name!r} that "
                                 "agent.toon shades with: give the ILM as that image or as baked maps, not both")
        file = str(entry["file"])
        if not file or not Path(file).is_file():
            hint = " or pass its baked file as textures['face_sdf']" if key == "SDF" else ""
            raise ValueError(f"toon=True: the {key} image of {primary.name!r} is not on disk "
                             f"({file or 'never saved'}): save it{hint}")
        if key == "SDF":
            maps["face_sdf"] = file
    contracts = {mesh: contract if mesh is primary else cast(dict[str, Any], toon.contract(mesh, target=target))
                 for mesh in meshes}
    for mesh, own in contracts.items():
        for key, entry in cast(dict[str, dict[str, Any]], own["textures"]).items():
            if mesh is primary or (key == "BaseColor" and not _own_base_colour(settings, mesh, primary)):
                continue
            file = str(entry["file"])
            if not file or not Path(file).is_file():
                raise ValueError(f"toon=True: the {key} image of {mesh.name!r} is not on disk "
                                 f"({file or 'never saved'}): save it")
    if contract["flags"]["FaceSDF"]:
        full = [m.name for m in meshes if len(cast(bpy.types.Mesh, m.data).uv_layers) >= _FACE_MASK_CHANNELS]
        if full:
            raise ValueError(f"toon=True: {', '.join(map(repr, full))} has {_FACE_MASK_CHANNELS} UV maps or more: "
                             f"the face mask needs a UV channel below {_FACE_MASK_CHANNELS} (M_AgentToon reads no "
                             "further); remove a UV map")
    for mesh in meshes:
        own = settings[mesh]
        channel = cast(bpy.types.Mesh, mesh.data).uv_layers.find(own.highlight_uv)
        if own.highlight is not None and channel >= _FACE_MASK_CHANNELS:
            raise ValueError(f"toon=True: {mesh.name!r}'s highlight UV map {own.highlight_uv!r} is UV channel {channel}: "
                             f"M_AgentToon reads channels below {_FACE_MASK_CHANNELS}; remove a UV map before it")
        if own.alpha_attribute is not None and _float_attribute(mesh, own.alpha_attribute) is None:
            raise ValueError(f"toon=True: {mesh.name!r} has no float point or corner attribute alpha_attribute "
                             f"{own.alpha_attribute!r} (agent.hair.tip_alpha makes one)")
    mask = max(len(cast(bpy.types.Mesh, m.data).uv_layers) for m in meshes) if contract["flags"]["FaceSDF"] else -1
    alpha = _alpha_channel(meshes, settings, mask)
    if alpha >= _FACE_MASK_CHANNELS:
        cut = [m.name for m in meshes if settings[m].alpha_attribute is not None]
        raise ValueError(f"toon=True: {', '.join(map(repr, cut))} need{'s' if len(cut) == 1 else ''} the alpha in UV "
                         f"channel {alpha}, after every mesh's UV maps{' and the face mask' if mask >= 0 else ''}: "
                         f"M_AgentToon reads channels below {_FACE_MASK_CHANNELS}; remove a UV map")
    return _Toon(settings, primary, contract, contracts=contracts), maps


def _toon_uv_check(obj: bpy.types.Object, settings: Any) -> None:
    """Refuse a toon whose UV map is not the mesh's first: M_AgentToon samples the images, and
    decodes the outline normals' tangent frame, in UV channel 0. Naming none, the toon shades
    with the active map (EEVEE with the one active for render): both must be the first."""
    layers = cast(bpy.types.Mesh, obj.data).uv_layers
    if len(layers) == 0:
        return
    first = layers[0].name
    named = cast(str | None, settings.uv_map)
    used = [named] if named is not None else [layer.name for layer in layers if layer.active or layer.active_render]
    wrong = [name for name in used if name != first]
    if wrong:
        which = "" if named is not None else " (none named: the active one)"
        raise ValueError(f"toon=True: {obj.name!r} shades with uv_map {wrong[0]!r}{which}, but M_AgentToon "
                         f"samples the toon's images and outline normals in UV channel 0, {first!r}: the toon's UV "
                         "map must be the mesh's first")


def _pause_outlines(session: _Session, objects: Sequence[bpy.types.Object]) -> None:
    """Leave toon outline shells (``agent.toon``'s modifier) out of the files. Off for render too:
    the FBX exporter applies any modifier shown in either, and a mesh whose modifiers it applies
    loses its shape keys."""
    toon = _toon_module()
    for obj in objects:
        modifier = cast(bpy.types.Modifier | None, toon.outline_modifier(obj))
        if modifier is None:
            continue
        for flag in ("show_viewport", "show_render"):
            if getattr(modifier, flag):
                session.later(lambda modifier=modifier, flag=flag: setattr(modifier, flag, True))
                setattr(modifier, flag, False)


def _pause_gaze(session: _Session, objects: Sequence[bpy.types.Object]) -> None:
    """Leave eyes' gaze (``agent.eyes.look``: a modifier moving their UVs) out of the files, as
    the outline: an eye is written looking ahead, its UVs as made, not with the look of the
    moment baked in. Off for render too, for the FBX exporter."""
    for obj in objects:
        for modifier in _gaze_modifiers(obj):
            for flag in ("show_viewport", "show_render"):
                if getattr(modifier, flag):
                    session.later(lambda modifier=modifier, flag=flag: setattr(modifier, flag, True))
                    setattr(modifier, flag, False)


def _bake_outline_normals(session: _Session, obj: bpy.types.Object, settings: Any) -> None:
    """Smooth outline normals in the colour attribute the settings name (``OutlineNormal``
    without one), made the active colour so the file carries it first; put back afterwards."""
    mesh = cast(bpy.types.Mesh, obj.data)
    name = str(settings.outline_attribute or "OutlineNormal")
    colors = mesh.color_attributes
    active, default = colors.active_color_name, colors.default_color_name
    def named() -> bpy.types.Attribute | None:
        return next((attribute for attribute in mesh.attributes if attribute.name == name), None)

    old = named()
    existed = old is not None
    saved: np.ndarray | None = None
    if isinstance(old, bpy.types.FloatColorAttribute) and old.domain == 'CORNER':
        saved = np.empty(len(old.data) * 4, dtype=np.float32)
        old.data.foreach_get("color", saved)

    def put_back() -> None:
        attribute = named()
        if not existed and attribute is not None:
            mesh.attributes.remove(attribute)
        elif saved is not None and isinstance(attribute, bpy.types.FloatColorAttribute):
            attribute.data.foreach_set("color", saved)
        if active:
            colors.active_color_name = active
        if default:
            colors.default_color_name = default

    session.later(put_back)
    try:
        _ = smooth_normals_to_attribute(obj, name=name, uv_map=settings.uv_map, for_unreal=True)
    except ValueError as ex:
        raise ValueError(f"toon=True: the outline normals of {obj.name!r}: {ex}") from ex
    colors.active_color_name = name


def _group_weights(obj: bpy.types.Object, group_name: str | None) -> np.ndarray:
    """Each vertex's weight in vertex group ``group_name`` (0 outside it, or without it)."""
    mesh = cast(bpy.types.Mesh, obj.data)
    group = obj.vertex_groups.get(group_name) if group_name else None
    return np.zeros(len(mesh.vertices)) if group is None else _weights.of_group(mesh, group.index)


def _bake_face_mask(session: _Session, obj: bpy.types.Object, settings: Any, index: int) -> None:
    """The face group's weight as the u of UV map ``FaceMask`` at channel ``index`` (empty maps
    pad up to it); removed afterwards."""
    mesh = cast(bpy.types.Mesh, obj.data)
    corner_verts = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corner_verts)
    _put_uv(session, obj, index, str(_toon_module().FACE_MASK_UV),
            _group_weights(obj, settings.face_group)[corner_verts], "the face mask")


def _bake_alpha(session: _Session, obj: bpy.types.Object, settings: Any, index: int) -> None:
    """The ``alpha_attribute`` as the u of UV map ``ALPHA_UV`` at channel ``index`` (empty maps pad
    up to it); removed afterwards."""
    mesh = cast(bpy.types.Mesh, obj.data)
    name = str(settings.alpha_attribute)
    found = _float_attribute(obj, name)
    if found is None:
        raise ValueError(f"toon=True: {obj.name!r} has no float point or corner attribute alpha_attribute {name!r} "
                         "(a LOD level that lost it?)")
    values = np.empty(len(found.data), dtype=np.float64)
    found.data.foreach_get("value", values)
    if found.domain == 'POINT':
        corner_verts = np.empty(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", corner_verts)
        values = values[corner_verts]
    _put_uv(session, obj, index, str(_toon_module().ALPHA_UV), values, "the alpha")


def _put_uv(session: _Session, obj: bpy.types.Object, index: int, name: str, u: npt.NDArray[np.float64],
            what: str) -> None:
    """Per-corner ``u`` as the u of UV map ``name`` at channel ``index`` (empty maps named
    ``<name>Pad`` pad up to it); removed afterwards."""
    mesh = cast(bpy.types.Mesh, obj.data)
    layers = mesh.uv_layers
    active = layers.active.name if layers.active is not None else None
    render = next((layer.name for layer in layers if layer.active_render), None)
    added: list[str] = []

    def put_back() -> None:
        for made_name in reversed(added):
            layer = layers.get(made_name)
            if layer is not None:
                layers.remove(layer)
        if active is not None and layers.get(active) is not None:
            layers.active = layers[active]
        if render is not None and layers.get(render) is not None:
            layers[render].active_render = True

    session.later(put_back)
    if len(layers) > index and layers[index].name == name:
        return  # an object sharing this mesh was given the map already: the same mesh, the same values
    while len(layers) <= index:
        made = layers.new(name=f"{name}Pad" if len(layers) < index else name, do_init=False)
        if made is None:
            raise ValueError(f"toon=True: {obj.name!r} has no room for {what} UV map (at most {_MOST_UV_MAPS})")
        added.append(made.name)
    uv = np.zeros((len(mesh.loops), 2), dtype=np.float64)
    uv[:, 0] = u
    layers[added[-1]].uv.foreach_set("vector", uv.reshape(-1))


def _prepare_toon(session: _Session, toon: _Toon, pairs: Sequence[tuple[bpy.types.Object, bpy.types.Object]]) -> None:
    """Bake what the toon material reads into each exported mesh (``pairs``: the object and the
    asset mesh whose settings it takes, a LOD level its source's): the outline normals, for a
    face SDF the face mask, at one UV channel for all, and each ``alpha_attribute`` at one
    channel after it."""
    session.toon = True
    if toon.contract["flags"]["FaceSDF"]:
        toon.mask_index = max(len(cast(bpy.types.Mesh, obj.data).uv_layers) for obj, _ in pairs)
        if toon.mask_index >= _FACE_MASK_CHANNELS:
            raise ValueError(f"toon=True: a mesh has {toon.mask_index} UV maps: the face mask needs a UV channel "
                             f"below {_FACE_MASK_CHANNELS} (M_AgentToon reads no further); remove a UV map")
    toon.alpha_index = _alpha_channel([obj for obj, _ in pairs], {obj: toon.settings[source] for obj, source in pairs},
                                      toon.mask_index)
    if toon.alpha_index >= _FACE_MASK_CHANNELS:
        raise ValueError(f"toon=True: a mesh needs the alpha in UV channel {toon.alpha_index}: M_AgentToon reads "
                         f"channels below {_FACE_MASK_CHANNELS}; remove a UV map")
    for obj, source in pairs:
        settings = toon.settings[source]
        _bake_outline_normals(session, obj, settings)
        if toon.mask_index >= 0:
            _bake_face_mask(session, obj, settings, toon.mask_index)
        if settings.alpha_attribute is not None:
            _bake_alpha(session, obj, settings, toon.alpha_index)


def _flat_texture(path: Path, colour: Sequence[float]) -> str:
    """A 4 x 4 8-bit sRGB PNG at ``path`` of the linear ``colour`` (RGB; any alpha left out, as
    the toon shades it opaque): a flat toon base colour as M_AgentToon samples it. Its name."""
    linear = np.clip(np.asarray(colour, dtype=np.float64)[:3], 0.0, 1.0)
    pixels = np.ones((4, 4, 4))
    pixels[..., :3] = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1.0 / 2.4) - 0.055)
    return write_png(path, pixels, bit_depth=8).name

#: Width and height of the ``PolishMask`` texture a toon export bakes (``T_<name>_PM``).
_POLISH_SIZE = 1024
#: Its texels where nothing is polished, as M_AgentToon reads them: no wear or AO tint, breakup
#: 0.5 (none) and a value multiplier of 1 ((1 - 0.7) / 0.6).
_POLISH_NONE = (0.0, 0.0, 0.5, 0.5)
#: The least alpha a drawn texel holds: Unreal's PNG import refills the colour of fully
#: transparent pixels, which would lose the wear, AO tint and breakup where a gradient bottoms out.
_POLISH_ALPHA_FLOOR = 1.0 / 255.0
#: Texels where faces with different polish overlap that the export tolerates (stray packing
#: overlaps); from this many it refuses, as Unreal would show one face's polish on the other.
_POLISH_OVERLAP_TEXELS = 16


def _polish_uv_problems(mesh: bpy.types.Mesh, uv_map: str, strengths: npt.NDArray[np.float32]) -> tuple[int, int]:
    """
    Why ``mesh``'s first UV map cannot carry its polish (``strengths``: per corner wear, AO tint,
    breakup and gradient): the texels at ``_POLISH_SIZE`` covered by two faces whose mean
    strengths differ (drawn twice through ``uv_map``, the highest face index winning, then the
    lowest), and the polished faces with no UV area (the engine samples them at one point of
    another face's texels).
    """
    faces = len(mesh.polygons)
    starts = np.zeros(faces, dtype=np.int64)
    totals = np.zeros(faces, dtype=np.int64)
    mesh.polygons.foreach_get("loop_start", starts)
    mesh.polygons.foreach_get("loop_total", totals)
    face_of = np.repeat(np.arange(faces), totals)
    means = np.add.reduceat(strengths.astype(np.float64), starts, axis=0) / totals[:, None]
    polished = np.maximum.reduceat(np.abs(strengths).max(axis=1), starts) > 1e-6
    uvs = np.zeros(len(mesh.loops) * 2, dtype=np.float32)
    mesh.uv_layers[uv_map].data.foreach_get("uv", uvs)
    uvs = uvs.reshape(-1, 2).astype(np.float64)
    following = np.arange(len(uvs)) + 1
    following[starts + totals - 1] = starts
    cross = uvs[:, 0] * uvs[following, 1] - uvs[following, 0] * uvs[:, 1]
    flat = int((polished & (0.5 * np.abs(np.add.reduceat(cross, starts)) < 1e-12)).sum())
    size = _POLISH_SIZE
    ids = np.ascontiguousarray(face_of.astype(np.float32))
    last, covered = _agent.uv_rasterize(mesh, uv_map, ids, 1, size, size, padding=0)
    first, _covered = _agent.uv_rasterize(mesh, uv_map, ids, 1, size, size, padding=0,
                                          face_priority=np.ascontiguousarray(-np.arange(faces, dtype=np.float32)))
    drawn = np.frombuffer(covered, dtype=np.uint8) > 0
    one = np.rint(np.frombuffer(last, dtype=np.float32)[drawn]).astype(np.int64)
    other = np.rint(np.frombuffer(first, dtype=np.float32)[drawn]).astype(np.int64)
    both = one != other
    differ = np.abs(means[one[both]] - means[other[both]]).max(axis=1) > 1e-3
    return int(differ.sum()), flat


def _polish_mask(obj: bpy.types.Object, path: Path) -> str | None:
    """
    ``obj``'s polish (``agent.polish``'s material operators: the ``agent.toon.POLISH_ATTRIBUTE``
    corner vector and ``POLISH_GRADIENT`` value) drawn through its first UV map (the toon's) into
    an 8-bit RGBA PNG at ``path``, as M_AgentToon's ``PolishMask`` reads it: R wear, G AO tint,
    B 0.5 + breakup, A (0.3 + gradient) / 0.6, and ``_POLISH_NONE`` where no face is drawn. Its
    file name, or None when ``obj`` has neither attribute. A drawn texel's A is at least
    ``_POLISH_ALPHA_FLOOR``.

    :raises ValueError: When the UV map cannot carry the polish (``_polish_uv_problems``): from
        ``_POLISH_OVERLAP_TEXELS`` texels where faces with different polish overlap, or any
        polished face with no UV area.
    """
    toon = _toon_module()
    mesh = cast(bpy.types.Mesh, obj.data)
    vector, gradient = mesh.attributes.get(toon.POLISH_ATTRIBUTE), mesh.attributes.get(toon.POLISH_GRADIENT)
    if (vector is None and gradient is None) or not len(mesh.uv_layers):
        return None
    corners = len(mesh.loops)
    values = np.zeros((corners, 5), dtype=np.float32)
    values[:, 4] = 1.0  # drawn: 0 where the image has no face, nor one near it
    if vector is not None and vector.domain == 'CORNER' and vector.data_type == 'FLOAT_VECTOR':
        found = np.zeros(corners * 3, dtype=np.float32)
        cast(bpy.types.FloatVectorAttribute, vector).data.foreach_get("vector", found)
        values[:, :3] = found.reshape(-1, 3)
    if gradient is not None and gradient.domain == 'CORNER' and gradient.data_type == 'FLOAT':
        found = np.zeros(corners, dtype=np.float32)
        cast(bpy.types.FloatAttribute, gradient).data.foreach_get("value", found)
        values[:, 3] = found
    overlaps, flat = _polish_uv_problems(mesh, mesh.uv_layers[0].name, values[:, :4])
    if overlaps >= _POLISH_OVERLAP_TEXELS or flat:
        raise ValueError(f"{obj.name!r}'s polish cannot be carried to the engine by its UV map "
                         f"{mesh.uv_layers[0].name!r}: {overlaps} texels where faces with different polish overlap, "
                         f"{flat} polished faces with no UV area; give the polished parts UV space of their own "
                         f"(agent.uv.unwrap) or clear the polish")
    values[:, 2] += 0.5
    values[:, 3] = np.clip((0.3 + values[:, 3]) / 0.6, _POLISH_ALPHA_FLOOR, 1.0)
    size = _POLISH_SIZE
    raw, _coverage = _agent.uv_rasterize(mesh, mesh.uv_layers[0].name, np.ascontiguousarray(values.ravel()), 5, size,
                                         size, padding=4)
    image = np.frombuffer(raw, dtype=np.float32).reshape(size, size, 5).astype(np.float64)
    pixels = np.where(image[..., 4:] > 0.5, image[..., :4], np.array(_POLISH_NONE))
    return write_png(path, pixels, bit_depth=8).name


#: The baked channels the toon master reads of an ILM texture (``pack.PRESETS``' ANIME_LIGHTMAP; its
#: metallic is no part of the toon's shading): without one of them, the texture holds the defaults.
_ILM_SHADES = ("specular_mask", "shadow_threshold", "ramp_id")


def _write_toon(toon: _Toon, textures: dict[str, str], stem: str, staging: Path, *, baked: Container[str]) -> dict[str, Any]:
    """
    The asset's toon contract with its own files, written as ``<stem>.toon.json`` in ``staging``:
    the primary mesh's (the texture set's base colour, ILM and SDF, and copies of its other
    images, added to ``textures``; a copy of its ILM image replaces the texture set's ILM), and
    under ``materials`` each toon mesh's own, by the name of each of its materials: ``instance``
    (the material instance its slots get: ``MI_<stem>`` for the primary's, ``MI_<stem>_<mesh>``)
    and its parameters (and ``expressions`` for an expression atlas, ``view_correctives`` for a
    head with them), its own images copied once
    each (the base colour is the asset's unless the mesh's is an image other than the primary's,
    or a flat colour, written as a texture of that colour, and the face mask's and the alpha's channels are the asset's; without an ILM image, the
    texture set's ILM, kept as ``ILMSet`` when the primary's image replaced it). A mesh with
    ``agent.polish`` material operators' strengths gets ``PolishMask``, ``T_<name>_PM`` (the
    primary's; ``T_<name>_PM_<mesh>``), baked from them (``_polish_mask``). ``baked`` holds the
    names of the maps the export was given: a texture set's ILM none of whose shading channels is
    among them changes nothing, and its materials' ``UseILM`` is off.
    """
    source = cast(dict[str, dict[str, Any]], toon.contract["textures"])
    others = [mesh for mesh in toon.contracts if mesh is not toon.primary]
    copies: dict[str, str] = {}  # an image's file: its copy's file name

    def copy(key: str, file: str) -> str:
        if file not in copies:
            original = Path(file)
            name = f"T_{stem}_{key}{original.suffix.lower() or '.png'}"
            _ = shutil.copyfile(original, staging / name)
            textures[key] = name
            copies[file] = name
        return copies[file]

    files: dict[str, dict[str, Any]] = {"BaseColor": {"file": textures["BC"], "srgb": True}}
    set_ilm = textures["ILM"]  # the UE_ANIME texture set always has one
    if "ILM" not in source:  # no ILM image: the texture set's, of baked channels or defaults
        files["ILM"] = {"file": set_ilm, "srgb": False}
    elif any("ILM" not in toon.contracts[mesh]["textures"] for mesh in others):
        kept = set_ilm.replace(f"T_{stem}_ILM", f"T_{stem}_ILMSet", 1)
        for old in staging.glob(set_ilm.replace("<UDIM>", "[0-9][0-9][0-9][0-9]")):
            _ = old.rename(staging / old.name.replace(f"T_{stem}_ILM", f"T_{stem}_ILMSet", 1))
        textures["ILMSet"] = set_ilm = kept
    if "SDF" in source:
        files["SDF"] = {"file": textures["SDF"], "srgb": False}
    polish = _polish_mask(toon.primary, staging / f"T_{stem}_PM.png")
    if polish is not None:
        textures["PolishMask"] = polish
        files["PolishMask"] = {"file": polish, "srgb": False}
    for key, entry in source.items():
        if key in files:
            continue
        if key == "ILM" and set_ilm == textures["ILM"]:  # the texture set's ILM (each UDIM tile of it) gives way
            original = Path(str(entry["file"]))
            for old in staging.glob(set_ilm.replace("<UDIM>", "[0-9][0-9][0-9][0-9]")):
                if old.name != f"T_{stem}_ILM{original.suffix.lower() or '.png'}":
                    old.unlink()
        files[key] = {"file": copy(key, str(entry["file"])), "srgb": bool(entry["srgb"])}
    mask = float(toon.mask_index)

    def alpha(own: Mapping[str, Any]) -> float:
        return float(toon.alpha_index) if own["flags"]["AlphaFromAttribute"] else -1.0

    set_shades = any(channel in baked for channel in _ILM_SHADES)

    def flags(own: Mapping[str, Any], named: Mapping[str, Any]) -> dict[str, bool]:
        used = [key for key in named if key != "ILM" or set_shades or "ILM" in own["textures"]]
        return {**own["flags"], "OutlineFromVertexColor": True, **_toon_module().feature_flags(used, own["scalars"])}

    data: dict[str, Any] = {**toon.contract, "textures": files,
                            "scalars": {**toon.contract["scalars"], "FaceMaskUV": mask, "AlphaUV": alpha(toon.contract)},
                            "flags": flags(toon.contract, files)}
    entries: dict[str, dict[str, Any]] = {}
    used = {f"MI_{stem}"}
    for mesh in [toon.primary, *others]:
        if mesh is toon.primary:
            entry: dict[str, Any] = {"instance": f"MI_{stem}",
                                     **{k: data[k] for k in ("textures", "scalars", "vectors", "flags", "expressions",
                                                             "view_correctives") if k in data}}
        else:
            own = toon.contracts[mesh]
            suffix = bpy.path.clean_name(mesh.name)
            instance = f"MI_{stem}_{suffix}"
            while instance in used:
                instance += "_"
            used.add(instance)
            own_files: dict[str, dict[str, Any]] = {"BaseColor": files["BaseColor"]}
            flat: object = toon.settings[mesh].base_color
            if not isinstance(flat, str):  # a flat colour: a texture of it, not the asset's set
                key = f"BaseColor_{instance.removeprefix(f'MI_{stem}_')}"
                textures[key] = _flat_texture(staging / f"T_{stem}_{key}.png", cast(Sequence[float], flat))
                own_files["BaseColor"] = {"file": textures[key], "srgb": True}
            for key, image in cast(dict[str, dict[str, Any]], own["textures"]).items():
                if key != "BaseColor" or _own_base_colour(toon.settings, mesh, toon.primary):
                    own_files[key] = {"file": copy(f"{key}_{suffix}", str(image["file"])), "srgb": bool(image["srgb"])}
            if "ILM" not in own_files:
                own_files["ILM"] = {"file": set_ilm, "srgb": False}
            own_polish = _polish_mask(mesh, staging / f"T_{stem}_PM_{suffix}.png")
            if own_polish is not None:
                textures[f"PolishMask_{suffix}"] = own_polish
                own_files["PolishMask"] = {"file": own_polish, "srgb": False}
            entry = {"instance": instance, "textures": own_files,
                     "scalars": {**own["scalars"], "FaceMaskUV": mask, "AlphaUV": alpha(own)}, "vectors": own["vectors"],
                     "flags": flags(own, own_files)}
            for key in ("expressions", "view_correctives"):
                if key in own:
                    entry[key] = own[key]
        for slot in mesh.material_slots:
            if slot.material is not None:
                _ = entries.setdefault(slot.material.name, entry)
    data["materials"] = entries
    (staging / f"{stem}.toon.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


# ---------------------------------------------------------------------------------------------
# Export


def _socket_entry(socket: bpy.types.Object, target: str) -> dict[str, Any]:
    data = record(socket, "agent_socket") or {}
    offset = socket.matrix_basis.to_translation()
    scale = float(EXPORT_SETTINGS[target]["per_meter"])
    location = [offset.x * scale, offset.y * scale, offset.z * scale]
    if target == "UE5":
        location[1] = -location[1]  # Unreal's bone space is the FBX bone's, mirrored in Y
    return {"name": str(data.get("name", socket.name.removeprefix("SOCKET_"))), "node": socket.name,
            "of": str(data.get("of", "")), "bone": str(data.get("bone", "")), "location": location}


@dataclass
class _Requested:
    """What the call asks to make before exporting, every argument already checked."""

    ratios: Sequence[float] | None
    collision: str | None
    sockets: list[tuple[bpy.types.Object, str, Any, str | None]]  # owner, name, location, bone


def _requested(asset: _Asset, lods: object, collision: object, sockets: object) -> _Requested:
    """Check the LOD ratios, collision and sockets the call asks to make before any is made, so a
    bad argument leaves the scene as it was."""
    ratios: Sequence[float] | None = None
    if not isinstance(lods, bool):
        if isinstance(lods, (str, bytes)) or not isinstance(lods, Sequence):
            raise TypeError(f"lods must be True, False or LOD ratios, not {type(lods).__name__}")
        ratios = cast(Sequence[float], lods)
    kind: str | None = None
    if isinstance(collision, str):
        if collision.upper() not in COLLISION_KINDS:
            raise ValueError(f"collision must be one of {', '.join(COLLISION_KINDS)}, not {collision!r}")
        kind = collision.upper()
    elif collision is not None and not isinstance(collision, bool):
        raise TypeError(f"collision must be None, False or a kind ({', '.join(COLLISION_KINDS)}), "
                        f"not {type(collision).__name__}")
    if asset.kind != "static" and collision is not False and (
            kind is not None or any(owned(m.name, "agent_collision") for m in asset.meshes)):
        raise ValueError("collision meshes are for static meshes; skeletal meshes collide through a physics asset "
                         "(collision=False leaves them out)")
    if isinstance(sockets, (str, bytes)) or not isinstance(sockets, Iterable):
        raise TypeError(f"sockets must be a list of {{name, location, bone}}, not {type(sockets).__name__}")
    specs: list[tuple[bpy.types.Object, str, Any, str | None]] = []
    for spec in sockets:
        if not isinstance(spec, Mapping):
            raise TypeError(f"a socket must be {{name, location, bone}}, not {type(spec).__name__}")
        fields = cast(Mapping[str, Any], spec)
        unknown = set(fields) - {"name", "location", "bone"}
        if unknown:
            raise ValueError(f"unknown socket fields {sorted(unknown)}; fields: name, location, bone")
        socket_name, location, bone = fields.get("name"), fields.get("location"), fields.get("bone")
        if not isinstance(socket_name, str):
            raise TypeError(f"a socket needs a name, not {socket_name!r}")
        owner = asset.armature if bone is not None else asset.meshes[0]
        if owner is None:
            raise ValueError(f"socket {socket_name!r} names a bone, but the asset has no armature")
        _ = socket_args(owner, socket_name, location, bone)
        if any(socket_name == s[1] for s in specs):
            raise ValueError(f"two sockets are named {socket_name!r}")
        specs.append((owner, socket_name, location, cast(str | None, bone)))
    return _Requested(ratios, kind, specs)


def _make(asset: _Asset, requested: _Requested) -> None:
    """Make the LOD levels, collision and sockets ``requested`` holds."""
    if requested.ratios is not None:
        for mesh in asset.meshes:
            _ = make_lods(mesh, ratios=requested.ratios)
    if requested.collision is not None:
        for mesh in asset.meshes:
            _ = make_collision(mesh, kind=requested.collision)
    for owner, socket_name, location, bone in requested.sockets:
        _ = add_socket(owner, socket_name, location=location, bone=bone)


def _unit_settings(scene: bpy.types.Scene) -> None:
    """Refuse unit settings the exporters would scale by: the expectations take 1 unit as 1 m."""
    units = scene.unit_settings
    if units.system == 'NONE' or abs(units.scale_length - 1.0) > 1e-9:
        raise ValueError(f"the scene's units must be metric or imperial with Unit Scale 1, not {units.system} with "
                         f"{units.scale_length:g}: the FBX exporter scales by them, and the engines take one "
                         "Blender unit as a metre")


def _publish(staging: Path, folder: Path, manifest: dict[str, Any]) -> None:
    """
    Move the staged files into ``folder``: the asset's files, then the import script, then
    ``manifest.json``, so a manifest is never newer than its files; a move that fails takes the
    files moved out again and puts back those they replaced. Files the asset's previous
    manifest listed and this one does not (a dropped LOD level, a renamed action) are removed. A
    folder holding another asset's export is refused: one asset per folder.
    """
    old_path = folder / "manifest.json"
    stale: list[Path] = []
    if old_path.is_file():
        try:
            old = cast(object, json.loads(old_path.read_text(encoding="utf-8")))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as ex:
            raise ValueError(f"{str(old_path)!r} is not a readable manifest: move it or export elsewhere ({ex})") from ex
        if not isinstance(old, dict) or cast(dict[str, Any], old).get("format") != MANIFEST_FORMAT:
            raise ValueError(f"{str(old_path)!r} is not an export manifest: export into another folder")
        previous = cast(dict[str, Any], old)
        if previous.get("name") != manifest["name"] or previous.get("target") != manifest["target"]:
            raise ValueError(f"{str(folder)!r} holds the {previous.get('target')} export of {previous.get('name')!r}: "
                             "export each asset into its own folder")
        keep = {item.name for item in staging.iterdir()}
        listed = [*(str(f.get("path", "")) for f in previous.get("files", []) if isinstance(f, dict)),
                  *(str(t) for t in cast(dict[str, Any], previous.get("textures") or {}).values()),
                  str(previous.get("script") or ""), str(previous.get("toon") or ""),
                  str(previous.get("chains") or ""), str(previous.get("physics") or ""),
                  str(previous.get("springs") or ""), str(previous.get("cloth") or ""),
                  *(str(v) for v in cast(dict[str, Any], previous.get("vat") or {}).values()),
                  *(str(a.get("events") or "") for a in previous.get("animations", []) if isinstance(a, dict))]
        for name in listed:
            if name and name not in keep and Path(name).name == name:  # a bare file name in this folder
                stale.append(folder / name)
    staged = sorted(staging.iterdir(), key=lambda p: (p.name == "manifest.json", p.suffix == ".py", p.name))
    for item in staged:
        if (folder / item.name).is_dir():
            raise ValueError(f"{str(folder / item.name)!r} is a folder: the export would write a file there")
    move_in(staging, folder, [item.name for item in staged])  # all or nothing: a failed move puts the old back
    for path in stale:
        path.unlink(missing_ok=True)


@returns("format", "target", "name", "kind", "blender", "fps", "units", "axes", "files", "lods",
          "collision", "sockets", "animations", "textures", "issues", "manifest_path",
          optional=("script", "toon", "physics", "springs", "lightmap", "cloth", "chains", "vat"),
          nested={"units": ("per_meter", "unit_bones?"), "axes": ("front", "up"), "lightmap": ("uv_index", "resolution"),
                  "vat": ("file", "position", "normal"),
                  "lods": ("level", "ratio", "screen_size", "file", "morph_targets"),
                  "collision": ("name", "kind", "of"),
                  "animations": ("action", "file", "frames", "start", "end", "events?", "root_motion?",
                                 "morph_curves?"),
                  "textures": ("*",), "issues": ("code", "object", "message", "fix", "data")})
def export_asset(
    objects: Sequence[bpy.types.Object] | bpy.types.Object,
    *,
    target: str,
    out_dir: str,
    name: str | None = None,
    lods: bool | Sequence[float] = True,
    collision: bool | str | None = None,
    sockets: Sequence[Mapping[str, Any]] = (),
    animations: Sequence[str] | bool | None = None,
    textures: Mapping[str, str] | None = None,
    check_first: bool = True,
    toon: bool = False,
    physics: bool = False,
    springs: bool = False,
    cloth: Mapping[str, str] | None = None,
    chains: bool = False,
    unit_bones: bool = False,
    vat: bool = False,
) -> dict[str, Any]:
    """
    Write an asset the way ``target``'s importer takes it (``EXPORT_SETTINGS`` says how), with
    ``manifest.json`` listing every file and what the engine should find in it (``verify`` reads
    them back against it).

    ``objects`` are meshes and at most one armature (the meshes' armature comes along): a
    skeletal asset if the armature deforms them, else a static one. Their LOD levels, collision
    and sockets (``make_lods``, ``make_collision``, ``add_socket``) come along too.

    Files (``<name>`` cleaned by ``bpy.path.clean_name``):

    - UE5: ``SM_<name>.fbx`` / ``SK_<name>.fbx`` with collision (UCX_ and the rest) and static
      sockets; ``..._LOD<n>.fbx`` per LOD level; ``A_<action>.fbx`` per action; ``T_<name>_BC``,
      ``_N`` (DirectX) and ``_ORM.png``; ``import_<name>.py``, an Unreal Editor script that imports
      it all with the right options, sets LOD screen sizes (a skeletal mesh's need the
      BlenderAgentRuntime plugin in the project), adds bone sockets and makes a material
      instance. With ``toon``: the ``UE_ANIME`` texture set (adding ``_ILM``, and ``_SDF`` for a
      face SDF), ``<name>.toon.json`` (``agent.toon.contract`` with these files, and each toon
      mesh's own under ``materials``), ``_PM`` for a mesh polished (``agent.polish``'s material
      operators), and a script that gives every material slot an instance
      of ``M_AgentToon`` with its mesh's contract parameters (``MI_<name>``, and
      ``MI_<name>_<mesh>`` for each other toon mesh) and that instance's ``_Outline`` of
      ``M_AgentOutline`` as the slot's overlay material.
    - UNITY: ``<name>.fbx`` with the LOD levels as ``<mesh>_LOD<n>`` (Unity's LOD Group naming)
      and sockets; ``<name>_Collision.fbx`` (convex mesh collider shapes); ``<name>@<action>.fbx``
      per action; ``<name>_Albedo``, ``_Normal`` (OpenGL) and ``_MaskMap.png`` (metallic,
      occlusion, detail mask, smoothness).
    - GODOT: ``<name>.glb`` with collision as ``-convcolonly`` nodes; ``<name>_LOD<n>.glb``;
      ``<name>@<action>.glb``; ``<name>_albedo``, ``_normal`` and ``_orm.png``.

    Action files hold the skeleton (deform bones and their parents) and the action baked on every
    frame of its range, no mesh. For UE5, an action that also plays a mesh's shape keys (a slot named
    after them: ``agent.motion.combat.smear``'s smear) holds that mesh too, untriangulated, its
    keys playing the action, so that Unreal reads their curves into the sequence; its entry in
    ``animations`` names those keys under ``morph_curves``. An action with a move (``agent.motion.combat.mark``) also writes
    ``<name>@<action>.events.json`` (``AGENT_EVENTS``: the move, a notify for each of its markers
    and events and a window for each cancel window, frames and seconds from the animation's
    start), its entry in ``animations`` naming it under ``events``; an action whose travel
    ``combat.root_motion`` put on its root has ``root_motion`` there, and the Unreal script
    enables root motion on it and adds the notifies (Montage Notifies named after them, on a
    ``BlenderAgent`` track). Files are written to a staging folder first and moved into
    ``out_dir`` only when all were written, ``manifest.json`` last; files an earlier export of the
    same asset listed and this one does not are removed. One asset per folder: a folder holding
    another asset's export is refused. The scene's selection, names, visibility, frame range and
    actions, the armature's pose and every channel its actions animate (custom properties,
    B-Bone values, the armature object's own transform) are as before afterwards, whether the
    export ends well or not; LOD levels, collision and sockets the call asked for stay
    made (every argument is checked before any is). The scene's units must be metric or imperial
    with Unit Scale 1: the engines take one Blender unit as a metre.

    :param target: ``UE5``, ``UNITY`` or ``GODOT``.
    :param lods: True: the levels ``make_lods`` made; False: none; ratios: make them first.
    :param collision: None: the collision ``make_collision`` made; False: none; a kind
        (``CONVEX``, ``BOX``, ``SPHERE``, ``CAPSULE``): make it first. Static assets only.
    :param sockets: Sockets to add first: ``{name, location, bone}`` (on the first mesh, or the
        armature's bone).
    :param animations: None: every action animating the armature's bones; False: none; or names.
    :param textures: Baked maps (channel to PNG file, as ``bake_channels`` returns) to write as
        the engine's texture set.
    :param check_first: Run ``check`` and refuse issues the engine would show broken (negative
        scale, several root bones, too many influences; ``fix`` mends the last); the rest go in
        the manifest's ``issues``.
    :param toon: UE5 only. Export for the toon master material: every mesh needs
        ``agent.toon.setup``, and ``textures`` the baked maps (the face SDF's ``face_sdf``, else
        its image's file). The asset's contract is that of its first mesh with a face SDF, else
        its first. Its ILM image, when it has one, is copied as ``_ILM`` (baked ILM channels
        are then refused); every image it names must be saved. The contract's ``materials``
        holds, by material name, each toon mesh's own: ``instance`` (its material instance) and
        its parameters, its own images copied as ``_<map>_<mesh>`` (the base colour is the
        asset's unless the mesh's is an image other than the contract mesh's, such as an eye's; the
        face mask's channel is the asset's; without an ILM image, the texture set's ILM, kept as
        ``_ILMSet`` when the primary's image replaced it); every image must be saved. Each mesh's toon UV map
        (``uv_map``, else the active one) must be its first: M_AgentToon samples UV channel 0.
        In the files (not in the scene)
        each mesh, LOD levels too, carries its smooth outline normals as its first colour set
        (``normals.smooth_normals_to_attribute``, written as stored) and, for a face SDF, the
        face group's weight as the u of UV map ``FaceMask``, at the contract's ``FaceMaskUV``
        channel on every mesh (empty maps pad up to it), which must be below 4: a face SDF needs
        meshes with at most 3 UV maps; and on each mesh with an ``alpha_attribute``, its value as
        the u of UV map ``AlphaMask`` at the channel after (``AlphaUV``), which must be below 4
        too, as must a highlight's UV map. Outline shells are never written, toon or not.
    :param physics: Write the skeleton's ragdoll (``agent.rig.physics.ragdoll``, and its joints:
        those ``joint_limits`` stored, else its defaults) as ``<name>.physics.json``
        (``export_physics``, in the target's axes and units). The UE5 script has the editor make
        the physics asset when the import made none (5.9's Interchange import does not), then
        builds the JSON's bodies and joints on it through BlenderAgent's BlenderAgentRuntime plugin
        (Unreal 5.9's Python cannot shape physics bodies); without the plugin the asset keeps the
        bodies Unreal makes from the bones, and the script logs that the JSON was not applied.
    :param springs: Write the skeleton's springs and colliders (``agent.rig.set_spring``,
        ``set_colliders``): UE5 as ``<name>.springs.json`` (``export_springbones``' ``AGENT_UE``),
        Unity as ``<name>.springs.json`` in the ``VRMC_springBone`` format (Unity's FBX path has
        no glTF extension), Godot as the ``VRMC_springBone`` extension in the main ``.glb``. The
        springs' bones are written as deform bones (in the files, not in the scene), so the
        files keep their tips.
    :param cloth: UE5 and a skeletal asset only: write the cloths of the meshes' materials it
        names, each with its preset (``agent.rig.physics.CLOTH_PRESETS``), as ``<name>.cloth.json``
        (``agent.rig.physics.export_cloth``: each vertex of the material's faces with its
        ``cloth_mask`` max distance). The script binds a cloth to the material's section at LOD 0
        through BlenderAgent's BlenderAgentRuntime plugin (5.9's Python cannot make cloth);
        without the plugin it logs that the file was not applied.
    :param chains: UE5 only: write the skeleton's retarget chains (``agent.rig.export_chains``:
        the hips as the retarget root; the spine, neck, head, clavicles, arms, legs, toes and
        fingers; with ``springs``, the springs' chains) as ``<name>.chains.json``, from which
        ``tools/agent/unreal/anim.py`` builds the IK rig, retargeter and Control Rig.
    :param unit_bones: UE5 skeletal assets only: write the skeleton in centimetres with scale 1
        on the armature node and every bone, each bone where it was (by default the node holds
        the unit scale times the rig's, 100 for an unscaled rig, which Unreal keeps on the root
        bone). Unreal's IK retargeter strips bone scale, so a skeleton retargeted from such a
        root comes out at 1/100 of its size: ``tools/agent/unreal/anim.py`` needs this. The
        manifest's ``units`` then holds ``unit_bones`` and its files' ``armature_scale`` is 1;
        the meshes, their places and the animations are as before. The rig's scale must be
        uniform. The scene is not changed: only what Blender's FBX exporter writes.
    :param vat: UE5 only: the asset is one mesh ``agent.vfx.export_vat`` made (the mesh its
        ``_vat.json`` names, on its own: a static asset); write its vertex animation textures as
        ``T_<name>_VATPos.exr`` and ``T_<name>_VATNrm.exr`` and ``<name>.vat.json``
        (``AGENT_VAT``: its frames, frame rate and texture layout as ``export_vat`` gave them;
        ``uv_channel``, the file's UV channel of its ``vat_index`` map; ``offset_axes`` and
        ``normal_axes``, the 3x3 matrices taking an offset and a normal of the textures (the
        object's space, metres) to the engine's axes and units where the file puts the mesh
        (``to_engine`` times its world matrix; the axes times the inverse transpose);
        ``offset_bounds``, the offsets' ``bounds_min`` and ``bounds_max``), from which
        ``tools/agent/unreal/fx.py`` builds a Niagara system playing it.
    :return: The manifest, with ``manifest_path``: ``format``, ``target``, ``name``, ``kind``,
        ``blender``, ``fps``, ``units``, ``axes``, ``files``, ``lods`` (each level's ``level``,
        ``ratio``, ``screen_size``, ``file`` and ``morph_targets``: the shape keys its meshes
        write, every level the same when ``make_lods`` kept them), ``collision``,
        ``sockets``, ``animations``, ``textures``, ``issues``, ``script`` for UE5, ``toon``
        (the contract's file) with ``toon``, ``physics`` (the JSON's file) with ``physics``,
        ``springs`` (the file holding them) with ``springs``, ``cloth`` and ``chains`` (their
        files) with those, ``vat`` (``file``, ``position`` and ``normal``: its files) with
        ``vat``, and ``lightmap`` (``uv_index``: the
        UV channel, ``resolution``) for a static asset whose meshes have lightmap UVs
        (``agent.uv.lightmap``): the UE5 script then generates none and sets the mesh's lightmap
        channel and resolution from it. Every mesh of the asset needs them, on one channel.
    """
    if not isinstance(target, str) or target.upper() not in TARGETS:  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"target must be one of {', '.join(TARGETS)}, not {target!r}")
    target = target.upper()
    if not isinstance(out_dir, str) or not out_dir.strip():  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"out_dir must name a folder, not {out_dir!r}")
    if not isinstance(cast(object, check_first), bool):  # MCP callers send any JSON type
        raise TypeError(f"check_first must be true or false, not {check_first!r}")
    if not isinstance(cast(object, toon), bool):  # MCP callers send any JSON type
        raise TypeError(f"toon must be true or false, not {toon!r}")
    if not isinstance(cast(object, physics), bool):  # MCP callers send any JSON type
        raise TypeError(f"physics must be true or false, not {physics!r}")
    if not isinstance(cast(object, springs), bool):  # MCP callers send any JSON type
        raise TypeError(f"springs must be true or false, not {springs!r}")
    if cloth is not None and not isinstance(cast(object, cloth), Mapping):  # MCP callers send any JSON type
        raise TypeError(f"cloth must map material names to presets, not {cloth!r}")
    if cloth is not None and target != "UE5":
        raise ValueError(f"cloth: only UE5's import builds cloth from the file, not {target}'s")
    if not isinstance(cast(object, chains), bool):  # MCP callers send any JSON type
        raise TypeError(f"chains must be true or false, not {chains!r}")
    if chains and target != "UE5":
        raise ValueError(f"chains: only UE5's animation setup (tools/agent/unreal/anim.py) reads them, not {target}'s")
    if not isinstance(cast(object, unit_bones), bool):  # MCP callers send any JSON type
        raise TypeError(f"unit_bones must be true or false, not {unit_bones!r}")
    if unit_bones and target != "UE5":
        raise ValueError(f"unit_bones: only UE5's skeletons need unit-scale bones (its IK retargeter strips bone "
                         f"scale), not {target}'s")
    if not isinstance(cast(object, vat), bool):  # MCP callers send any JSON type
        raise TypeError(f"vat must be true or false, not {vat!r}")
    if vat and target != "UE5":
        raise ValueError(f"vat: only UE5's effects (tools/agent/unreal/fx.py) read it, not {target}'s")
    _unit_settings(bpy.context.scene)
    asset = _gather(objects)
    vat_source = _vat_source(asset) if vat else None
    if cloth is not None and asset.armature is None:
        raise ValueError("cloth: a static asset has no skeletal mesh for the script to bind cloth to; export the "
                         "meshes with the armature that deforms them")
    if chains and asset.armature is None:
        raise ValueError("chains: a static asset has no skeleton; export the meshes with the armature that deforms them")
    if unit_bones:
        if asset.armature is None:
            raise ValueError("unit_bones: a static asset has no skeleton; export the meshes with the armature that "
                             "deforms them")
        scale = _rig_scale(asset.armature)
        if float(np.ptp(scale)) > 1e-6 * float(np.max(scale)):
            raise ValueError(f"unit_bones: {asset.armature.name!r}'s scale is not uniform "
                             f"({', '.join(f'{v:g}' for v in scale)}): apply it first (Object > Apply > Scale)")
    lightmap = _lightmap(asset, lods)
    plan: _Toon | None = None
    if toon:
        plan, textures = _toon_check(asset.meshes, textures, target)
    ragdoll = _ragdoll(asset) if physics else None
    spring_bones = _spring_bones(asset) if springs else []
    stem = _asset_name(name, asset)
    actions = _actions(asset, animations)
    smears = {action.name: _morph_carriers(asset.meshes, action) for action, _ in actions} if target == "UE5" else {}
    requested = _requested(asset, lods, collision, sockets)
    parts = [*asset.meshes, *([asset.armature] if asset.armature is not None else [])]
    # The sockets the file will hold, made or asked for: glTF also keeps the bones they ride.
    socket_bones = [*(s.parent_bone for o in parts for s in owned(o.name, "agent_socket")
                      if s.parent is asset.armature and s.parent_type == 'BONE'),
                    *(bone for _, _, _, bone in requested.sockets if bone is not None)]
    issues: list[Issue] = check(parts, target=target, socket_bones=socket_bones)
    blocking = [issue for issue in issues if issue.code in _BLOCKING]
    if check_first and blocking:
        raise ValueError("the engine would show these broken (agent.export.fix mends influences; "
                         "check_first=False exports anyway): " + "; ".join(i.message for i in blocking))
    physics_text = _checked_physics(asset, ragdoll, target)
    cloth_data = None if cloth is None else _cloth_data(asset.meshes, cloth)
    chains_data = (None if not chains or asset.armature is None
                   else _chains_module().export_chains(asset.armature, springs=springs))
    _check_events(actions)
    _make(asset, requested)
    levels = _levels(asset.meshes) if lods is not False else []
    hulls = [] if collision is False else [h for m in asset.meshes for h in sorted(owned(m.name, "agent_collision"),
                                                                                   key=lambda o: o.name)]
    socket_objects = [s for o in parts for s in owned(o.name, "agent_socket")]
    folder = Path(bpy.path.abspath(out_dir))
    folder.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".agent_export_", dir=folder))
    try:
        manifest = _export(asset, target, stem, staging, levels, hulls, socket_objects, actions, plan,
                           deform=spring_bones, unit_bones=unit_bones, smears=smears)
        if lightmap is not None:
            manifest["lightmap"] = lightmap
        if springs:
            _write_springs(asset, target, stem, staging, manifest)
        manifest["textures"] = _textures(textures, target, stem, staging, "UE_STANDARD" if plan is None else "UE_ANIME")
        contract = None if plan is None else _write_toon(plan, manifest["textures"], stem, staging,
                                                              baked=cast(Mapping[str, str], textures))
        if contract is not None:
            manifest["toon"] = f"{stem}.toon.json"
        if physics_text is not None:
            manifest["physics"] = f"{stem}.physics.json"
            (staging / manifest["physics"]).write_text(physics_text, encoding="utf-8")
        if cloth_data is not None:
            manifest["cloth"] = f"{stem}.cloth.json"
            (staging / manifest["cloth"]).write_text(json.dumps(cloth_data), encoding="utf-8")
        if chains_data is not None:
            manifest["chains"] = f"{stem}.chains.json"
            (staging / manifest["chains"]).write_text(json.dumps(chains_data, indent=1) + "\n", encoding="utf-8")
        if vat_source is not None:
            manifest["vat"] = _write_vat(vat_source, target, stem, staging)
        manifest["issues"] = [issue.as_dict() for issue in issues]
        if target == "UE5":
            manifest["script"] = f"import_{stem}.py"
            events = {a["events"]: json.loads((staging / a["events"]).read_text(encoding="utf-8"))
                      for a in manifest["animations"] if a.get("events")}
            (staging / manifest["script"]).write_text(unreal_script(manifest, str(folder), toon=contract,
                                                                    events=events), encoding="utf-8")
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        _publish(staging, folder, manifest)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return {**manifest, "manifest_path": str(folder / "manifest.json")}


def _export(asset: _Asset, target: str, stem: str, staging: Path, levels: list[dict[str, Any]],
            hulls: list[bpy.types.Object], socket_objects: list[bpy.types.Object],
            actions: list[tuple[bpy.types.Action, bpy.types.ActionSlot]], toon: _Toon | None = None, *,
            deform: Sequence[str] = (), unit_bones: bool = False,
            smears: Mapping[str, list[tuple[bpy.types.Object, bpy.types.ActionSlot, list[str]]]] | None = None
            ) -> dict[str, Any]:
    """The files of the asset, written in ``staging``, and their manifest; ``deform``: bones written
    as deform bones too (the export writes deform bones only); ``unit_bones``: the skeleton with
    scale 1 on every node (``export_asset``)."""
    settings = EXPORT_SETTINGS[target]
    file_format = str(settings["format"])
    extension = ".glb" if file_format == "GLTF" else ".fbx"
    static = asset.kind == "static"
    armature = asset.armature
    if not static and hulls:
        raise ValueError("collision meshes are for static meshes; skeletal meshes collide through a physics asset")
    scene = bpy.context.scene
    fps = scene.render.fps / scene.render.fps_base
    base = (("SM_" if static else "SK_") + stem) if target == "UE5" else stem
    axes = np.array(settings["blender_to_engine"], dtype=np.float64)
    manifest: dict[str, Any] = {
        "format": MANIFEST_FORMAT, "target": target, "name": stem, "kind": asset.kind,
        "blender": bpy.app.version_string, "fps": fps,
        "units": {"per_meter": settings["per_meter"], **({"unit_bones": True} if unit_bones else {})},
        # Where Blender's front (-Y) and up (+Z) point in the engine.
        "axes": {"front": (axes @ np.array([0.0, -1.0, 0.0])).tolist(), "up": (axes @ np.array([0.0, 0.0, 1.0])).tolist()},
        "files": [], "lods": [], "collision": [], "sockets": [], "animations": [],
    }
    session = _Session()
    try:
        bones = armature.data.bones if armature is not None and isinstance(armature.data, bpy.types.Armature) else None
        for bone in [] if bones is None else [bones[name] for name in deform if not bones[name].use_deform]:
            session.later(functools.partial(setattr, bone, "use_deform", False))
            bone.use_deform = True
        # Each mesh written, LOD levels too, with the asset mesh whose settings it takes.
        pairs = [*((m, m) for m in asset.meshes),
                 *((obj, m) for level in levels for m, obj in zip(asset.meshes, level["objects"], strict=True))]
        _pause_outlines(session, [obj for obj, _ in pairs])
        _pause_gaze(session, [obj for obj, _ in pairs])
        if toon is not None:
            _prepare_toon(session, toon, pairs)
        names: dict[bpy.types.Object, str] = {}
        armature_node = settings["armature_node"] if armature is not None else None
        if (target == "UE5" and armature is not None and isinstance(armature.data, bpy.types.Armature)
                and ue_root_node(armature.data)):
            armature_node = UE_ROOT  # Unreal keeps the node, as the one root bone above them (see UE_ROOT)
        if armature is not None and armature_node:
            names[armature] = str(armature_node)
        # The armature node's scale in the file: the unit scale times the rig's own, evaluated as
        # the FBX exporter evaluates it (uniform; a non-uniform one is SCALE_NON_UNIFORM's).
        # Unreal bakes a node it drops into the reference pose, and the import script gives its
        # animations the same (_unreal.py).
        node_scale = None
        if armature is not None and armature_node:
            node_scale = float(settings["per_meter"]) * float(np.mean(_rig_scale(armature)))
        if unit_bones and armature is not None:
            # The exporter moves the node's scale into the bones' translations (_unit_bones).
            session.unit_bones = (armature, float(settings["per_meter"]) * float(np.mean(_rig_scale(armature))))
            node_scale = 1.0 if armature_node else None
        for hull in hulls:
            data = record(hull, "agent_collision") or {}
            owner, kind, index = str(data.get("of", "")), str(data.get("kind", "CONVEX")), int(data.get("index", 0))
            names[hull] = (f"{hull.name}{_GODOT_COLLISION}" if target == "GODOT"
                           else f"{COLLISION_KINDS.get(kind, 'UCX')}_{owner}_{index:02d}")
            manifest["collision"].append({"name": names[hull], "kind": kind, "of": owner})
        inline_lods = bool(levels) and not settings["lod_files"]
        if inline_lods:
            for mesh in asset.meshes:
                names[mesh] = f"{mesh.name}_LOD0"
            for level in levels:
                for mesh, obj in zip(asset.meshes, level["objects"], strict=True):
                    names[obj] = f"{mesh.name}_LOD{level['level']}"
        # In the main file: UE skeletal meshes take bone sockets from the import script instead.
        in_file = [s for s in socket_objects if not (target == "UE5" and not static and s.parent_type == 'BONE')]
        for socket in socket_objects:
            manifest["sockets"].append(_socket_entry(socket, target))
        for obj, new_name in names.items():
            session.rename(obj, new_name)

        def entry(path: str, role: str, objects: Sequence[bpy.types.Object], meshes: Sequence[bpy.types.Object],
                  **extra: Any) -> dict[str, Any]:
            item: dict[str, Any] = {"path": path, "role": role, **extra}
            item["meshes"] = [_expect_mesh(m, m.name, target) for m in meshes]
            item["nodes"] = sorted(o.name for o in objects)
            item["bones"] = _bones(armature, file_format, objects) if armature is not None else None
            item["armature_node"] = armature_node
            item["armature_scale"] = node_scale
            return item

        skeleton = [armature] if armature is not None else []
        main_meshes = list(asset.meshes)
        main = [*skeleton, *main_meshes, *in_file]
        if inline_lods:
            main_meshes += [obj for level in levels for obj in level["objects"]]
            main += [obj for level in levels for obj in level["objects"]]
        if target != "UNITY":
            main += hulls
        path = f"{base}{extension}"
        _write(session, target, staging / path, main, static=static)
        manifest["files"].append(entry(path, "mesh", main, main_meshes, hulls=[names[h] for h in hulls
                                                                            if target != "UNITY"]))
        lod0 = record(asset.meshes[0], "agent_lod") or {}
        if levels:
            manifest["lods"].append({"level": 0, "ratio": 1.0, "screen_size": float(lod0.get("screen_size", 1.0)),
                                     "file": path, "morph_targets": _morph_targets(asset.meshes, file_format)})
        for level in levels:
            lod_path = path if inline_lods else f"{base}_LOD{level['level']}{extension}"
            if not inline_lods:
                objects = [*skeleton, *level["objects"]]
                _write(session, target, staging / lod_path, objects, static=static)
                manifest["files"].append(entry(lod_path, "lod", objects, level["objects"], level=level["level"]))
            manifest["lods"].append({"level": level["level"], "ratio": level["ratio"],
                                     "screen_size": level["screen_size"], "file": lod_path,
                                     "morph_targets": _morph_targets(level["objects"], file_format)})
        if target == "UNITY" and hulls:
            collision_path = f"{stem}_Collision.fbx"
            _write(session, target, staging / collision_path, hulls, static=True)
            manifest["files"].append(entry(collision_path, "collision", hulls, [], hulls=[names[h] for h in hulls]))
        taken: set[str] = set()
        for action, slot in actions:
            clean = bpy.path.clean_name(action.name)
            anim_path = (f"A_{clean.removeprefix('A_')}.fbx" if target == "UE5" else f"{stem}@{clean}{extension}")
            if anim_path in taken:
                raise ValueError(f"two actions would both write {anim_path!r}: rename one")
            taken.add(anim_path)
            assert armature is not None
            frames = _frames(action)
            session.play(armature, action, slot, frames)
            # A smear's curve rides in the sequence: Unreal reads it from the mesh's keys in the file.
            # Untriangulated: the exporter triangulates a copy of the mesh, whose keys play nothing.
            carriers = (smears or {}).get(action.name, [])
            for carrier, key_slot, _ in carriers:
                session.play_keys(carrier, action, key_slot)
            carried = [carrier for carrier, _, _ in carriers]
            _write(session, target, staging / anim_path, [armature, *carried], animate=True, static=False,
                   triangulate=not carried)
            count = frames[1] - frames[0] + 1
            manifest["files"].append(entry(anim_path, "animation", [armature, *carried], carried,
                                           action=action.name, frames=count))
            animation: dict[str, Any] = {"action": action.name, "file": anim_path, "frames": count,
                                         "start": frames[0], "end": frames[1]}
            curves = list(dict.fromkeys(name for _, _, names in carriers for name in names))
            if curves:
                animation["morph_curves"] = curves
            combat = _combat_module()
            events = combat._engine_events(action, frames[0], frames[1], fps)  # the module's own writer
            if events is not None:
                animation["events"] = f"{stem}@{clean}.events.json"
                (staging / animation["events"]).write_text(json.dumps(events, indent=2), encoding="utf-8")
            if combat._root_motion_of(action):
                animation["root_motion"] = True
            manifest["animations"].append(animation)
    except BaseException as ex:
        try:
            session.restore()
        except Exception as failure:  # noqa: BLE001 - the export's own error is the one to see
            ex.add_note(f"putting the scene back afterwards failed too: {type(failure).__name__}: {failure}")
        raise
    session.restore()
    return manifest


# ---------------------------------------------------------------------------------------------
# Verify


def _engine_linear(scene: FileScene, target: str) -> np.ndarray:
    """How ``target``'s importer maps the file's scene into the engine's (axes and units)."""
    if scene.format == "GLTF" or scene.axes is None:
        return np.eye(3) * (float(EXPORT_SETTINGS[target]["per_meter"]))
    reading = EXPORT_SETTINGS[target].get("fbx_import")
    if reading is None:
        raise ValueError(f"{target} does not import FBX files here")
    up_file, front_file, coord_file = scene.axes
    up = np.array(reading["up"], dtype=np.float64)
    front = np.array(reading["front"], dtype=np.float64)
    turn = np.column_stack((up, front, np.cross(up, front))) @ np.column_stack((up_file, front_file, coord_file)).T
    return np.diag(np.array(reading["mirror"], dtype=np.float64)) @ turn * (scene.unit_scale * float(reading["per_cm"]))


_ROLES = ("mesh", "lod", "collision", "animation")


def _bare(name: object, what: str) -> str:
    """``name`` if it is a file name in the manifest's folder (no folders, not absolute)."""
    if not isinstance(name, str) or not name or name in (".", "..") or Path(name).name != name or "\\" in name:
        raise ValueError(f"{what} must be a file name in the manifest's folder, not {name!r}")
    return name


def _manifest(path: Path) -> dict[str, Any]:
    """The export manifest at ``path``, its shape checked."""
    try:
        loaded = cast(object, json.loads(path.read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as ex:
        raise ValueError(f"cannot read the manifest {str(path)!r}: {ex}") from ex
    if not isinstance(loaded, dict) or cast(dict[str, Any], loaded).get("format") != MANIFEST_FORMAT:
        raise ValueError(f"{str(path)!r} is not an export manifest ({MANIFEST_FORMAT})")
    manifest = cast(dict[str, Any], loaded)
    if manifest.get("target") not in EXPORT_SETTINGS:
        raise ValueError(f"the manifest's target must be one of {', '.join(EXPORT_SETTINGS)}, not "
                         f"{manifest.get('target')!r}")
    files = cast(object, manifest.get("files"))
    if not isinstance(files, list) or not all(isinstance(f, dict) for f in cast(list[object], files)):
        raise ValueError("the manifest's files must be a list of entries")
    entries = cast(list[dict[str, Any]], files)
    for item in entries:
        _ = _bare(item.get("path"), "a manifest file's path")
        if item.get("role") not in _ROLES:
            raise ValueError(f"a manifest file's role must be one of {', '.join(_ROLES)}, not {item.get('role')!r}")
        if not isinstance(item.get("nodes", []), list) or not isinstance(item.get("meshes", []), list):
            raise TypeError(f"the manifest entry for {item['path']!r} is malformed (nodes and meshes are lists)")
    if not any(item["role"] == "mesh" for item in entries):
        raise ValueError("the manifest lists no mesh file: there is nothing to verify")
    textures = cast(object, manifest.get("textures") or {})
    if not isinstance(textures, dict):
        raise TypeError("the manifest's textures must map maps to file names")
    for key, name in cast(dict[str, object], textures).items():
        _ = _bare(name, f"texture {key!r}")
    if manifest.get("script"):
        _ = _bare(manifest["script"], "the import script")
    if manifest.get("toon"):
        _ = _bare(manifest["toon"], "the toon contract")
    if manifest.get("physics"):
        _ = _bare(manifest["physics"], "the physics file")
    if manifest.get("cloth"):
        _ = _bare(manifest["cloth"], "the cloth file")
    if manifest.get("springs"):
        _ = _bare(manifest["springs"], "the springs' file")
    if manifest.get("chains"):
        _ = _bare(manifest["chains"], "the chains file")
    if manifest.get("vat"):
        vat_files = cast(object, manifest["vat"])
        if not isinstance(vat_files, dict):
            raise ValueError("the manifest's vat must map file, position and normal to file names")
        for key in ("file", "position", "normal"):
            _ = _bare(cast(dict[str, object], vat_files).get(key), f"the VAT's {key} file")
    animations = cast(object, manifest.get("animations") or [])
    if not isinstance(animations, list) or not all(isinstance(a, dict) for a in cast(list[object], animations)):
        raise ValueError("the manifest's animations must be a list of entries")
    for animation in cast(list[dict[str, Any]], animations):
        if animation.get("events"):
            _ = _bare(animation["events"], "an animation's events file")
    return manifest


def _events_file(path: Path) -> bool:
    """Whether ``path`` is an events file (``AGENT_EVENTS``)."""
    try:
        data = cast(object, json.loads(path.read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    return isinstance(data, dict) and cast(dict[str, Any], data).get("format") == "AGENT_EVENTS"


def _unreal_tools() -> Path:
    """The folder holding BlenderAgent's ``tools/agent/unreal`` (``roundtrip.py``):
    ``BLENDER_AGENT_UE_TOOLS``, else this source checkout's, else the install's
    (``<BLENDER_AGENT_ROOT, default ~/BlenderAgent>/install/unreal``, which ``install.sh`` fills)."""
    named = os.environ.get("BLENDER_AGENT_UE_TOOLS")
    if named:
        candidates = [Path(named).expanduser()]
    else:
        candidates = [Path(__file__).resolve().parents[4] / "tools" / "agent" / "unreal",
                      Path(os.environ.get("BLENDER_AGENT_ROOT", "~/BlenderAgent")).expanduser() / "install" / "unreal"]
    for folder in candidates:
        if (folder / "roundtrip.py").is_file():
            return folder
    raise FileNotFoundError("unreal=True needs BlenderAgent's tools/agent/unreal (its roundtrip.py): set "
                            "BLENDER_AGENT_UE_TOOLS to that folder; looked in " + ", ".join(str(c) for c in candidates))


def _roundtrip_module() -> Any:
    """``tools/agent/unreal/roundtrip.py`` (Blender-free, not part of this package), loaded afresh."""
    source = _unreal_tools() / "roundtrip.py"
    spec = importlib.util.spec_from_file_location("agent_unreal_roundtrip", source)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"cannot load {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@returns("ok", "target", "checks", "failed", "toon", optional=("unreal",),
          nested={"checks": ("file", "check", "ok", "expected", "found", "message"),
                  "failed": ("file", "check", "ok", "expected", "found", "message"),
                  "toon": ("present", "missing_textures"),
                  "unreal": ("passed", "mismatches", "notes", "render", "path?", "log?")})
def verify(manifest_path: str, *, unreal: bool = False) -> dict[str, Any]:
    """
    Read every file ``manifest_path`` lists back as the engine's importer reads it (axes, units,
    node transforms) and check it against what the manifest says the engine should find: the
    files and names are there; each mesh's size and place in engine units (a 1 m cube is 100
    units in Unreal, 1 in Unity and Godot); its marker vertex, which a wrong forward axis or a
    mirror moves; triangle counts; LOD levels and collision hulls; each LOD level's morph targets
    (the same names as LOD0's, else ``MORPH_MISMATCH``); the bone count and root bone, the
    armature node and its scale (``armature_scale``: the unit scale times the rig's, which the
    UE5 import script gives the animations), and with ``unit_bones`` every bone at scale 1; action
    files hold no mesh but the ones whose shape keys they play, a curve that changes for each of
    their ``morph_curves`` (a flat one would never show the smear), and their frame count.
    For UE5, FBX files must be in centimetres
    (UnitScaleFactor 1), which Unreal reads the same with or without "Convert Scene Unit".

    A toon export's contract (``toon``) must be readable, and every texture it names present;
    the physics, springs, cloth, chains and VAT files the manifest names must be there.

    With ``unreal``, a UE5 export is then imported into Unreal Editor with its own script and
    what the engine holds read back (``tools/agent/unreal/roundtrip.py``'s ``run``, one headless
    run: the engine's own Zen server must be running, and nothing else heavy: Unreal takes 10-20
    GB): each field Unreal holds otherwise is a failed check ``unreal <field>`` (``lods[1].triangles``,
    ``materials.<slot>.overlay``...), and the round-trip's result is under ``unreal``. Found through
    ``BLENDER_AGENT_UE_TOOLS``, else this source checkout's ``tools/agent/unreal``, else the install's.

    :param unreal: Also round-trip the export through Unreal (UE5 exports only).
    :return: ``ok``, and ``checks`` (each ``file``, ``check``, ``ok``, ``expected``, ``found``,
        ``message``) with ``failed`` the ones that did not pass; ``toon``: ``present`` (the
        manifest lists a toon contract and it reads) and ``missing_textures`` (its texture files
        not in the folder); with ``unreal``, ``unreal``: ``passed``, ``mismatches``, ``notes``
        (differences the export does not promise away), ``render``,
        ``path`` (the readback, ``roundtrip.json`` beside the manifest) and ``log``.
    :raises FileNotFoundError: With ``unreal``, when ``tools/agent/unreal`` is not found.
    :raises RuntimeError: With ``unreal``, when the round-trip cannot run (no Zen server, the
        plugin does not build, Unreal reads nothing back).
    """
    if not isinstance(cast(object, manifest_path), str):  # MCP callers send any JSON type
        raise TypeError(f"manifest_path must be a path, not {type(manifest_path).__name__}")
    if not isinstance(cast(object, unreal), bool):  # MCP callers send any JSON type
        raise TypeError(f"unreal must be true or false, not {unreal!r}")
    path = Path(bpy.path.abspath(manifest_path))
    manifest = _manifest(path)
    target = str(manifest["target"])
    if unreal and target != "UE5":
        raise ValueError(f"unreal=True imports the export into Unreal: {str(path)!r} is an export for {target}, "
                         "not UE5")
    folder = path.parent
    checks: list[dict[str, Any]] = []

    def add(file: str, name: str, ok: bool, expected: object = None, found: object = None, message: str = "") -> None:
        checks.append({"file": file, "check": name, "ok": bool(ok), "expected": expected, "found": found,
                       "message": message})

    lod_levels: set[int] = set()
    main_nodes: set[str] = set()
    level_morphs: dict[int, set[str]] = {}  # LOD level -> the morph targets its meshes hold
    inline = not EXPORT_SETTINGS[target]["lod_files"]
    try:
        animated = {str(a["file"]): a for a in manifest.get("animations", [])}
        for item in manifest["files"]:
            relative = str(item["path"])
            file = folder / relative
            if not file.is_file():
                add(relative, "exists", False, message="the file is missing")
                continue
            try:
                scene = read_file(file)
            except ValueError as ex:
                add(relative, "readable", False, message=str(ex))
                continue
            linear = _engine_linear(scene, target)
            if scene.format == "FBX" and target == "UE5":
                add(relative, "units", abs(scene.unit_scale - 1.0) < 1e-9, 1.0, scene.unit_scale,
                    "UnitScaleFactor must be 1 (centimetres) for Unreal to read the same size with or without "
                    "Convert Scene Unit")
            present = {node.name for node in scene.nodes}
            if item["role"] == "mesh":
                main_nodes = present
            missing = sorted(set(item["nodes"]) - present)
            add(relative, "names", not missing, sorted(item["nodes"]), sorted(present),
                f"missing {', '.join(missing)}" if missing else "")
            for mesh in item.get("meshes", []):
                node = str(mesh["node"])
                found = [i for i in scene.named(node) if scene.nodes[i].vertices is not None]
                if not found:
                    add(relative, f"mesh {node}", False, message="no mesh node of that name")
                    continue
                level = int(item["level"]) if item["role"] == "lod" else _inline_level(node) if inline else 0
                level_morphs.setdefault(level, set()).update(scene.nodes[found[0]].morph_targets)
                points = scene.world_vertices(found[0]) @ linear.T
                add(relative, f"triangles {node}", scene.nodes[found[0]].triangles == mesh["triangles"], mesh["triangles"],
                    scene.nodes[found[0]].triangles)
                if "bounds" not in mesh or len(points) == 0:
                    continue
                low, high = np.array(mesh["bounds"][0]), np.array(mesh["bounds"][1])
                tolerance = 1e-4 * max(float(np.max(high - low)), 1e-3) + 1e-6
                size, found_size = high - low, points.max(axis=0) - points.min(axis=0)
                add(relative, f"scale {node}", bool(np.all(np.abs(size - found_size) <= tolerance)), size.tolist(),
                    found_size.tolist(), "engine-space size of the mesh")
                add(relative, f"place {node}", bool(np.all(np.abs(points.min(axis=0) - low) <= tolerance)), low.tolist(),
                    points.min(axis=0).tolist(), "engine-space lowest corner of the mesh")
                gap = float(np.min(np.linalg.norm(points - np.array(mesh["marker"]), axis=1)))
                add(relative, f"forward {node}", gap <= tolerance, mesh["marker"], gap,
                    "the marker vertex (frontmost, then top, then +X in Blender) where the engine should have it; "
                    "found: distance to the nearest vertex"
                    + ("" if mesh.get("marker_telling", True) else
                       " (the mesh is symmetric enough that a mirror or half turn would put a vertex there too: "
                       "this check cannot see one)"))
            hulls = item.get("hulls") or []
            if hulls or item["role"] == "mesh":
                found_hulls = sorted(n.name for n in scene.nodes if n.kind == "mesh" and n.name in set(hulls))
                add(relative, "hull count", len(found_hulls) == len(hulls), len(hulls), len(found_hulls))
            bones = item.get("bones")
            if bones:
                roots = sorted(scene.root_bones())
                add(relative, "bone count", len(scene.bones()) == bones["count"], bones["count"], len(scene.bones()))
                add(relative, "root bone", roots == bones["roots"], bones["roots"], roots)
                node_name = item.get("armature_node")
                if node_name and scene.format == "FBX":
                    parents = {scene.nodes[scene.nodes[i].parent].name if scene.nodes[i].parent >= 0 else ""
                               for i in scene.bones() if scene.nodes[i].name in roots}
                    add(relative, "armature node", parents == {node_name}, node_name, sorted(parents),
                        "the root bones' parent node, which Unreal drops by this name")
                    wanted = item.get("armature_scale")
                    held = [n for n in scene.nodes if n.name == node_name]
                    if wanted is not None and len(held) == 1:
                        scale = float(np.mean(np.linalg.norm(held[0].local[:3, :3], axis=0)))
                        add(relative, "armature scale", abs(scale - float(wanted)) <= 1e-4 * max(1.0, abs(float(wanted))),
                            wanted, scale, "the armature node's scale, which the import script gives the animations")
                if manifest["units"].get("unit_bones") and scene.format == "FBX" and scene.bones():
                    scales = [float(s) for i in scene.bones() for s in np.linalg.norm(scene.world(i)[:3, :3], axis=0)]
                    farthest = max(scales, key=lambda s: abs(s - 1.0))
                    add(relative, "unit bones", abs(farthest - 1.0) <= 1e-4, 1.0, farthest,
                        "the bone scale farthest from 1 in the file's scene (its own and its parents', the "
                        "armature node's too): Unreal's IK retargeter strips bone scale")
            if item["role"] == "lod":
                lod_levels.add(int(item["level"]))
            if item["role"] == "animation":
                meshes = sorted(n.name for n in scene.nodes if n.kind == "mesh")
                carried = sorted(str(m["node"]) for m in item.get("meshes", []))
                if carried:
                    add(relative, "meshes", meshes == carried, carried, meshes,
                        "the meshes whose shape keys the action plays, no other")
                else:
                    add(relative, "no mesh", not meshes, [], meshes)
                for name in animated.get(relative, {}).get("morph_curves", []):
                    values = [value for _, value in scene.morph_curves.get(name, [])]
                    held = "none" if not values else "flat" if max(values) - min(values) <= 1e-6 else "changes"
                    add(relative, f"morph curve {name}", held == "changes", "changes", held,
                        "the action's curve for the morph target, which Unreal reads into the sequence: a flat "
                        "one never shows it")
                if not scene.animations:
                    add(relative, "frames", False, item["frames"], 0, "no animation in the file")
                else:
                    fps = scene.fps or float(manifest["fps"])
                    _, start, stop = scene.animations[0]
                    frames = round((stop - start) * fps) + 1
                    add(relative, "frames", frames == item["frames"], item["frames"], frames)
    except (KeyError, TypeError, IndexError) as ex:
        raise ValueError(f"{str(path)!r} is a malformed manifest ({type(ex).__name__}: {ex})") from ex
    lods = manifest.get("lods", [])
    try:  # a hand-edited lods list is a malformed manifest too
        if lods:
            if EXPORT_SETTINGS[target]["lod_files"]:
                found_levels = len(lod_levels) + 1
            else:  # Unity: <mesh>_LOD<n> nodes in the main file
                found_levels = len({n.rsplit("_LOD", 1)[1] for n in main_nodes
                                    if "_LOD" in n and n.rsplit("_LOD", 1)[1].isdigit()})
            add("", "lod count", found_levels == len(lods), len(lods), found_levels)
            listed = lods[0].get("morph_targets")
            if listed is not None:  # manifests written before levels listed their morph targets have none
                _verify_morphs(lods, sorted(set(listed)), level_morphs, add)
    except (AttributeError, KeyError, TypeError, IndexError, ValueError) as ex:
        raise ValueError(f"{str(path)!r} is a malformed manifest: its lods ({type(ex).__name__}: {ex})") from ex
    for key, relative in manifest.get("textures", {}).items():
        add(str(relative), f"texture {key}", (folder / str(relative)).is_file())
    for key in ("physics", "springs", "cloth", "chains"):
        if manifest.get(key):
            add(str(manifest[key]), key, (folder / str(manifest[key])).is_file(),
                message=f"the manifest's {key} file is missing")
    for key, relative in cast(dict[str, Any], manifest.get("vat") or {}).items():
        add(str(relative), f"vat {key}", (folder / str(relative)).is_file(),
            message=f"the VAT's {key} file is missing")
    for animation in manifest.get("animations", []):
        if animation.get("events"):
            add(str(animation["events"]), "events", _events_file(folder / str(animation["events"])),
                message="the animation's events file (AGENT_EVENTS) is missing or unreadable")
    toon = _verify_toon(folder, manifest.get("toon"), add)
    script = manifest.get("script")
    if script:
        script_path = folder / str(script)
        try:
            compile(script_path.read_text(encoding="utf-8"), str(script_path), "exec")
            add(str(script), "script compiles", True)
        except (OSError, SyntaxError) as ex:
            add(str(script), "script compiles", False, message=str(ex))
    roundtrip: dict[str, Any] | None = None
    if unreal:
        roundtrip = cast(dict[str, Any], _roundtrip_module().run(str(path)))
        for mismatch in cast(list[dict[str, Any]], roundtrip["mismatches"]):
            add("", f"unreal {mismatch['field']}", False, mismatch["expected"], mismatch["got"],
                "what Unreal holds after the export's import script, read back by tools/agent/unreal/roundtrip.py")
    failed = [c for c in checks if not c["ok"]]
    report = {"ok": not failed, "target": target, "checks": checks, "failed": failed, "toon": toon}
    if roundtrip is not None:
        report["unreal"] = roundtrip
    return report


def _inline_level(node: str) -> int:
    """The LOD level of a ``<mesh>_LOD<n>`` node (Unity's naming), 0 for any other name."""
    stem, _, number = node.rpartition("_LOD")
    return int(number) if stem and number.isdigit() else 0


def _verify_morphs(lods: Sequence[Mapping[str, Any]], expected: list[str], found: Mapping[int, set[str]],
                   add: Callable[..., None]) -> None:
    """Check that each LOD level's meshes hold LOD0's morph targets (``expected``), no more."""
    for entry in lods:
        level = int(entry["level"])
        names = sorted(found.get(level, set()))
        missing = [n for n in expected if n not in names]
        extra = [n for n in names if n not in expected]
        parts = [*([f"lacks {', '.join(missing)}"] if missing else []),
                 *([f"has {', '.join(extra)}, which LOD0 does not"] if extra else [])]
        message = ""
        if parts:
            message = f"MORPH_MISMATCH: LOD{level} {'; '.join(parts)}" + (
                " (the exporter drops the shape keys of a mesh whose modifiers it applies)" if level == 0 else
                " (make_lods with shape_keys=True gives every level LOD0's keys)")
        add(str(entry["file"]), "morph targets", not parts, expected, names, message)


def _verify_toon(folder: Path, name: object, add: Callable[..., None]) -> dict[str, Any]:
    """Check the toon contract ``name`` (None: the export has none) and its textures."""
    if not name:
        return {"present": False, "missing_textures": []}
    path = folder / str(name)
    try:
        loaded = cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))
        # A malformed contract raises KeyError, TypeError or AttributeError here.
        textures = cast(dict[str, dict[str, Any]], loaded["textures"])
        files = [_bare(entry["file"], f"toon texture {key!r}") for key, entry in textures.items()]
        for material, own in cast(dict[str, dict[str, Any]], loaded.get("materials", {})).items():
            files += [_bare(entry["file"], f"toon texture {key!r} of {material!r}")
                      for key, entry in cast(dict[str, dict[str, Any]], own["textures"]).items()]
        files = sorted(set(files))
    except (OSError, UnicodeDecodeError, ValueError, KeyError, TypeError, AttributeError) as ex:
        add(str(name), "toon contract", False, message=f"cannot read the toon contract: {ex}")
        return {"present": False, "missing_textures": []}
    missing = sorted(file for file in files if not (folder / file).is_file())
    add(str(name), "toon textures", not missing, [], missing, "texture files the toon contract names")
    return {"present": True, "missing_textures": missing}
