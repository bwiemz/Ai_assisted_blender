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

import json
import math
import os
import shutil
import struct
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
from bpy_extras import anim_utils

from ..texture.layers import CHANNELS
from ..texture.pack import export_texture_set, pack
from ._read import FileScene
from ._read import read as read_file
from ._records import armature_of, owned, record
from ._unreal import unreal_script
from .checks import TARGETS, Issue, check
from .collision import COLLISION_KINDS, add_socket, make_collision
from .lod import make_lods

__all__ = ("EXPORT_SETTINGS", "MANIFEST_FORMAT", "export_asset", "verify")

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
        "format": "FBX",
        "fbx": {**_FBX_COMMON, "apply_unit_scale": True, "apply_scale_options": 'FBX_SCALE_NONE',
                "bake_space_transform": False},
        "per_meter": 100.0,
        "blender_to_engine": ((1, 0, 0), (0, -1, 0), (0, 0, 1)),
        "fbx_import": {"up": (0, 0, 1), "front": (0, -1, 0), "mirror": (1, -1, 1), "per_cm": 1.0},
        # Unreal skips a top-level armature node of this name in a Blender FBX instead of making
        # it an extra root bone above the real one.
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
        "format": "FBX",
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
        "format": "GLTF",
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
    return _Asset(meshes, armature, "skeletal" if armature is not None else "static")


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
            slot = _bone_slot(action, asset.armature)
            if slot is not None:
                out.append((action, slot))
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
    return chosen


def _frames(action: bpy.types.Action) -> tuple[int, int]:
    start, end = (float(v) for v in action.frame_range)
    first = math.floor(start + 1e-6)
    return first, max(first, math.ceil(end - 1e-6))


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


def _rest_mesh(obj: bpy.types.Object) -> tuple[np.ndarray, int]:
    """World-space vertex positions of ``obj`` with its modifiers but not its skinning (as the
    exporters write it), and its triangle count."""
    paused = [m for m in obj.modifiers if isinstance(m, bpy.types.ArmatureModifier) and m.show_viewport]
    for modifier in paused:
        modifier.show_viewport = False
    try:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        assert mesh is not None
        try:
            positions = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
            mesh.vertices.foreach_get("co", positions)
            sides = np.zeros(len(mesh.polygons), dtype=np.int64)
            mesh.polygons.foreach_get("loop_total", sides)
            triangles = int(np.sum(sides - 2))
        finally:
            evaluated.to_mesh_clear()
    finally:
        for modifier in paused:
            modifier.show_viewport = True
    matrix = np.array(obj.matrix_world, dtype=np.float64)
    return positions.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3], triangles


def _to_engine(target: str) -> np.ndarray:
    settings = EXPORT_SETTINGS[target]
    return np.array(settings["blender_to_engine"], dtype=np.float64) * float(settings["per_meter"])


def _expect_mesh(obj: bpy.types.Object, node: str, target: str) -> dict[str, Any]:
    """A mesh node's engine-space bounds, triangle count and marker vertex: the one furthest to
    Blender's front (-Y), then highest, then furthest to +X, which a mirrored or turned import
    moves wherever the mesh is not symmetric that way."""
    world, triangles = _rest_mesh(obj)
    out: dict[str, Any] = {"node": node, "object": obj.name, "triangles": triangles}
    if len(world) == 0:
        return out
    engine = world @ _to_engine(target).T
    span = float(np.max(np.ptp(world, axis=0))) or 1.0
    rounded = np.round(world / (span * 1e-6))
    marker = int(np.lexsort((-rounded[:, 0], -rounded[:, 2], rounded[:, 1]))[0])
    out["bounds"] = [engine.min(axis=0).tolist(), engine.max(axis=0).tolist()]
    out["marker"] = engine[marker].tolist()
    return out


def _bones(armature: bpy.types.Object, file_format: str, exported: Sequence[bpy.types.Object]) -> dict[str, Any]:
    """The bones a file holds: FBX keeps deform bones and their parents; glTF keeps deform bones
    and bones carrying exported objects, a dropped bone's children going to the nearest kept one."""
    data = armature.data
    assert isinstance(data, bpy.types.Armature)
    kept: set[str] = set()
    if file_format == "FBX":
        for bone in data.bones:
            if bone.use_deform:
                walk: bpy.types.Bone | None = bone
                while walk is not None:
                    kept.add(walk.name)
                    walk = walk.parent
    else:
        carriers = {o.parent_bone for o in exported if o.parent is armature and o.parent_type == 'BONE'}
        kept = {b.name for b in data.bones if b.use_deform or b.name in carriers}

    def kept_parent(bone: bpy.types.Bone) -> bpy.types.Bone | None:
        parent = bone.parent
        while parent is not None and parent.name not in kept:
            parent = parent.parent
        return parent

    roots = sorted(b.name for b in data.bones if b.name in kept and kept_parent(b) is None)
    return {"count": len(kept), "roots": roots}


# ---------------------------------------------------------------------------------------------
# Scene state for the export


class _Session:
    """Scene state an export changes for a while (selection, visibility, names, the frame range,
    the armature's action), put back by ``restore``."""

    def __init__(self) -> None:
        self.scene: bpy.types.Scene = bpy.context.scene
        self.view_layer: bpy.types.ViewLayer = bpy.context.view_layer
        self.selected: list[bpy.types.Object] = [o for o in self.view_layer.objects if o.select_get()]
        self.active: bpy.types.Object | None = self.view_layer.objects.active
        self.frames: tuple[int, int, int] = (self.scene.frame_start, self.scene.frame_end, self.scene.frame_current)
        self.names: list[tuple[bpy.types.Object, str]] = []
        self.hidden: dict[bpy.types.Object, tuple[bool, bool]] = {}
        self.animation: tuple[bpy.types.Object, bool, Any, Any, bool] | None = None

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
        for obj in self.view_layer.objects:
            if obj.select_get():
                obj.select_set(False)
        for obj in objects:
            if self.view_layer.objects.get(obj.name) is None:
                raise ValueError(f"{obj.name!r} is not in the current view layer")
            if obj not in self.hidden:
                self.hidden[obj] = (obj.hide_get(), obj.hide_viewport)
            obj.hide_viewport = False
            obj.hide_set(False)
            obj.select_set(True)
            if not obj.visible_get():
                raise ValueError(f"{obj.name!r} is hidden by its collection: show the collection to export it")
        self.view_layer.objects.active = objects[0] if objects else None

    def play(self, armature: bpy.types.Object, action: bpy.types.Action, slot: bpy.types.ActionSlot,
             frames: tuple[int, int]) -> None:
        data = armature.animation_data
        if self.animation is None:
            self.animation = (armature, data is not None, data.action if data else None,
                              data.action_slot if data else None, data.use_nla if data else True)
        if data is not None and data.use_tweak_mode:
            raise ValueError(f"{armature.name!r} is in NLA tweak mode: leave it to export actions")
        data = armature.animation_data or armature.animation_data_create()
        assert data is not None
        data.use_nla = False
        data.action = action
        data.action_slot = slot
        self.scene.frame_start, self.scene.frame_end = frames

    def restore(self) -> None:
        if self.animation is not None:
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
        self.scene.frame_start, self.scene.frame_end = self.frames[0], self.frames[1]
        self.scene.frame_set(self.frames[2])
        for obj, name in reversed(self.names):
            obj.name = name
        for obj, (hidden, disabled) in self.hidden.items():
            obj.hide_viewport = disabled
            obj.hide_set(hidden)
        for obj in self.view_layer.objects:
            if obj.select_get():
                obj.select_set(False)
        for obj in self.selected:
            obj.select_set(True)
        self.view_layer.objects.active = self.active


def _wrote(result: object, path: Path) -> None:
    if result != {'FINISHED'} or not path.is_file():
        raise RuntimeError(f"the exporter did not write {path.name!r} ({result})")


def _write(session: _Session, target: str, path: Path, objects: Sequence[bpy.types.Object], *, animate: bool = False,
           static: bool = True) -> None:
    settings = EXPORT_SETTINGS[target]
    session.select(objects)
    if settings["format"] == "GLTF":
        _wrote(bpy.ops.export_scene.gltf(filepath=str(path), use_selection=True, export_animations=animate,
                                         export_animation_mode='ACTIVE_ACTIONS', export_force_sampling=True,
                                         **settings["gltf"]), path)
        return
    options = dict(settings["fbx"])
    if not static:
        options["bake_space_transform"] = False  # Blender's exporter does not support it with armatures
    types = cast(Any, {obj.type for obj in objects})  # the operator's enum set: object types
    _wrote(bpy.ops.export_scene.fbx(filepath=str(path), use_selection=True, object_types=types, bake_anim=animate,
                                    bake_anim_use_all_bones=True, bake_anim_use_nla_strips=False,
                                    bake_anim_use_all_actions=False, bake_anim_force_startend_keying=True,
                                    bake_anim_step=1.0, bake_anim_simplify_factor=0.0, **options), path)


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


def _textures(textures: object, target: str, stem: str, folder: Path) -> dict[str, str]:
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
        written = export_texture_set(paths, str(folder), stem, preset="UE_STANDARD")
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


def _make_requested(asset: _Asset, lods: object, collision: object, sockets: object) -> None:
    """Make the LOD levels, collision and sockets the call asks for."""
    if not isinstance(lods, bool):
        if isinstance(lods, (str, bytes)) or not isinstance(lods, Sequence):
            raise TypeError(f"lods must be True, False or LOD ratios, not {type(lods).__name__}")
        for mesh in asset.meshes:
            _ = make_lods(mesh, ratios=cast(Sequence[float], lods))
    if isinstance(collision, str):
        for mesh in asset.meshes:
            _ = make_collision(mesh, kind=collision)
    elif collision is not None and not isinstance(collision, bool):
        raise TypeError(f"collision must be None, False or a kind ({', '.join(COLLISION_KINDS)}), "
                        f"not {type(collision).__name__}")
    if isinstance(sockets, (str, bytes)) or not isinstance(sockets, Iterable):
        raise TypeError(f"sockets must be a list of {{name, location, bone}}, not {type(sockets).__name__}")
    for spec in sockets:
        if not isinstance(spec, Mapping):
            raise TypeError(f"a socket must be {{name, location, bone}}, not {type(spec).__name__}")
        fields = cast(Mapping[str, Any], spec)
        unknown = set(fields) - {"name", "location", "bone"}
        if unknown:
            raise ValueError(f"unknown socket fields {sorted(unknown)}; fields: name, location, bone")
        socket_name = fields.get("name")
        if not isinstance(socket_name, str):
            raise TypeError(f"a socket needs a name, not {socket_name!r}")
        owner = asset.armature if fields.get("bone") else asset.meshes[0]
        if owner is None:
            raise ValueError(f"socket {socket_name!r} names a bone, but the asset has no armature")
        _ = add_socket(owner, socket_name, location=fields.get("location"), bone=fields.get("bone"))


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
      it all with the right options, sets LOD screen sizes, adds bone sockets and makes a material
      instance.
    - UNITY: ``<name>.fbx`` with the LOD levels as ``<mesh>_LOD<n>`` (Unity's LOD Group naming)
      and sockets; ``<name>_Collision.fbx`` (convex mesh collider shapes); ``<name>@<action>.fbx``
      per action; ``<name>_Albedo``, ``_Normal`` (OpenGL) and ``_MaskMap.png`` (metallic,
      occlusion, detail mask, smoothness).
    - GODOT: ``<name>.glb`` with collision as ``-convcolonly`` nodes; ``<name>_LOD<n>.glb``;
      ``<name>@<action>.glb``; ``<name>_albedo``, ``_normal`` and ``_orm.png``.

    Action files hold the skeleton (deform bones and their parents) and the action baked on every
    frame of its range, no mesh. Files are written to a staging folder first and moved into
    ``out_dir`` only when all were written. The scene's selection, names, frame range and actions
    are as before afterwards; LOD levels, collision and sockets the call asked for stay made.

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
    :return: The manifest, with ``manifest_path``.
    """
    if not isinstance(target, str) or target.upper() not in TARGETS:  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"target must be one of {', '.join(TARGETS)}, not {target!r}")
    target = target.upper()
    if not isinstance(out_dir, str) or not out_dir.strip():  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"out_dir must name a folder, not {out_dir!r}")
    asset = _gather(objects)
    stem = _asset_name(name, asset)
    actions = _actions(asset, animations)
    parts = [*asset.meshes, *([asset.armature] if asset.armature is not None else [])]
    issues: list[Issue] = check(parts, target=target)
    blocking = [issue for issue in issues if issue.code in _BLOCKING]
    if check_first and blocking:
        raise ValueError("the engine would show these broken (agent.export.fix mends influences; "
                         "check_first=False exports anyway): " + "; ".join(i.message for i in blocking))
    _make_requested(asset, lods, collision, sockets)
    levels = _levels(asset.meshes) if lods is not False else []
    hulls = [] if collision is False else [h for m in asset.meshes for h in sorted(owned(m.name, "agent_collision"),
                                                                                   key=lambda o: o.name)]
    socket_objects = [s for o in parts for s in owned(o.name, "agent_socket")]
    folder = Path(bpy.path.abspath(out_dir))
    folder.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".agent_export_", dir=folder))
    try:
        manifest = _export(asset, target, stem, staging, levels, hulls, socket_objects, actions)
        manifest["textures"] = _textures(textures, target, stem, staging)
        manifest["issues"] = [issue.as_dict() for issue in issues]
        if target == "UE5":
            manifest["script"] = f"import_{stem}.py"
            (staging / manifest["script"]).write_text(unreal_script(manifest, str(folder)), encoding="utf-8")
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        for item in sorted(staging.iterdir()):
            os.replace(item, folder / item.name)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return {**manifest, "manifest_path": str(folder / "manifest.json")}


def _export(asset: _Asset, target: str, stem: str, staging: Path, levels: list[dict[str, Any]],
            hulls: list[bpy.types.Object], socket_objects: list[bpy.types.Object],
            actions: list[tuple[bpy.types.Action, bpy.types.ActionSlot]]) -> dict[str, Any]:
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
        "units": {"per_meter": settings["per_meter"]},
        # Where Blender's front (-Y) and up (+Z) point in the engine.
        "axes": {"front": (axes @ np.array([0.0, -1.0, 0.0])).tolist(), "up": (axes @ np.array([0.0, 0.0, 1.0])).tolist()},
        "files": [], "lods": [], "collision": [], "sockets": [], "animations": [],
    }
    session = _Session()
    try:
        names: dict[bpy.types.Object, str] = {}
        armature_node = settings["armature_node"] if armature is not None else None
        if armature is not None and armature_node:
            names[armature] = str(armature_node)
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
                                     "file": path})
        for level in levels:
            lod_path = path if inline_lods else f"{base}_LOD{level['level']}{extension}"
            if not inline_lods:
                objects = [*skeleton, *level["objects"]]
                _write(session, target, staging / lod_path, objects, static=static)
                manifest["files"].append(entry(lod_path, "lod", objects, level["objects"], level=level["level"]))
            manifest["lods"].append({"level": level["level"], "ratio": level["ratio"],
                                     "screen_size": level["screen_size"], "file": lod_path})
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
            _write(session, target, staging / anim_path, [armature], animate=True, static=False)
            count = frames[1] - frames[0] + 1
            manifest["files"].append(entry(anim_path, "animation", [armature], [], action=action.name, frames=count))
            manifest["animations"].append({"action": action.name, "file": anim_path, "frames": count,
                                           "start": frames[0], "end": frames[1]})
    finally:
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


def verify(manifest_path: str) -> dict[str, Any]:
    """
    Read every file ``manifest_path`` lists back as the engine's importer reads it (axes, units,
    node transforms) and check it against what the manifest says the engine should find: the
    files and names are there; each mesh's size and place in engine units (a 1 m cube is 100
    units in Unreal, 1 in Unity and Godot); its marker vertex, which a wrong forward axis or a
    mirror moves; triangle counts; LOD levels and collision hulls; the bone count and root bone;
    action files hold no mesh and their frame count. For UE5, FBX files must be in centimetres
    (UnitScaleFactor 1), which Unreal reads the same with or without "Convert Scene Unit".

    :return: ``ok``, and ``checks`` (each ``file``, ``check``, ``ok``, ``expected``, ``found``,
        ``message``) with ``failed`` the ones that did not pass.
    """
    if not isinstance(cast(object, manifest_path), str):  # MCP callers send any JSON type
        raise TypeError(f"manifest_path must be a path, not {type(manifest_path).__name__}")
    path = Path(bpy.path.abspath(manifest_path))
    try:
        manifest = cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as ex:
        raise ValueError(f"cannot read the manifest {str(path)!r}: {ex}") from ex
    if manifest.get("format") != MANIFEST_FORMAT:
        raise ValueError(f"{str(path)!r} is not an export manifest ({MANIFEST_FORMAT})")
    target = str(manifest["target"])
    folder = path.parent
    checks: list[dict[str, Any]] = []

    def add(file: str, name: str, ok: bool, expected: object = None, found: object = None, message: str = "") -> None:
        checks.append({"file": file, "check": name, "ok": bool(ok), "expected": expected, "found": found,
                       "message": message})

    lod_levels: set[int] = set()
    main_nodes: set[str] = set()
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
                "found: distance to the nearest vertex")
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
        if item["role"] == "lod":
            lod_levels.add(int(item["level"]))
        if item["role"] == "animation":
            meshes = [n.name for n in scene.nodes if n.kind == "mesh"]
            add(relative, "no mesh", not meshes, [], meshes)
            if not scene.animations:
                add(relative, "frames", False, item["frames"], 0, "no animation in the file")
            else:
                fps = scene.fps or float(manifest["fps"])
                _, start, stop = scene.animations[0]
                frames = round((stop - start) * fps) + 1
                add(relative, "frames", frames == item["frames"], item["frames"], frames)
    lods = manifest.get("lods", [])
    if lods:
        if EXPORT_SETTINGS[target]["lod_files"]:
            found_levels = len(lod_levels) + 1
        else:  # Unity: <mesh>_LOD<n> nodes in the main file
            found_levels = len({n.rsplit("_LOD", 1)[1] for n in main_nodes
                                if "_LOD" in n and n.rsplit("_LOD", 1)[1].isdigit()})
        add("", "lod count", found_levels == len(lods), len(lods), found_levels)
    for key, relative in manifest.get("textures", {}).items():
        add(str(relative), f"texture {key}", (folder / str(relative)).is_file())
    script = manifest.get("script")
    if script:
        script_path = folder / str(script)
        try:
            compile(script_path.read_text(encoding="utf-8"), str(script_path), "exec")
            add(str(script), "script compiles", True)
        except (OSError, SyntaxError) as ex:
            add(str(script), "script compiles", False, message=str(ex))
    failed = [c for c in checks if not c["ok"]]
    return {"ok": not failed, "target": target, "checks": checks, "failed": failed}
