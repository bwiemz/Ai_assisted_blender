# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
A summary of the whole file, small enough to keep beside every checkpoint, and the difference
between two summaries: the data-blocks added, removed, and changed, with what changed in each.

A summary holds the names of all data-blocks and, for the kinds an agent edits, a 16-byte
fingerprint per aspect. Large arrays (mesh positions, attributes, shape keys, keyframes, the
pixels of unsaved images) are hashed whole, so a stroke that moves one vertex shows. Mesh,
curves and point cloud attributes are hashed natively (``_agent.attribute_hashes``), where they
are stored: reading them through RNA would un-share them from the checkpoint.
"""

from __future__ import annotations

import functools
import hashlib
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import _agent
import bpy
import numpy as np
from mathutils import Color, Euler, Matrix, Quaternion, Vector

__all__ = (
    "ASPECTS",
    "Summary",
    "compare",
    "node_tree_fingerprint",
    "object_fingerprint",
    "settings_fingerprint",
    "summarize",
)

#: Every aspect a change can be reported under.
ASPECTS: tuple[str, ...] = (
    "transform",
    "parent",
    "data",
    "modifiers",
    "materials",
    "visibility",
    "mesh.topology",
    "mesh.positions",
    "mesh.attributes",
    "shape_keys",
    "action",
    "pose",
    "node_tree",
    "image.pixels",
    "image.size",
    "custom_properties",
)

#: ``{id_type: {name_full: {aspect: fingerprint}}}``.
Summary = dict[str, dict[str, dict[str, bytes]]]

# A fingerprint that compares equal to anything: an image whose size is not known until it is
# loaded must not show as changed when it is loaded.
_UNKNOWN = b"?"

_NOTHING: frozenset[str] = frozenset()

# Interface state, not the asset.
_SKIPPED_COLLECTIONS = frozenset({"all_ids", "screens", "window_managers", "workspaces"})

# Properties of every ID, and others that change without the data changing.
_SKIPPED_PROPERTIES = frozenset({
    "rna_type", "name", "name_full", "id_type", "session_uid", "is_evaluated", "original", "users",
    "use_fake_user", "use_extra_user", "is_embedded_data", "is_linked_packed", "tag",
    "is_runtime_data", "is_editable", "is_missing", "is_library_indirect", "library",
    "library_weak_reference", "asset_data", "override_library", "preview", "node_tree",
    "texspace_location", "texspace_size", "use_auto_texspace",
    # Interface state of modifiers, constraints, nodes' item lists and curves.
    "show_expanded", "is_active", "active", "active_item", "active_index", "select",
    # An image user's: where playing the scene has got to.
    "frame_current",
})

# Structs a data-block points to that are not settings of it: kept by Blender or compared apart.
_NOT_SETTINGS = frozenset({
    "ActionSlot", "AnimData", "ClothSolverResult", "CollectionImport", "ImagePreview", "Node",
    "NodesModifierProperties", "ParticleSystem", "PointCache", "TextboxState",
})

# Lists of settings, beside those named "..._items" (a node's repeat, capture and menu items).
_ITEM_LISTS = frozenset({
    "elements",  # of a colour ramp
    "curves", "points",  # of a curve mapping or profile
    "entries",  # of a Cryptomatte node
    "targets",  # of an Armature constraint
    "projectors",  # of a UV Project modifier
})

# Node layout: where a node sits says nothing about what the tree does.
_NODE_LAYOUT = frozenset({
    "location", "location_absolute", "width", "height", "dimensions", "select", "show_options",
    "show_preview", "show_texture", "hide", "parent", "color", "use_custom_color", "color_tag",
})

# Nodes with inputs that keep a setting of their own in an output, as the nodes without inputs
# (Value, Color) do.
_VALUES_IN_OUTPUTS = frozenset({"ShaderNodeNormal", "CompositorNodeNormal"})

# Arrays larger than this are hashed in pieces of this size on several threads (hashlib lets
# go of the GIL while it hashes): a 100M-vertex mesh holds over 4 GB of arrays to hash.
_HASH_PIECE = 1 << 24
_hash_pool: ThreadPoolExecutor | None = None


def _hash_piece(piece: memoryview) -> bytes:
    return hashlib.blake2b(piece, digest_size=16).digest()


def _hash_array(array: np.ndarray) -> bytes:
    global _hash_pool
    data = memoryview(np.ascontiguousarray(array).reshape(-1).view(np.uint8))
    if data.nbytes <= _HASH_PIECE:
        return _hash_piece(data)
    if _hash_pool is None:
        _hash_pool = ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 1),
                                        thread_name_prefix="agent_checkpoint_hash")
    pieces = [data[start:start + _HASH_PIECE] for start in range(0, data.nbytes, _HASH_PIECE)]
    return b"".join(_hash_pool.map(_hash_piece, pieces))


@functools.lru_cache(maxsize=4096)
def _digest_text(text: str) -> bytes:
    """The same for most objects of a scene: no parent, no modifiers, no action..."""
    return hashlib.blake2b(text.encode(), digest_size=16).digest()


def _digest(*parts: object) -> bytes:
    """16 bytes standing for ``parts``: arrays by their bytes, anything else by its repr."""
    # repr, not equality: NaN compares unequal to itself but prints the same.
    if not any(type(part) is np.ndarray for part in parts):
        text = repr(parts)
        return _digest_text(text) if len(text) < 256 else _digest_text.__wrapped__(text)
    h = hashlib.blake2b(digest_size=16)
    for part in parts:
        if isinstance(part, np.ndarray):
            h.update(_hash_array(part))
            h.update(repr((part.dtype.str, part.shape)).encode())
        else:
            h.update(repr(part).encode())
        h.update(b"\0")
    return h.digest()


def _array(collection: Any, prop: str, width: int, dtype: type = np.float32) -> np.ndarray:
    values = np.empty(len(collection) * width, dtype=dtype)
    if len(values):
        collection.foreach_get(prop, values)
    return values


_PLAIN = frozenset({str, int, float, bool, type(None)})
_FLAT = frozenset({bpy.types.bpy_prop_array, Color, Euler, Matrix, Quaternion, Vector})


def _plain(value: Any) -> Any:
    """A value made of tuples, numbers and strings, for ``repr``."""
    kind = type(value)
    if kind in _PLAIN:
        return value
    if kind in _FLAT:  # Vectors, colours and matrices (whose rows are vectors).
        items = tuple(value)
        return items if not items or type(items[0]) in _PLAIN else tuple(map(tuple, items))
    if isinstance(value, bpy.types.ID):
        return ("ID", value.name_full)
    if isinstance(value, (str, int, float)):
        return value
    if isinstance(value, (set, frozenset)):
        return tuple(sorted(str(item) for item in value))
    if hasattr(value, "to_dict"):
        return _plain(value.to_dict())
    if hasattr(value, "to_list"):
        return _plain(value.to_list())
    if isinstance(value, dict):
        return tuple(sorted((str(k), _plain(v)) for k, v in value.items()))
    try:
        return tuple(_plain(item) for item in value)
    except TypeError:
        return repr(value)


#: ``{StructRNA address: [(property, what to do with it)]}``, for one summary or fingerprint: an add-on
#: can add or remove properties between two.
_fields: dict[int, list[tuple[str, str]]] = {}


def _fields_of(struct: Any) -> list[tuple[str, str]]:
    """The settings of ``struct``'s type: ``(name, "VALUE", "POINTER", "NESTED" or "ITEMS")``."""
    rna = struct.bl_rna
    address = rna.as_pointer()
    found = _fields.get(address)
    if found is not None:
        return found
    found = []
    for prop in rna.properties:
        ident = prop.identifier
        if ident in _SKIPPED_PROPERTIES or ident.startswith("bl_"):
            continue
        if prop.type == 'COLLECTION':
            if ident.endswith("_items") or ident in _ITEM_LISTS or (
                    ident == "segments" and isinstance(struct, bpy.types.Modifier)):
                found.append((ident, "ITEMS"))
        elif prop.type == 'POINTER':
            # Settings kept in a struct of their own (a colour ramp, a camera's depth of field) can be
            # changed though the pointer to them cannot.
            if prop.fixed_type.identifier not in _NOT_SETTINGS:
                found.append((ident, "NESTED" if prop.is_readonly else "POINTER"))
        elif not prop.is_readonly:
            found.append((ident, "VALUE"))
    _fields[address] = found
    return found


def _rna_values(struct: Any, skip: frozenset[str] = _NOTHING, depth: int = 4) -> tuple[Any, ...]:
    """The editable settings of ``struct`` and of the structs in it, and the IDs it points to by name."""
    values: list[Any] = []
    for ident, kind in _fields_of(struct):
        if ident in skip:
            continue
        try:
            value = getattr(struct, ident)
        except (AttributeError, RuntimeError, TypeError):
            continue
        if kind == "ITEMS":
            value = tuple(_rna_values(item, depth=depth - 1) for item in value) if depth else None
        elif kind != "VALUE" and value is not None:
            if isinstance(value, bpy.types.ID):
                if kind == "NESTED":
                    continue  # Not a setting: it cannot be changed.
            elif depth and not isinstance(value, bpy.types.Node):
                value = _rna_values(value, depth=depth - 1)
            else:
                continue
        values.append((ident, value if isinstance(value, tuple) else _plain(value)))
    return tuple(values)


def _name(struct: Any) -> str | None:
    return None if struct is None else str(struct.name)


def _id_properties(struct: Any) -> tuple[tuple[str, Any], ...]:
    """The custom properties of a data-block or a pose bone, sorted by name."""
    return tuple(sorted((str(key), _plain(value)) for key, value in struct.items()))


def _custom_properties(id_: bpy.types.ID) -> bytes:
    return _digest(_id_properties(id_))


def _modifier(modifier: bpy.types.Modifier) -> tuple[Any, ...]:
    """A modifier's settings, and for Geometry Nodes its inputs and outputs."""
    values: tuple[Any, ...] = (modifier.name, modifier.type, _rna_values(modifier))
    # Blender 5.x keeps each socket's value in a struct generated per node group, under
    # `properties.inputs.<socket identifier>` (and output attribute names under `outputs`).
    properties: Any = getattr(modifier, "properties", None)
    for side in ("inputs", "outputs"):
        sockets: Any = getattr(properties, side, None) if properties is not None else None
        if sockets is None:
            continue
        values += tuple((side, prop.identifier, _rna_values(getattr(sockets, prop.identifier)))
                        for prop in sockets.bl_rna.properties
                        if prop.type == 'POINTER' and prop.identifier != "rna_type")
    return values


def _node_tree(tree: bpy.types.NodeTree | None) -> bytes:
    if tree is None:
        return _digest(None)
    nodes = []
    for node in sorted(tree.nodes, key=lambda n: n.name):
        inputs = tuple(
            (sock.identifier, _plain(getattr(sock, "default_value", None)), sock.hide_value)
            for sock in node.inputs
        )
        if not inputs or node.bl_idname in _VALUES_IN_OUTPUTS:
            inputs += tuple((sock.identifier, _plain(getattr(sock, "default_value", None))) for sock in node.outputs)
        group = getattr(node, "node_tree", None)  # Group nodes: which group they run.
        nodes.append((node.name, node.bl_idname, _rna_values(node, _NODE_LAYOUT), inputs,
                      group.name_full if group is not None else None))
    links_: Any = tree.links  # Their ends are typed optional; a link always has both.
    links = sorted(
        (link.from_node.name, link.from_socket.identifier, link.to_node.name, link.to_socket.identifier,
         link.is_muted)
        for link in links_
    )
    interface: list[tuple[Any, ...]] = []
    if tree.interface is not None:
        items: Any = tree.interface.items_tree  # Sockets and panels: both have a name.
        for item in items:
            interface.append((item.item_type, item.name, getattr(item, "in_out", None),
                              getattr(item, "socket_type", None),
                              _plain(getattr(item, "default_value", None))))
    return _digest(tree.bl_idname, nodes, links, interface)


def node_tree_fingerprint(tree: bpy.types.NodeTree | None) -> bytes:
    """A hash of what a node tree does: its nodes, values and links, not where the nodes sit."""
    _fields.clear()
    return _node_tree(tree)


def settings_fingerprint(id_: bpy.types.ID) -> bytes:
    """A hash of a data-block's own settings and custom properties, its name left out."""
    _fields.clear()
    return _digest(_rna_values(id_), _id_properties(id_))


def data_fingerprint(id_: bpy.types.ID | None) -> bytes:
    """A hash of everything a mesh, armature, action or other data-block holds, its name left out."""
    _fields.clear()
    aspects: dict[str, bytes] = {}
    if id_ is not None:
        _HANDLERS[id_.id_type](id_, aspects)
    return _digest(*(aspects[name] for name in sorted(aspects)))


def object_fingerprint(obj: bpy.types.Object, *, place: bool) -> bytes:
    """A hash of an object's modifiers, materials and mesh, and with ``place`` of its own transform: what changes
    when somebody works on it, and not when it is only animated, hidden or renamed."""
    _fields.clear()
    aspects: dict[str, bytes] = {}
    _object(obj, aspects)
    kept = [aspects["modifiers"], aspects["materials"]]
    if place and obj.animation_data is None:
        kept.append(aspects["transform"])
    if isinstance(obj.data, bpy.types.Mesh):
        aspects = {}
        _mesh(obj.data, aspects)
        kept += [aspects[name] for name in ("materials", "mesh.topology", "mesh.positions")]
    elif isinstance(obj.data, bpy.types.Curve):
        aspects = {}
        _curve(obj.data, aspects)
        kept += [aspects["data"], aspects["materials"]]
    return _digest(*kept)


def _object(obj: bpy.types.Object, aspects: dict[str, bytes]) -> None:
    aspects["transform"] = _digest(
        _plain(obj.matrix_basis), obj.rotation_mode, _plain(obj.delta_location),
        _plain(obj.delta_rotation_euler), _plain(obj.delta_rotation_quaternion), _plain(obj.delta_scale),
        tuple((c.name, c.type, _rna_values(c)) for c in obj.constraints))
    aspects["parent"] = _digest(obj.parent.name_full if obj.parent else None, obj.parent_type,
                                obj.parent_bone, _plain(obj.matrix_parent_inverse))
    aspects["data"] = _digest(obj.data.name_full if obj.data else None)
    aspects["modifiers"] = _digest(tuple(_modifier(m) for m in obj.modifiers))
    # Slots linked to the data are reported with the data.
    aspects["materials"] = _digest(tuple(
        (i, slot.material.name_full if slot.material else None)
        for i, slot in enumerate(obj.material_slots) if slot.link == 'OBJECT'))
    try:
        hidden = obj.hide_get()
    except RuntimeError:
        hidden = None  # Not in the current view layer.
    aspects["visibility"] = _digest(obj.hide_viewport, obj.hide_render, obj.hide_select, hidden,
                                    obj.display_type)
    aspects["action"] = _animation(obj)
    if obj.pose is not None:
        bones = obj.pose.bones
        aspects["pose"] = _digest(
            tuple(b.name for b in bones), tuple(b.rotation_mode for b in bones),
            _array(bones, "location", 3), _array(bones, "rotation_quaternion", 4),
            _array(bones, "rotation_euler", 3), _array(bones, "rotation_axis_angle", 4),
            _array(bones, "scale", 3),
            tuple((b.name, c.name, c.type, _rna_values(c)) for b in bones for c in b.constraints),
            tuple((b.name, _id_properties(b)) for b in bones))  # Rig controls: IK/FK switches...


def _animation(id_: Any) -> bytes:
    anim = getattr(id_, "animation_data", None)
    if anim is None:
        return _digest(None)
    slot = getattr(anim, "action_slot", None)
    tracks = tuple((t.name, t.mute, tuple((s.name, s.action.name_full if s.action else None,
                                           s.frame_start, s.frame_end) for s in t.strips))
                   for t in anim.nla_tracks)
    return _digest(anim.action.name_full if anim.action else None,
                   slot.identifier if slot is not None else None, tracks)


def _geometry_hashes(data: Any) -> dict[str, bytes]:
    # Read natively: RNA reads ask for write access, which would give the data-block its own copy
    # of every array the checkpoint just taken shares with it.
    return _agent.attribute_hashes(data)


def _user_attributes(hashes: dict[str, bytes], *, skip: frozenset[str] = _NOTHING) -> bytes:
    # Names starting with "." are internal (selection, hiding, topology); "__" are not attributes.
    return _digest(sorted((name, digest) for name, digest in hashes.items()
                          if not name.startswith((".", "__")) and name not in skip))


def _mesh(mesh: bpy.types.Mesh, aspects: dict[str, bytes]) -> None:
    hashes = _geometry_hashes(mesh)  # Edit-mode edits are flushed to the mesh by `summarize`.
    aspects["mesh.topology"] = _digest(hashes.get(".edge_verts"), hashes.get(".corner_vert"),
                                       hashes.get("__offsets"))
    aspects["mesh.positions"] = _digest(hashes.get("position"))
    aspects["mesh.attributes"] = _user_attributes(hashes, skip=frozenset({"position"}))
    aspects["materials"] = _digest(tuple(m.name_full if m else None for m in mesh.materials))
    aspects["shape_keys"] = _shape_keys(mesh.shape_keys)
    aspects["action"] = _animation(mesh)


def _shape_keys(key: bpy.types.Key | None) -> bytes:
    if key is None:
        return _digest(None)
    blocks = []
    for block in key.key_blocks:
        blocks.append((block.name, block.value, block.mute, block.slider_min, block.slider_max,
                       _name(block.relative_key), block.vertex_group, block.interpolation))
        blocks.append(_array(block.data, "co", 3))
    return _digest(key.use_relative, *blocks)


def _material(material: bpy.types.Material, aspects: dict[str, bytes]) -> None:
    aspects["data"] = _digest(_rna_values(material))
    aspects["node_tree"] = _node_tree(material.node_tree)
    aspects["action"] = _animation(material)


def _world(world: bpy.types.World, aspects: dict[str, bytes]) -> None:
    aspects["data"] = _digest(_rna_values(world))
    aspects["node_tree"] = _node_tree(world.node_tree)


def _light(light: bpy.types.Light, aspects: dict[str, bytes]) -> None:
    aspects["data"] = _digest(_rna_values(light))
    aspects["node_tree"] = _node_tree(light.node_tree)


def _generic(id_: Any, aspects: dict[str, bytes]) -> None:
    aspects["data"] = _digest(_rna_values(id_))
    aspects["action"] = _animation(id_)


def _node_group(tree: bpy.types.NodeTree, aspects: dict[str, bytes]) -> None:
    aspects["node_tree"] = _node_tree(tree)


def _image(image: bpy.types.Image, aspects: dict[str, bytes]) -> None:
    colorspace: Any = image.colorspace_settings
    source = (image.source, image.filepath, image.packed_file is not None, colorspace.name)
    if image.source == 'GENERATED':
        source += (image.generated_type, _plain(image.generated_color), image.generated_width,
                   image.generated_height, image.use_generated_float)
    if not image.has_data:
        # Reading the size would load the image: compare its source only.
        aspects["image.size"] = _UNKNOWN
        aspects["image.pixels"] = _digest(source)
        return
    size: Any = image.size
    width, height = int(size[0]), int(size[1])
    aspects["image.size"] = _digest(width, height, image.channels)
    if image.is_dirty and width and height:
        aspects["image.pixels"] = _digest(source, _agent.image_hash(image))
    else:
        aspects["image.pixels"] = _digest(source)


def _action(action: bpy.types.Action, aspects: dict[str, bytes]) -> None:
    parts: list[Any] = [tuple((s.identifier, s.target_id_type) for s in action.slots)]
    for layer in action.layers:
        for strip in layer.strips:
            for bag in getattr(strip, "channelbags", ()):
                for curve in bag.fcurves:
                    points = curve.keyframe_points
                    parts.append((layer.name, curve.data_path, curve.array_index, curve.mute,
                                  len(points), tuple(m.type for m in curve.modifiers)))
                    parts.append(_array(points, "co", 2))
                    parts.append(_array(points, "handle_left", 2))
                    parts.append(_array(points, "handle_right", 2))
                    parts.append(_array(points, "interpolation", 1, np.int32))
    aspects["action"] = _digest(*parts)


def _collection(collection: bpy.types.Collection, aspects: dict[str, bytes]) -> None:
    aspects["data"] = _digest(_rna_values(collection), sorted(o.name_full for o in collection.objects),
                              sorted(c.name_full for c in collection.children))


def _armature(armature: bpy.types.Armature, aspects: dict[str, bytes]) -> None:
    bones = armature.bones
    aspects["data"] = _digest(
        _rna_values(armature),
        tuple((b.name, b.parent.name if b.parent else None, b.use_deform, b.use_connect,
               b.inherit_scale, b.use_inherit_rotation) for b in bones),
        _array(bones, "head_local", 3), _array(bones, "tail_local", 3),
        _array(bones, "matrix_local", 16))
    aspects["action"] = _animation(armature)


def _curve(curve: bpy.types.Curve, aspects: dict[str, bytes]) -> None:
    parts: list[Any] = [_rna_values(curve)]
    for spline in curve.splines:
        parts.append((spline.type, spline.use_cyclic_u, spline.order_u, spline.resolution_u))
        parts.append(_array(spline.points, "co", 4))
        parts.append(_array(spline.bezier_points, "co", 3))
        parts.append(_array(spline.bezier_points, "handle_left", 3))
        parts.append(_array(spline.bezier_points, "handle_right", 3))
    aspects["data"] = _digest(*parts)
    aspects["materials"] = _digest(tuple(m.name_full if m else None for m in curve.materials))
    aspects["shape_keys"] = _shape_keys(curve.shape_keys)


def _curves(curves: bpy.types.Curves, aspects: dict[str, bytes]) -> None:
    hashes = _geometry_hashes(curves)
    aspects["data"] = _digest(hashes.get("__offsets"), _user_attributes(hashes))
    aspects["materials"] = _digest(tuple(m.name_full if m else None for m in curves.materials))


def _point_cloud(points: bpy.types.PointCloud, aspects: dict[str, bytes]) -> None:
    aspects["data"] = _user_attributes(_geometry_hashes(points))
    aspects["materials"] = _digest(tuple(m.name_full if m else None for m in points.materials))


def _scene(scene: bpy.types.Scene, aspects: dict[str, bytes]) -> None:
    # The scene's own top-level collection is not compared: objects added to it are reported
    # as added already.
    render: Any = scene.render
    units: Any = scene.unit_settings
    view: Any = scene.view_settings
    display: Any = scene.display_settings
    aspects["data"] = _digest(
        scene.camera.name_full if scene.camera else None, scene.world.name_full if scene.world else None,
        scene.frame_start, scene.frame_end, scene.frame_current, scene.frame_step,
        render.engine, render.resolution_x, render.resolution_y, render.resolution_percentage,
        render.fps, render.fps_base, units.system, units.scale_length, units.length_unit,
        _plain(scene.gravity), scene.use_gravity, view.view_transform, view.look, view.exposure,
        view.gamma, display.display_device,
        scene.compositing_node_group.name_full if scene.compositing_node_group else None)


def _text(text: bpy.types.Text, aspects: dict[str, bytes]) -> None:
    aspects["data"] = _digest(text.as_string())


_HANDLERS: dict[str, Callable[[Any, dict[str, bytes]], None]] = {
    "OBJECT": _object,
    "MESH": _mesh,
    "MATERIAL": _material,
    "WORLD": _world,
    "LIGHT": _light,
    "CAMERA": _generic,
    "NODETREE": _node_group,
    "IMAGE": _image,
    "ACTION": _action,
    "COLLECTION": _collection,
    "ARMATURE": _armature,
    "CURVE": _curve,
    "CURVES": _curves,
    "POINTCLOUD": _point_cloud,
    "SCENE": _scene,
    "TEXT": _text,
}


def _collections() -> list[str]:
    return [prop.identifier for prop in bpy.types.BlendData.bl_rna.properties
            if prop.type == 'COLLECTION' and prop.identifier not in _SKIPPED_COLLECTIONS]


def _flush_edit_mode() -> None:
    """Edits in Edit Mode reach the data-blocks only when flushed (as a checkpoint push does)."""
    for obj in bpy.data.objects:
        if obj.mode == 'EDIT':
            _ = obj.update_from_editmode()


#: The aspects of a data-block the summary could not read: ``compare`` reports it added or
#: removed, never changed.
_UNREADABLE = "__unreadable__"


def summarize() -> Summary:
    """The summary of the file as it is now (edit-mode edits included)."""
    _flush_edit_mode()
    _fields.clear()
    summary: Summary = {}
    for collection in _collections():
        for id_ in getattr(bpy.data, collection):
            aspects: dict[str, bytes] = {}
            try:
                aspects["custom_properties"] = _custom_properties(id_)
                handler = _HANDLERS.get(id_.id_type)
                if handler is not None:
                    handler(id_, aspects)
            except Exception:  # noqa: BLE001 (one odd data-block must not cost the whole summary)
                aspects = {_UNREADABLE: _UNKNOWN}
            summary.setdefault(id_.id_type, {})[id_.name_full] = aspects
    return summary


def _differs(before: bytes | None, after: bytes | None) -> bool:
    return before is not _UNKNOWN and after is not _UNKNOWN and before != after


def compare(before: Summary, after: Summary, limit: int) -> dict[str, Any]:
    """
    ``{"added": {id_type: [names]}, "removed": {...}, "changed": {"ID_TYPE:name": [aspects]},
    "truncated": bool}``: at most ``limit`` entries (an added or removed name, or a changed
    data-block, counts one), added first, then removed, then changed.
    """
    entries: list[tuple[str, str, str, list[str]]] = []
    for kind in ("added", "removed", "changed"):
        for id_type in sorted(set(before) | set(after)):
            old, new = before.get(id_type, {}), after.get(id_type, {})
            if kind == "added":
                entries += [(kind, id_type, name, []) for name in sorted(set(new) - set(old))]
            elif kind == "removed":
                entries += [(kind, id_type, name, []) for name in sorted(set(old) - set(new))]
            else:
                for name in sorted(set(old) & set(new)):
                    if _UNREADABLE in old[name] or _UNREADABLE in new[name]:
                        continue
                    aspects = sorted(aspect for aspect in set(old[name]) | set(new[name])
                                     if _differs(old[name].get(aspect), new[name].get(aspect)))
                    if aspects:
                        entries.append((kind, id_type, name, aspects))
    result: dict[str, Any] = {"added": {}, "removed": {}, "changed": {}, "truncated": len(entries) > limit}
    for kind, id_type, name, aspects in entries[:limit]:
        if kind == "changed":
            result["changed"][f"{id_type}:{name}"] = aspects
        else:
            result[kind].setdefault(id_type, []).append(name)
    return result
