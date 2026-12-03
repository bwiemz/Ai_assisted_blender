# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Live schema reflection from the running Blender, and a node-tree builder that validates
every node type, property and socket name against it.

Never guess socket names: ask ``node_types()`` or build trees with ``build_node_tree()``,
which fails loudly (``SchemaError``, with the closest valid names) instead of silently.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Iterable
from typing import Any, Literal

import bpy

from ._result import returns

__all__ = (
    "SchemaError",
    "build_node_tree",
    "enum_items",
    "node_types",
    "rna_struct",
    "socket",
    "suggest",
)

TreeType = Literal["ShaderNodeTree", "GeometryNodeTree", "CompositorNodeTree", "TextureNodeTree"]

TREE_TYPES: tuple[TreeType, ...] = (
    "ShaderNodeTree",
    "GeometryNodeTree",
    "CompositorNodeTree",
    "TextureNodeTree",
)


class SchemaError(ValueError):
    """A node type, property, socket or enum value that does not exist in this Blender."""


def suggest(name: str, candidates: Iterable[str]) -> str:
    """
    Text like `` (closest: 'a', 'b')`` naming the candidates closest to ``name``, ignoring case
    (``'srgb'`` finds ``'sRGB'``); empty if none.
    """
    by_lower: dict[str, list[str]] = {}
    for candidate in candidates:
        by_lower.setdefault(candidate.lower(), []).append(candidate)
    close = difflib.get_close_matches(name.lower(), list(by_lower), n=3, cutoff=0.4)
    found = [candidate for lowered in close for candidate in by_lower[lowered]][:3]
    return f" (closest: {', '.join(repr(c) for c in found)})" if found else ""


def _json_value(value: Any) -> Any:
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if hasattr(value, "__len__") and not isinstance(value, bpy.types.bpy_struct):
        try:
            return [_json_value(v) for v in value]
        except TypeError:
            return None
    if isinstance(value, bpy.types.ID):
        return value.name
    return None


def _property_info(prop: bpy.types.Property) -> dict[str, Any]:
    info: dict[str, Any] = {"identifier": prop.identifier, "type": prop.type}
    if prop.subtype not in {'NONE', ''}:
        info["subtype"] = prop.subtype
    if isinstance(prop, bpy.types.EnumProperty):
        info["enum_items"] = [item.identifier for item in prop.enum_items]
        info["default"] = sorted(prop.default_flag) if prop.is_enum_flag else prop.default
    elif isinstance(prop, (bpy.types.BoolProperty, bpy.types.IntProperty, bpy.types.FloatProperty)):
        info["default"] = (
            _json_value(prop.default_array) if prop.is_array and prop.array_length > 0 else prop.default)
    elif isinstance(prop, bpy.types.StringProperty):
        info["default"] = prop.default
    elif isinstance(prop, (bpy.types.PointerProperty, bpy.types.CollectionProperty)):
        info["fixed_type"] = prop.fixed_type.identifier if prop.fixed_type else None
    if prop.is_readonly:
        info["readonly"] = True
    return info


def _socket_info(sock: bpy.types.NodeSocket) -> dict[str, Any]:
    info: dict[str, Any] = {
        "identifier": sock.identifier,
        "name": sock.name,
        "type": sock.bl_idname,
        "enabled": bool(getattr(sock, "enabled", True)),
    }
    # default_value is defined per socket subclass (NodeSocketFloat, ...), not on NodeSocket.
    default = getattr(sock, "default_value", None)
    if default is not None:
        info["default"] = _json_value(default)
    return info


_BASE_NODE_PROPS: set[str] = set()


def _base_node_props() -> set[str]:
    if not _BASE_NODE_PROPS:
        _BASE_NODE_PROPS.update(p.identifier for p in bpy.types.Node.bl_rna.properties)
    return _BASE_NODE_PROPS


def _candidate_node_idnames() -> list[str]:
    result: list[str] = []
    abstract = {"Node", "NodeInternal", "NodeCustomGroup", "ShaderNode", "GeometryNode",
                "CompositorNode", "TextureNode", "FunctionNode", "NodeGroup"}
    for name in dir(bpy.types):
        cls = getattr(bpy.types, name, None)
        if not isinstance(cls, type) or name in abstract:
            continue
        # Classes in bpy.types are named by their RNA identifier (a node's bl_idname).
        if issubclass(cls, bpy.types.Node):
            result.append(name)
    return sorted(set(result))


_cache: dict[tuple[str, tuple[int, int, int], str], dict[str, dict[str, Any]]] = {}


@returns(dynamic=True, nested={"*": ("name", "bl_idname", "inputs", "outputs", "properties")})
def node_types(tree_type: str = "ShaderNodeTree") -> dict[str, dict[str, Any]]:
    """
    Every node type that can be added to a tree of ``tree_type``, read from this Blender.

    :param tree_type: One of "ShaderNodeTree", "GeometryNodeTree", "CompositorNodeTree",
        "TextureNodeTree".
    :return: {bl_idname: {"name", "bl_idname", "inputs": [{"identifier", "name", "type",
        "default", "enabled"}], "outputs": [...], "properties": [{"identifier", "type",
        "default", "enum_items"?, ...}]}}. Sockets are listed as they are on a freshly added
        node; changing a property (e.g. a Math node's operation) can enable other sockets.
    """
    if tree_type not in TREE_TYPES:
        raise SchemaError(f"unknown tree type {tree_type!r}{suggest(tree_type, TREE_TYPES)}")
    key = (tree_type, bpy.app.version, bpy.app.build_hash.decode())
    cached = _cache.get(key)
    if cached is not None:
        return cached

    base = _base_node_props()
    result: dict[str, dict[str, Any]] = {}
    tree = bpy.data.node_groups.new("agent_schema_tmp", tree_type)
    if tree is None:
        raise RuntimeError(f"could not create a {tree_type}")
    try:
        for idname in _candidate_node_idnames():
            try:
                node = tree.nodes.new(idname)
            except RuntimeError:
                continue
            if node.bl_idname != idname or node.bl_idname == "NodeUndefined":
                tree.nodes.remove(node)
                continue
            result[idname] = {
                "name": node.bl_label or node.name,
                "bl_idname": idname,
                "inputs": [_socket_info(s) for s in node.inputs],
                "outputs": [_socket_info(s) for s in node.outputs],
                "properties": [
                    _property_info(p) for p in node.bl_rna.properties
                    if p.identifier not in base and p.identifier != "rna_type"
                ],
            }
            tree.nodes.remove(node)
    finally:
        bpy.data.node_groups.remove(tree)
    _cache[key] = result
    return result


@returns("identifier", "description", "base", "properties", "functions")
def rna_struct(name: str) -> dict[str, Any]:
    """
    Properties and functions of an RNA struct (``bpy.types.<name>``), read from this Blender.

    :return: {"identifier", "description", "base", "properties": [...], "functions":
        [{"identifier", "description", "parameters": [...], "returns": [...]}]}
    """
    cls = getattr(bpy.types, name, None)
    if cls is None or not hasattr(cls, "bl_rna"):
        raise SchemaError(f"no RNA struct {name!r}{suggest(name, dir(bpy.types))}")
    rna = cls.bl_rna
    functions = []
    for func in rna.functions:
        params = [_property_info(p) for p in func.parameters if not p.is_output]
        returns = [_property_info(p) for p in func.parameters if p.is_output]
        functions.append({"identifier": func.identifier, "description": func.description,
                          "parameters": params, "returns": returns})
    return {
        "identifier": rna.identifier,
        "description": rna.description,
        "base": rna.base.identifier if rna.base else None,
        "properties": [_property_info(p) for p in rna.properties if p.identifier != "rna_type"],
        "functions": functions,
    }


_ENUM_ERROR = re.compile(r"not found in \((.*)\)")


def enum_items(data_path: str) -> list[str]:
    """
    Valid identifiers of an enum property, resolved against ``bpy.context``.

    Dynamic enums (whose items depend on what is registered, e.g. render engines) are read by
    asking Blender itself, so the answer always matches this build.

    :param data_path: e.g. "scene.render.engine" or "object.mode".
    """
    owner_path, _, prop_name = data_path.rpartition(".")
    owner: Any = bpy.context
    for part in owner_path.split(".") if owner_path else []:
        owner = getattr(owner, part, None)
        if owner is None:
            raise SchemaError(f"cannot resolve {owner_path!r} from bpy.context")
    props = owner.bl_rna.properties
    if prop_name not in props:
        raise SchemaError(f"{type(owner).__name__} has no property {prop_name!r}"
                          f"{suggest(prop_name, props.keys())}")
    prop = props[prop_name]
    if prop.type != 'ENUM':
        raise SchemaError(f"{data_path} is a {prop.type} property, not an enum")
    # ``enum_items`` lists only the static items; dynamic enums (render engines, many node
    # enums) are resolved by Blender when a value is assigned. Assigning an invalid value
    # fails without changing anything, and the error lists the items valid right now.
    if not prop.is_readonly:
        invalid: Any = {"__agent_invalid__"} if prop.is_enum_flag else "__agent_invalid__"
        try:
            setattr(owner, prop_name, invalid)
        except TypeError as ex:
            match = _ENUM_ERROR.search(str(ex))
            if match:
                return [s.strip().strip("'\"") for s in match.group(1).split(",") if s.strip()]
    return [item.identifier for item in prop.enum_items]


def socket(
    node: bpy.types.Node, name_or_identifier: str, *, output: bool = False
) -> bpy.types.NodeSocket:
    """
    A node's socket by identifier or display name, preferring enabled sockets.

    :raises SchemaError: With the node's valid socket names when none matches.
    """
    sockets = node.outputs if output else node.inputs
    matches = [s for s in sockets if s.identifier == name_or_identifier]
    matches += [s for s in sockets if s.name == name_or_identifier and s not in matches]
    enabled = [s for s in matches if getattr(s, "enabled", True)]
    if enabled:
        return enabled[0]
    if matches:
        return matches[0]
    names = [s.name for s in sockets if getattr(s, "enabled", True)]
    names += [s.identifier for s in sockets if getattr(s, "enabled", True)]
    kind = "output" if output else "input"
    raise SchemaError(
        f"{node.bl_idname} ({node.name}) has no {kind} {name_or_identifier!r}"
        f"{suggest(name_or_identifier, names)}; {kind}s: {sorted(set(names))}")


def _set_property(node: bpy.types.Node, prop: str, value: Any) -> None:
    props = node.bl_rna.properties
    if prop not in props:
        raise SchemaError(f"{node.bl_idname} has no property {prop!r}{suggest(prop, props.keys())}")
    try:
        setattr(node, prop, value)
    except (TypeError, ValueError) as ex:
        rna_prop = props[prop]
        if isinstance(rna_prop, bpy.types.EnumProperty):
            items = [i.identifier for i in rna_prop.enum_items]
            raise SchemaError(f"{node.bl_idname}.{prop} = {value!r} is invalid"
                              f"{suggest(str(value), items)}; valid: {items}") from ex
        raise SchemaError(f"{node.bl_idname}.{prop} = {value!r}: {ex}") from ex


def _add_items(node: bpy.types.Node, collection_name: str, entries: Any) -> None:
    """Add dynamic socket items (``capture_items``, ``repeat_items``, ...) through their ``new``."""
    props = node.bl_rna.properties
    collection = getattr(node, collection_name, None) if collection_name in props else None
    if collection is None or not isinstance(props[collection_name], bpy.types.CollectionProperty) \
            or not callable(getattr(collection, "new", None)):
        collections = [p.identifier for p in props if isinstance(p, bpy.types.CollectionProperty)
                       and callable(getattr(getattr(node, p.identifier, None), "new", None))]
        raise SchemaError(f"{node.bl_idname} has no item collection {collection_name!r}"
                          f"{suggest(collection_name, collections)}; collections: {collections}")
    if not isinstance(entries, list | tuple):
        raise SchemaError(f"{node.bl_idname}.{collection_name} items must be a list of argument lists")
    for entry in entries:
        args = list(entry) if isinstance(entry, list | tuple) else [entry]
        try:
            _ = collection.new(*args)
        except (TypeError, ValueError, RuntimeError) as ex:
            raise SchemaError(f"{node.bl_idname}.{collection_name}.new{tuple(args)!r}: {ex}") from ex


@returns(dynamic=True)
def build_node_tree(
    tree: bpy.types.NodeTree | bpy.types.Material, spec: dict[str, Any], *, clear: bool = True
) -> dict[str, bpy.types.Node]:
    """
    Build nodes and links from a spec, validating every name against this Blender.

    Spec::

        {
          "nodes": {
            "bsdf": {"type": "ShaderNodeBsdfPrincipled", "location": [0, 0],
                     "props": {...}, "inputs": {"Base Color": [1, 0, 0, 1], "Roughness": 0.4}},
            "out": {"type": "ShaderNodeOutputMaterial", "location": [300, 0]},
            "cap": {"type": "GeometryNodeCaptureAttribute",
                    "items": {"capture_items": [["FLOAT", "height"], ["VECTOR", "rest"]]}},
          },
          "links": [["bsdf.BSDF", "out.Surface"]],
        }

    Properties are set first (properties can enable other sockets), then ``items`` (arguments to
    each item collection's ``new``, for nodes whose sockets are items: capture, repeat, bake,
    ...), then input values. Sockets are found by identifier or name. For a material, its node
    tree is used.

    :param clear: Remove existing nodes first.
    :return: {key: node}; node names equal the keys.
    :raises SchemaError: On any unknown node type, property, socket or enum value.
    """
    node_tree = tree.node_tree if isinstance(tree, bpy.types.Material) else tree
    if node_tree is None:
        raise SchemaError(f"material {tree.name!r} has no node tree")
    tree = node_tree
    if clear:
        tree.nodes.clear()

    known = node_types(tree.bl_idname) if tree.bl_idname in TREE_TYPES else None
    nodes: dict[str, bpy.types.Node] = {}
    for key, nspec in spec.get("nodes", {}).items():
        node_type = nspec.get("type")
        if not node_type:
            raise SchemaError(f"node {key!r} has no 'type'")
        if known is not None and node_type not in known:
            raise SchemaError(f"node {key!r}: unknown type {node_type!r} for {tree.bl_idname}"
                              f"{suggest(node_type, known)}")
        try:
            node = tree.nodes.new(node_type)
        except RuntimeError as ex:
            raise SchemaError(f"node {key!r}: cannot add {node_type!r} to {tree.bl_idname}: {ex}") from ex
        node.name = key
        node.label = nspec.get("label", "")
        if "location" in nspec:
            node.location = nspec["location"]
        for prop, value in nspec.get("props", {}).items():
            _set_property(node, prop, value)
        for collection_name, entries in nspec.get("items", {}).items():
            _add_items(node, collection_name, entries)
        for name, value in nspec.get("inputs", {}).items():
            sock = socket(node, name)
            if not hasattr(sock, "default_value"):
                raise SchemaError(f"{node_type} input {name!r} ({sock.bl_idname}) takes no value")
            try:
                # Defined per socket subclass, so the NodeSocket stub does not have it.
                setattr(sock, "default_value", value)  # noqa: B010
            except (TypeError, ValueError) as ex:
                raise SchemaError(f"{node_type} input {name!r} = {value!r}: {ex}") from ex
        nodes[key] = node

    for link in spec.get("links", []):
        if len(link) != 2:
            raise SchemaError(f"link {link!r} must be [\"node.output\", \"node.input\"]")
        (from_key, _, from_sock), (to_key, _, to_sock) = (s.partition(".") for s in link)
        for k in (from_key, to_key):
            if k not in nodes:
                raise SchemaError(f"link {link!r}: no node {k!r}{suggest(k, nodes)}")
        tree.links.new(socket(nodes[from_key], from_sock, output=True),
                       socket(nodes[to_key], to_sock))
    return nodes
