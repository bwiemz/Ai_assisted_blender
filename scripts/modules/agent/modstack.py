# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
A non-destructive Edit Poly stack, as 3ds Max has it. Each edit (extrude, inset, bevel, delete,
transform, material, shade, flip, tag) is one Geometry Nodes modifier with a node group of its own,
``AgentEdit.<op>.<name>``, whose interface is Geometry in and out. Its parameters live inside it as
value nodes named ``param:<key>``, so the group is the edit: sharing it between objects instances
the edit.

Selections never name element indices, so they survive topology changes above them. They are
fields over named attributes and the mesh itself:

- ``{"tag": name}``: the bool attribute ``agent_tag:<name>``, painted on the base mesh by ``tag``
  (edit-mode tools carry it to the faces they make) or stored by a TAG edit below;
- ``{"made_by": edit, "part": "top" | "side" | "faces"}``: what an edit below made, which it stores
  as ``agent_made:<edit>:<part>`` (EXTRUDE and INSET make top and side, BEVEL faces);
- ``{"normal": [x, y, z], "angle": deg}``, ``{"edge_angle": deg}`` (edges at least that sharp),
  ``{"material": name}``, ``{"box": [[min], [max]]}`` (object space), ``{"all": true}``;
- ``{"and": [...]}``, ``{"or": [...]}``, ``{"not": spec}``.

An edit stores its selection as ``agent_sel:<edit>`` on the selection's own domain and reads it in
the domain it works on, so a face selection given to an edge op means the edges of those faces.
"""

from __future__ import annotations

import json
import math
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal, cast

import bpy
import numpy as np

from ._numbers import finite, shown
from ._result import returns
from .schema import build_node_tree

__all__ = ("OPS", "collapse", "edit", "edits", "enable", "instance", "make_unique", "move", "remove", "stack", "tag",
           "update")

#: The edits there are.
OPS = ("EXTRUDE", "INSET", "BEVEL", "DELETE", "TRANSFORM", "MATERIAL", "SHADE", "FLIP", "TAG")
_RECORD = "agent_edit"
_DOMAINS = ("POINT", "EDGE", "FACE")
#: What each edit stores of what it made, as ``agent_made:<edit>:<part>``.
_PARTS: dict[str, tuple[str, ...]] = {"EXTRUDE": ("top", "side"), "INSET": ("top", "side"), "BEVEL": ("faces",)}
_SPEC_KEYS = {"tag": {"tag"}, "made_by": {"made_by", "part"}, "normal": {"normal", "angle"},
              "edge_angle": {"edge_angle"}, "material": {"material"}, "box": {"box"}, "all": {"all"},
              "and": {"and"}, "or": {"or"}, "not": {"not"}}
_MAX_NAME = 40  # agent_made:<name>:<part> stays a short attribute name
#: A BEVEL of edges leaves out the edges whose faces meet at less than this, in degrees.
_FLAT_DEGREES = 0.5


@dataclass(frozen=True)
class _Param:
    kind: str  # float, bool, int, vector, material, string, or enum
    default: Any
    choices: tuple[str, ...] = ()
    low: float = -math.inf
    high: float = math.inf


_PARAMS: dict[str, dict[str, _Param]] = {
    "EXTRUDE": {"distance": _Param("float", 0.1), "individual": _Param("bool", False)},
    "INSET": {"amount": _Param("float", 0.2, low=0.0, high=1.0), "depth": _Param("float", 0.0)},
    "BEVEL": {"width": _Param("float", 0.05, low=0.0), "segments": _Param("int", 1, low=1, high=1000),
              "shape": _Param("float", 0.5, low=0.0, high=1.0),
              "affect": _Param("enum", "EDGES", ("EDGES", "VERTICES"))},
    "DELETE": {"domain": _Param("enum", "FACE", _DOMAINS),
               "mode": _Param("enum", "ALL", ("ALL", "ONLY_FACE", "EDGE_FACE"))},
    "TRANSFORM": {"translate": _Param("vector", (0.0, 0.0, 0.0)), "rotate": _Param("vector", (0.0, 0.0, 0.0)),
                  "scale": _Param("vector", (1.0, 1.0, 1.0)), "pivot": _Param("enum", "CENTER", ("CENTER", "ORIGIN"))},
    "MATERIAL": {"material": _Param("material", None)},
    "SHADE": {"smooth": _Param("bool", True)},
    "FLIP": {},
    "TAG": {"tag": _Param("string", None), "domain": _Param("enum", "FACE", _DOMAINS),
            "type": _Param("enum", "BOOLEAN", ("BOOLEAN", "FLOAT"))},
}


@dataclass
class _Edit:
    modifier: bpy.types.NodesModifier
    group: bpy.types.GeometryNodeTree
    op: str
    name: str
    select: Any


# --- the object's edits ---------------------------------------------------------------------------


def _mesh_object(obj: object) -> bpy.types.Object:
    if not isinstance(obj, bpy.types.Object) or obj.type != 'MESH':
        raise TypeError(f"obj must be a mesh object, not {obj!r}")
    if obj.mode == 'EDIT':
        raise ValueError(f"{obj.name!r} is in edit mode: leave it first (edits read the mesh as it is saved)")
    return obj


def _record(group: bpy.types.NodeTree | None) -> dict[str, Any] | None:
    value = None if group is None else group.get(_RECORD)
    return dict(value.to_dict()) if value is not None and hasattr(value, "to_dict") else None


def edits(obj: bpy.types.Object) -> list[dict[str, Any]]:
    """The object's edits, bottom first: name, op, the modifier's index, the selection and params."""
    obj = _mesh_object(obj)
    return [{"name": e.name, "op": e.op, "index": list(obj.modifiers).index(e.modifier), "select": e.select,
             "params": _read_params(e.group, e.op), "group": e.group.name} for e in _edits(obj)]


def _edits(obj: bpy.types.Object) -> list[_Edit]:
    found: list[_Edit] = []
    for modifier in obj.modifiers:
        if modifier.type != 'NODES':
            continue
        modifier = cast(bpy.types.NodesModifier, modifier)
        group = modifier.node_group
        record = _record(group)
        if record is None or not isinstance(group, bpy.types.GeometryNodeTree):
            continue
        found.append(_Edit(modifier, group, str(record["op"]), str(record["name"]), json.loads(str(record["select"]))))
    return found


def _find(obj: bpy.types.Object, name: object) -> _Edit:
    for found in _edits(obj):
        if found.name == name:
            return found
    known = ", ".join(e.name for e in _edits(obj)) or "none"
    raise ValueError(f"{obj.name!r} has no edit {name!r} (edits: {known})")


# --- parameters -----------------------------------------------------------------------------------


def _check_value(op: str, key: str, value: object) -> Any:
    spec = _PARAMS[op][key]
    where = f"{op} {key}"
    if spec.kind in ("float", "int"):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not finite(value):
            raise ValueError(f"{where} must be a number, not {shown(value)}")
        if spec.kind == "int" and value != int(value):
            raise ValueError(f"{where} must be a whole number, not {shown(value)}")
        if not spec.low <= value <= spec.high:
            raise ValueError(f"{where} must be from {spec.low:g} to {spec.high:g}, not {value!r}")
        return int(value) if spec.kind == "int" else float(value)
    if spec.kind == "bool":
        if not isinstance(value, bool):
            raise ValueError(f"{where} must be true or false, not {value!r}")
        return value
    if spec.kind == "vector":
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise ValueError(f"{where} must be three numbers, not {value!r}")
        numbers = list(value)
        if len(numbers) != 3 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not finite(v)
                                    for v in numbers):
            raise ValueError(f"{where} must be three numbers, not {value!r}")
        return tuple(float(cast(float, v)) for v in numbers)
    if spec.kind == "enum":
        if value not in spec.choices:
            raise ValueError(f"{where} must be one of {', '.join(spec.choices)}, not {value!r}")
        return value
    if spec.kind == "material":
        if not isinstance(value, str) or bpy.data.materials.get(value) is None:
            raise ValueError(f"{where} must name a material, not {value!r}")
        return value
    if not isinstance(value, str) or not value or ":" in value or len(value) > _MAX_NAME:
        raise ValueError(f"{where} must be a name (no ':', at most {_MAX_NAME} characters), not {value!r}")
    return value


def _params(op: str, given: Mapping[str, object], base: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """``given`` checked against ``op``'s params, over ``base`` (or the defaults)."""
    known = _PARAMS[op]
    unknown = sorted(set(given) - set(known))
    if unknown:
        raise ValueError(f"{op} has no params {', '.join(unknown)} (params: {', '.join(known) or 'none'})")
    out = {key: param.default for key, param in known.items()}
    # Values read back from the group's param nodes may have been edited by hand: check them too,
    # before a rebuild clears a group every instance shares.
    merged = {**(base or {}), **given}
    for key, value in merged.items():
        out[key] = None if value is None and key not in given else _check_value(op, key, value)
    missing = [key for key, value in out.items() if value is None]
    if missing:
        raise ValueError(f"{op} needs {', '.join(missing)}")
    return out


def _read_params(group: bpy.types.NodeTree, op: str) -> dict[str, Any]:
    """The params as the group's ``param:<key>`` nodes hold them (edited by hand or not)."""
    out: dict[str, Any] = {}
    for key, spec in _PARAMS[op].items():
        node: Any = group.nodes.get(f"param:{key}")  # a value node: its value property depends on its type
        if node is None:
            out[key] = spec.default
        elif spec.kind == "float":
            out[key] = float(node.outputs[0].default_value)
        elif spec.kind == "bool":
            out[key] = bool(node.boolean)
        elif spec.kind == "int":
            out[key] = int(node.integer)
        elif spec.kind == "vector":
            out[key] = tuple(float(v) for v in node.vector)
        elif spec.kind == "material":
            out[key] = None if node.material is None else node.material.name
        else:
            out[key] = str(node.string)
    return out


# --- node graphs ----------------------------------------------------------------------------------


class _Graph:
    """A ``build_node_tree`` spec, built a node at a time."""

    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}
        self.links: list[list[str]] = []

    def add(self, kind: str, *, key: str | None = None, props: Mapping[str, Any] | None = None,
            inputs: Mapping[str, Any] | None = None) -> str:
        key = key or f"n{len(self.nodes)}"
        node: dict[str, Any] = {"type": kind, "location": [200 * (len(self.nodes) % 12), -200 * (len(self.nodes) // 12)]}
        if props:
            node["props"] = dict(props)
        if inputs:
            node["inputs"] = dict(inputs)
        self.nodes[key] = node
        return key

    def link(self, source: str, target: str) -> None:
        self.links.append([source, target])

    def spec(self) -> dict[str, Any]:
        return {"nodes": self.nodes, "links": self.links}


def _named(graph: _Graph, name: str) -> str:
    return graph.add("GeometryNodeInputNamedAttribute", props={"data_type": 'BOOLEAN'}, inputs={"Name": name}) + ".Attribute"


def _boolean(graph: _Graph, operation: str, sockets: Sequence[str]) -> str:
    out = sockets[0]
    for other in sockets[1:]:
        node = graph.add("FunctionNodeBooleanMath", props={"operation": operation})
        graph.link(out, f"{node}.Boolean")
        graph.link(other, f"{node}.Boolean_001")
        out = f"{node}.Boolean"
    return out


def _number(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not finite(value):
        raise ValueError(f"{what} must be a number, not {shown(value)}")
    return float(value)


def _vector(value: object, what: str) -> tuple[float, float, float]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 3:
        raise ValueError(f"{what} must be three numbers, not {value!r}")
    x, y, z = (_number(v, what) for v in value)
    return x, y, z


@dataclass
class _Context:
    obj: bpy.types.Object
    below: list[_Edit]  # the edits under the one being built


def _tag_domain(context: _Context, name: str) -> str | None:
    attribute = _attribute(cast(bpy.types.Mesh, context.obj.data), f"agent_tag:{name}")
    if attribute is not None and attribute.domain in _DOMAINS:
        return str(attribute.domain)
    for found in reversed(context.below):
        if found.op == "TAG":
            params = _read_params(found.group, "TAG")
            if params["tag"] == name:
                return str(params["domain"])
    return None


def _select(graph: _Graph, spec: object, context: _Context) -> tuple[str, str | None]:
    """The selection ``spec`` as a bool field (an output socket) and the domain it is natural on."""
    if not isinstance(spec, Mapping) or not spec:
        raise ValueError(f"a selection is an object like {{\"tag\": \"top\"}}, not {spec!r}")
    spec = cast(Mapping[str, object], spec)
    kind = next((k for k in _SPEC_KEYS if k in spec), None)
    if kind is None:
        raise ValueError(f"unknown selection {dict(spec)!r}: use one of {', '.join(_SPEC_KEYS)}")
    extra = sorted(set(spec) - _SPEC_KEYS[kind])
    if extra:
        raise ValueError(f"a {kind!r} selection has no keys {', '.join(extra)}")
    value = spec[kind]
    if kind == "tag":
        if not isinstance(value, str) or not value:
            raise ValueError(f"tag must be a name, not {value!r}")
        return _named(graph, f"agent_tag:{value}"), _tag_domain(context, value)
    if kind == "made_by":
        maker = next((e for e in context.below if e.name == value), None)
        part = spec.get("part")
        mesh = cast(bpy.types.Mesh, context.obj.data)
        if maker is None and _attribute(mesh, f"agent_made:{value}:{part}") is not None:
            return _named(graph, f"agent_made:{value}:{part}"), "FACE"  # an edit collapsed into the mesh
        if maker is None:
            raise ValueError(f"made_by {value!r}: no edit of that name below this one "
                             f"(below: {', '.join(e.name for e in context.below) or 'none'})")
        if part not in _PARTS.get(maker.op, ()):
            raise ValueError(f"made_by {value!r} ({maker.op}) makes {', '.join(_PARTS.get(maker.op, ())) or 'nothing'}, "
                             f"not part {part!r}")
        return _named(graph, f"agent_made:{value}:{part}"), "FACE"
    if kind == "normal":
        axis = np.array(_vector(value, "normal"))
        size = float(np.linalg.norm(axis))
        if size == 0.0:
            raise ValueError("normal must not be (0, 0, 0)")
        angle = _number(spec.get("angle", 5.0), "angle")
        if not 0.0 <= angle <= 180.0:
            raise ValueError(f"angle must be from 0 to 180 degrees, not {angle:g}")
        normal = graph.add("GeometryNodeInputNormal")
        dot = graph.add("ShaderNodeVectorMath", props={"operation": 'DOT_PRODUCT'},
                        inputs={"Vector_001": tuple(float(c) for c in axis / size)})
        graph.link(f"{normal}.Normal", f"{dot}.Vector")
        compare = graph.add("FunctionNodeCompare", props={"data_type": 'FLOAT', "operation": 'GREATER_EQUAL'},
                            inputs={"B": math.cos(math.radians(angle)) - 1e-6})
        graph.link(f"{dot}.Value", f"{compare}.A")
        return f"{compare}.Result", "FACE"
    if kind == "edge_angle":
        degrees = _number(value, "edge_angle")
        angle = graph.add("GeometryNodeInputMeshEdgeAngle")
        compare = graph.add("FunctionNodeCompare", props={"data_type": 'FLOAT', "operation": 'GREATER_EQUAL'},
                            inputs={"B": math.radians(degrees) - 1e-6})
        graph.link(f"{angle}.Unsigned Angle", f"{compare}.A")
        return f"{compare}.Result", "EDGE"
    if kind == "material":
        material = bpy.data.materials.get(value) if isinstance(value, str) else None
        if material is None:
            raise ValueError(f"material must name a material, not {value!r}")
        return graph.add("GeometryNodeMaterialSelection", inputs={"Material": material}) + ".Selection", "FACE"
    if kind == "box":
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 2:
            raise ValueError(f"box must be [[min x, y, z], [max x, y, z]], not {value!r}")
        low, high = (_vector(v, "box") for v in value)
        position = graph.add("GeometryNodeInputPosition")
        above = graph.add("FunctionNodeCompare", props={"data_type": 'VECTOR', "mode": 'ELEMENT',
                                                         "operation": 'GREATER_EQUAL'}, inputs={"B": low})
        under = graph.add("FunctionNodeCompare", props={"data_type": 'VECTOR', "mode": 'ELEMENT',
                                                         "operation": 'LESS_EQUAL'}, inputs={"B": high})
        graph.link(f"{position}.Position", f"{above}.A")
        graph.link(f"{position}.Position", f"{under}.A")
        return _boolean(graph, 'AND', [f"{above}.Result", f"{under}.Result"]), "FACE"
    if kind == "all":
        if value is not True:
            raise ValueError(f"all must be true, not {value!r}")
        return graph.add("FunctionNodeInputBool", props={"boolean": True}) + ".Boolean", None
    if kind == "not":
        inner, domain = _select(graph, value, context)
        node = graph.add("FunctionNodeBooleanMath", props={"operation": 'NOT'})
        graph.link(inner, f"{node}.Boolean")
        return f"{node}.Boolean", domain
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Sequence) or not value:
        raise ValueError(f"{kind} takes a non-empty list of selections, not {value!r}")
    parts = [_select(graph, item, context) for item in value]
    domains = {domain for _, domain in parts if domain is not None}
    return _boolean(graph, kind.upper(), [socket for socket, _ in parts]), domains.pop() if len(domains) == 1 else None


def _op_domain(op: str, params: Mapping[str, Any]) -> str:
    if op == "BEVEL":
        return "EDGE" if params["affect"] == "EDGES" else "POINT"
    if op in ("DELETE", "TAG"):
        return str(params["domain"])
    return "POINT" if op == "TRANSFORM" else "FACE"


def _value_node(graph: _Graph, op: str, key: str, value: Any) -> str:
    """The ``param:<key>`` node holding ``value``; returns its output socket."""
    kind = _PARAMS[op][key].kind
    name = f"param:{key}"
    if kind == "float":
        node = graph.add("ShaderNodeValue", key=name)
        graph.nodes[node]["outputs"] = value  # set after the build (a Value node keeps it on its output)
        return f"{node}.Value"
    if kind == "bool":
        return graph.add("FunctionNodeInputBool", key=name, props={"boolean": value}) + ".Boolean"
    if kind == "int":
        return graph.add("FunctionNodeInputInt", key=name, props={"integer": value}) + ".Integer"
    if kind == "vector":
        return graph.add("FunctionNodeInputVector", key=name, props={"vector": value}) + ".Vector"
    if kind == "material":
        return graph.add("GeometryNodeInputMaterial", key=name, props={"material": bpy.data.materials[value]}) + ".Material"
    return graph.add("FunctionNodeInputString", key=name, props={"string": value}) + ".String"


def _store(graph: _Graph, geometry: str, name: str, value: str, domain: str, data_type: str = 'BOOLEAN',
           key: str | None = None) -> str:
    node = graph.add("GeometryNodeStoreNamedAttribute", key=key, props={"data_type": data_type, "domain": domain},
                     inputs={"Name": name})
    graph.link(geometry, f"{node}.Geometry")
    graph.link(value, f"{node}.Value")
    return f"{node}.Geometry"


def _graph(op: str, name: str, select: object, params: Mapping[str, Any], context: _Context) -> _Graph:
    """The node graph of an edit: store its selection, do the op, store what it made."""
    graph = _Graph()
    graph.add("NodeGroupInput", key="in")
    graph.add("NodeGroupOutput", key="out")
    field, natural = _select(graph, select, context)
    domain = _op_domain(op, params)
    stored = _store(graph, "in.Geometry", f"agent_sel:{name}", field, natural or domain, key="select")
    selection = _named(graph, f"agent_sel:{name}")  # read in the op's own domain: faces give their edges
    values = {key: _value_node(graph, op, key, value) for key, value in params.items()}
    made: dict[str, str] = {}
    if op in ("EXTRUDE", "INSET"):
        extrude = graph.add("GeometryNodeExtrudeMesh", key="op", props={"mode": 'FACES'})
        graph.link(stored, f"{extrude}.Mesh")
        graph.link(selection, f"{extrude}.Selection")
        if op == "EXTRUDE":
            graph.link(values["distance"], f"{extrude}.Offset Scale")
            graph.link(values["individual"], f"{extrude}.Individual")
            out = f"{extrude}.Mesh"
        else:
            graph.link(values["depth"], f"{extrude}.Offset Scale")
            graph.nodes[extrude]["inputs"] = {"Individual": False}
            keep = graph.add("ShaderNodeMath", props={"operation": 'SUBTRACT'}, inputs={"Value": 1.0})
            graph.link(values["amount"], f"{keep}.Value_001")
            scale = graph.add("GeometryNodeScaleElements", props={"domain": 'FACE'}, inputs={"Scale Mode": "Uniform"})
            graph.link(f"{extrude}.Mesh", f"{scale}.Geometry")
            graph.link(f"{extrude}.Top", f"{scale}.Selection")
            graph.link(f"{keep}.Value", f"{scale}.Scale")
            out = f"{scale}.Geometry"
        made = {"top": f"{extrude}.Top", "side": f"{extrude}.Side"}
    elif op == "BEVEL":
        affect = "Edges" if params["affect"] == "EDGES" else "Vertices"
        bevel = graph.add("GeometryNodeMeshBevel", key="op", inputs={"Affect Kind": affect})
        graph.link(stored, f"{bevel}.Mesh")
        if params["affect"] == "EDGES":
            # Flat edges stay out: bevelling them adds faces and no shape, except that the vertex
            # where several meet rises by about 0.2 x the width (a tent on a triangulated lid).
            angle = graph.add("GeometryNodeInputMeshEdgeAngle")
            sharp = graph.add("FunctionNodeCompare", props={"data_type": 'FLOAT', "operation": 'GREATER_THAN'},
                              inputs={"B": math.radians(_FLAT_DEGREES)})
            graph.link(f"{angle}.Unsigned Angle", f"{sharp}.A")
            selection = _boolean(graph, "AND", [selection, f"{sharp}.Result"])
        graph.link(selection, f"{bevel}.Selection")
        # The node reads "Offset" for vertices only; edges take four per-side offsets.
        sockets = ([f"{side} Offset" for side in ("Start Left", "Start Right", "End Left", "End Right")]
                   if params["affect"] == "EDGES" else ["Offset"])
        for socket in sockets:
            graph.link(values["width"], f"{bevel}.{socket}")
        graph.link(values["segments"], f"{bevel}.Segments")
        graph.link(values["shape"], f"{bevel}.Shape")
        out = f"{bevel}.Mesh"
        made = {"faces": f"{bevel}.{'Edge Face' if params['affect'] == 'EDGES' else 'Vertex Face'}"}
    elif op == "DELETE":
        delete = graph.add("GeometryNodeDeleteGeometry", key="op", props={"domain": params["domain"], "mode": params["mode"]})
        graph.link(stored, f"{delete}.Geometry")
        graph.link(selection, f"{delete}.Selection")
        out = f"{delete}.Geometry"
    elif op == "TRANSFORM":
        out = _transform(graph, stored, selection, values, params)
    elif op == "MATERIAL":
        node = graph.add("GeometryNodeSetMaterial", key="op")
        graph.link(stored, f"{node}.Geometry")
        graph.link(selection, f"{node}.Selection")
        graph.link(values["material"], f"{node}.Material")
        out = f"{node}.Geometry"
    elif op == "SHADE":
        node = graph.add("GeometryNodeSetShadeSmooth", key="op", props={"domain": 'FACE'})
        graph.link(stored, f"{node}.Geometry")
        graph.link(selection, f"{node}.Selection")
        graph.link(values["smooth"], f"{node}.Shade Smooth")
        out = f"{node}.Geometry"
    elif op == "FLIP":
        node = graph.add("GeometryNodeFlipFaces", key="op")
        graph.link(stored, f"{node}.Mesh")
        graph.link(selection, f"{node}.Selection")
        out = f"{node}.Mesh"
    else:  # TAG: like enum params, the name shapes the graph (param:tag holds it; update rebuilds)
        node = graph.add("GeometryNodeStoreNamedAttribute", key="op",
                         props={"data_type": params["type"], "domain": params["domain"]},
                         inputs={"Name": f"agent_tag:{params['tag']}"})
        graph.link(stored, f"{node}.Geometry")
        graph.link(selection, f"{node}.Value")
        out = f"{node}.Geometry"
    for part, socket in made.items():
        out = _store(graph, out, f"agent_made:{name}:{part}", socket, "FACE")
    graph.link(out, "out.Geometry")
    return graph


def _transform(graph: _Graph, geometry: str, selection: str, values: Mapping[str, str], params: Mapping[str, Any]) -> str:
    """Scale, rotate (Euler degrees) and move the selected points about their centre or the origin."""
    if params["pivot"] == "CENTER":
        stats = graph.add("GeometryNodeAttributeStatistic", props={"data_type": 'FLOAT_VECTOR', "domain": 'POINT'})
        graph.link(geometry, f"{stats}.Geometry")
        graph.link(selection, f"{stats}.Selection")
        graph.link(graph.add("GeometryNodeInputPosition") + ".Position", f"{stats}.Attribute")
        pivot = f"{stats}.Mean"
    else:
        pivot = graph.add("FunctionNodeInputVector", props={"vector": (0.0, 0.0, 0.0)}) + ".Vector"
    position = graph.add("GeometryNodeInputPosition") + ".Position"
    steps: list[tuple[str, str, str]] = [('SUBTRACT', position, pivot), ('MULTIPLY', "", values["scale"]), ('ADD', "", pivot)]
    out = ""
    for operation, first, second in steps:
        node = graph.add("ShaderNodeVectorMath", props={"operation": operation})
        graph.link(first or out, f"{node}.Vector")
        graph.link(second, f"{node}.Vector_001")
        out = f"{node}.Vector"
    radians = graph.add("ShaderNodeVectorMath", props={"operation": 'SCALE'}, inputs={"Scale": math.pi / 180.0})
    graph.link(values["rotate"], f"{radians}.Vector")
    rotate = graph.add("ShaderNodeVectorRotate", props={"rotation_type": 'EULER_XYZ'})
    graph.link(out, f"{rotate}.Vector")
    graph.link(pivot, f"{rotate}.Center")
    graph.link(f"{radians}.Vector", f"{rotate}.Rotation")
    move = graph.add("ShaderNodeVectorMath", props={"operation": 'ADD'})
    graph.link(f"{rotate}.Vector", f"{move}.Vector")
    graph.link(values["translate"], f"{move}.Vector_001")
    node = graph.add("GeometryNodeSetPosition", key="op")
    graph.link(geometry, f"{node}.Geometry")
    graph.link(selection, f"{node}.Selection")
    graph.link(f"{move}.Vector", f"{node}.Position")
    return f"{node}.Geometry"


def _build(group: bpy.types.NodeTree, graph: _Graph) -> None:
    interface = group.interface
    assert interface is not None
    if not interface.items_tree:
        # socket_type takes any socket idname; the stub lists only 'DEFAULT'.
        _ = interface.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')  # pyright: ignore[reportArgumentType]
        _ = interface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')  # pyright: ignore[reportArgumentType]
    floats = {key: node.pop("outputs") for key, node in graph.nodes.items() if "outputs" in node}
    nodes = build_node_tree(group, graph.spec())
    for key, value in floats.items():
        output: Any = nodes[key].outputs[0]  # a Value node's float output: the NodeSocket stub has no default_value
        output.default_value = value


# --- evaluation -----------------------------------------------------------------------------------


@contextmanager
def _only_below(obj: bpy.types.Object, top: int) -> Generator[None]:
    """Only the modifiers up to index ``top`` (inclusive) on in the viewport, as they were afterwards."""
    saved = [modifier.show_viewport for modifier in obj.modifiers]
    try:
        for i, modifier in enumerate(obj.modifiers):
            if i > top:
                modifier.show_viewport = False
        yield
    finally:
        for modifier, visible in zip(obj.modifiers, saved, strict=True):
            modifier.show_viewport = visible


def _evaluated(obj: bpy.types.Object) -> bpy.types.Mesh:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh = obj.evaluated_get(depsgraph).data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


def _attribute(mesh: bpy.types.Mesh, name: str) -> bpy.types.Attribute | None:
    # Not attributes.get(): fake-bpy-module types it as returning only the default.
    return next((a for a in mesh.attributes if a.name == name), None)


def _count(mesh: bpy.types.Mesh, name: str) -> int:
    attribute = _attribute(mesh, name)
    if not isinstance(attribute, bpy.types.BoolAttribute):
        return 0
    values = np.zeros(len(attribute.data), dtype=bool)
    attribute.data.foreach_get("value", values)
    return int(values.sum())


def _report(obj: bpy.types.Object, found: _Edit) -> dict[str, Any]:
    """Faces before and after the edit, and how many elements its selection holds where it runs."""
    index = list(obj.modifiers).index(found.modifier)
    probe = found.group.copy()  # the edit with its op skipped: what it gets, and its selection
    assert isinstance(probe, bpy.types.GeometryNodeTree)
    shown = found.modifier.show_viewport
    try:
        _ = probe.links.new(probe.nodes["select"].outputs["Geometry"], probe.nodes["out"].inputs[0])
        with _only_below(obj, index):
            found.modifier.show_viewport = True  # a turned-off edit still reports what it would do
            found.modifier.node_group = probe
            before = _evaluated(obj)
            faces_before, selected = len(before.polygons), _count(before, f"agent_sel:{found.name}")
            found.modifier.node_group = found.group
            faces_after = len(_evaluated(obj).polygons)
    finally:
        found.modifier.node_group = found.group
        found.modifier.show_viewport = shown
        bpy.data.node_groups.remove(probe)
    report: dict[str, Any] = {"name": found.name, "faces_before": faces_before, "faces_after": faces_after,
                              "selected": selected}
    if selected == 0:
        report["warning"] = (f"{obj.name!r}: edit {found.name!r}'s selection {json.dumps(found.select)} picks nothing "
                             "on the mesh it gets")
    elif found.op == "BEVEL" and faces_after == faces_before:
        report["warning"] = (f"{obj.name!r}: edit {found.name!r} bevels nothing: a BEVEL of edges leaves out flat "
                             f"ones (faces meeting at under {_FLAT_DEGREES:g}°), and those are all its selection "
                             "holds; INSET to add topology across a flat face")
    return report


# --- the API --------------------------------------------------------------------------------------


def _new_name(obj: bpy.types.Object, op: str) -> str:
    taken = {e.name for e in _edits(obj)}
    k = 1
    while f"{op.capitalize()}{k}" in taken or f"AgentEdit.{op}.{op.capitalize()}{k}" in bpy.data.node_groups:
        k += 1
    return f"{op.capitalize()}{k}"


@returns("name", "faces_before", "faces_after", "selected", optional=("warning",))
def edit(obj: bpy.types.Object, op: str, *, select: object, name: str | None = None, index: int | None = None,
         **params: object) -> dict[str, Any]:
    """
    Add an edit to the object's modifier stack.

    :param op: One of ``OPS``. Params: EXTRUDE ``distance``, ``individual``; INSET ``amount`` (0..1
        toward each face's centre), ``depth``; BEVEL ``width``, ``segments``, ``shape``, ``affect``
        (EDGES or VERTICES; EDGES leaves flat edges alone, where faces meet at under 0.5°); DELETE ``domain``, ``mode`` (ALL, ONLY_FACE, EDGE_FACE); TRANSFORM
        ``translate``, ``rotate`` (Euler degrees), ``scale``, ``pivot`` (CENTER or ORIGIN);
        MATERIAL ``material``; SHADE ``smooth``; FLIP none; TAG ``tag``, ``domain``, ``type``
        (BOOLEAN or FLOAT).
    :param select: A selection spec (see the module's notes).
    :param name: The edit's name (default: the op and a number), unique on the object.
    :param index: Its place in the modifier stack (default: the top).
    :return: {"name", "faces_before", "faces_after", "selected", "warning" when nothing is selected, or a BEVEL changes no face}.
    """
    obj = _mesh_object(obj)
    if not isinstance(op, str) or op.upper() not in OPS:  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"op must be one of {', '.join(OPS)}, not {op!r}")
    op = op.upper()
    values = _params(op, params)
    present = _edits(obj)
    label: str = _new_name(obj, op) if name is None else _check_value("TAG", "tag", name)
    if any(e.name == label for e in present):
        raise ValueError(f"{obj.name!r} already has an edit {label!r}")
    count = len(obj.modifiers)
    position = count if index is None else index
    if isinstance(position, bool) or not isinstance(position, int) or not 0 <= position <= count:  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"index must be 0 to {count}, not {index!r}")
    modifiers = list(obj.modifiers)
    below = [e for e in present if modifiers.index(e.modifier) < position]
    graph = _graph(op, label, select, values, _Context(obj, below))
    group = bpy.data.node_groups.new(f"AgentEdit.{op}.{label}", "GeometryNodeTree")
    assert isinstance(group, bpy.types.GeometryNodeTree)
    group.is_modifier = True
    try:
        _build(group, graph)
    except Exception:
        bpy.data.node_groups.remove(group)
        raise
    group[_RECORD] = {"op": op, "name": label, "select": json.dumps(select)}
    modifier = cast(bpy.types.NodesModifier, obj.modifiers.new(group.name, 'NODES'))
    modifier.node_group = group
    if position != count:
        with bpy.context.temp_override(object=obj, active_object=obj):
            _ = bpy.ops.object.modifier_move_to_index(modifier=modifier.name, index=position)
    return _report(obj, _find(obj, label))


@returns("name", "faces_before", "faces_after", "selected", optional=("warning",))
def update(obj: bpy.types.Object, name: str, **params: object) -> dict[str, Any]:
    """
    Change an edit's params (any not given keep their values) and rebuild it; every object the
    edit is instanced on follows.

    :return: The edit's report, as ``edit`` gives it.
    """
    obj = _mesh_object(obj)
    found = _find(obj, name)
    values = _params(found.op, params, _read_params(found.group, found.op))
    modifiers = list(obj.modifiers)
    below = [e for e in _edits(obj) if modifiers.index(e.modifier) < modifiers.index(found.modifier)]
    _build(found.group, _graph(found.op, found.name, found.select, values, _Context(obj, below)))
    return _report(obj, found)


def tag(obj: bpy.types.Object, name: str, *, domain: str = "FACE", indices: Sequence[int] | None = None,
        select: object = None) -> int:
    """
    Paint the bool attribute ``agent_tag:<name>`` on the base mesh: the elements ``indices`` names,
    or those a selection spec picks now (on the mesh as saved, before any edit).

    :return: How many elements are tagged.
    """
    obj = _mesh_object(obj)
    name = _check_value("TAG", "tag", name)
    domain = _check_value("TAG", "domain", domain)
    if (indices is None) == (select is None):
        raise ValueError("give indices or select, one of them")
    mesh = cast(bpy.types.Mesh, obj.data)
    size = {"POINT": len(mesh.vertices), "EDGE": len(mesh.edges), "FACE": len(mesh.polygons)}[domain]
    values = np.zeros(size, dtype=bool)
    if indices is not None:
        if isinstance(indices, (str, bytes)) or not isinstance(indices, Sequence):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
            raise TypeError(f"indices must be a list of element indices, not {type(indices).__name__}")
        for i in cast(Sequence[object], indices):
            if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < size:
                raise ValueError(f"indices must be {domain.lower()} indices from 0 to {size - 1}, not {i!r}")
            values[i] = True
    else:
        values = _evaluate_select(obj, select, domain)
    attribute_name = f"agent_tag:{name}"
    old = _attribute(mesh, attribute_name)
    if old is not None:
        mesh.attributes.remove(old)
    attribute = mesh.attributes.new(attribute_name, 'BOOLEAN', cast(Literal['POINT', 'EDGE', 'FACE'], domain))
    assert isinstance(attribute, bpy.types.BoolAttribute)
    attribute.data.foreach_set("value", values)
    mesh.update()
    return int(values.sum())


def _evaluate_select(obj: bpy.types.Object, select: object, domain: str) -> np.ndarray:
    """What ``select`` picks on the base mesh, in ``domain``: a temporary modifier under every other."""
    graph = _Graph()
    graph.add("NodeGroupInput", key="in")
    graph.add("NodeGroupOutput", key="out")
    field, _ = _select(graph, select, _Context(obj, []))
    graph.link(_store(graph, "in.Geometry", "agent_probe", field, domain), "out.Geometry")
    group = bpy.data.node_groups.new("AgentEdit.probe", "GeometryNodeTree")
    assert group is not None
    modifier = None
    try:
        _build(group, graph)
        modifier = cast(bpy.types.NodesModifier, obj.modifiers.new("AgentEdit.probe", 'NODES'))
        modifier.node_group = group
        with bpy.context.temp_override(object=obj, active_object=obj):
            _ = bpy.ops.object.modifier_move_to_index(modifier=modifier.name, index=0)
        with _only_below(obj, 0):
            attribute = _evaluated(obj).attributes["agent_probe"]
            assert isinstance(attribute, bpy.types.BoolAttribute)
            values = np.zeros(len(attribute.data), dtype=bool)
            attribute.data.foreach_get("value", values)
        return values
    finally:
        if modifier is not None:
            obj.modifiers.remove(modifier)
        bpy.data.node_groups.remove(group)


# --- the stack ------------------------------------------------------------------------------------


def _made_by(spec: object) -> set[tuple[str, str]]:
    """The (edit, part) pairs a selection reads of what edits made."""
    if not isinstance(spec, Mapping):
        return set()
    spec = cast(Mapping[str, object], spec)
    if "made_by" in spec:
        return {(str(spec["made_by"]), str(spec.get("part")))}
    out: set[tuple[str, str]] = set()
    for key in ("and", "or"):
        items = spec.get(key)
        if isinstance(items, list):
            for item in cast(list[object], items):
                out |= _made_by(item)
    return out | _made_by(spec.get("not"))


def _entry(obj: bpy.types.Object, name: object) -> tuple[bpy.types.Modifier, _Edit | None]:
    """The modifier named (an edit's name, or any modifier's own), and its edit if it is one."""
    for found in _edits(obj):
        if found.name == name:
            return found.modifier, found
    modifier = obj.modifiers.get(name) if isinstance(name, str) else None
    if modifier is None:
        known = ", ".join(entry["name"] for entry in stack(obj)) or "none"
        raise ValueError(f"{obj.name!r} has no edit or modifier {name!r} (stack: {known})")
    return modifier, next((e for e in _edits(obj) if e.modifier == modifier), None)


def _instances(group: bpy.types.NodeTree, obj: bpy.types.Object) -> list[str]:
    return sorted({other.name for other in bpy.data.objects if other is not obj
                   and any(m.type == 'NODES' and cast(bpy.types.NodesModifier, m).node_group == group
                           for m in other.modifiers)})


def stack(obj: bpy.types.Object) -> list[dict[str, Any]]:
    """
    Every modifier, bottom first: name (the edit's, or the modifier's), modifier, type, enabled,
    op (None for a modifier that is not an edit), group, and instances (other objects sharing it).
    """
    obj = _mesh_object(obj)
    edits_by_modifier = {e.modifier.name: e for e in _edits(obj)}
    out: list[dict[str, Any]] = []
    for modifier in obj.modifiers:
        found = edits_by_modifier.get(modifier.name)
        out.append({"name": found.name if found else modifier.name, "modifier": modifier.name, "type": modifier.type,
                    "enabled": bool(modifier.show_viewport), "op": found.op if found else None,
                    "group": found.group.name if found else None,
                    "instances": _instances(found.group, obj) if found else []})
    return out


def _check_order(obj: bpy.types.Object, order: Sequence[bpy.types.Modifier]) -> None:
    """Every edit stays above the edits whose making it reads."""
    edits_by_modifier = {e.modifier.name: e for e in _edits(obj)}
    names = {e.name for e in edits_by_modifier.values()}
    below: set[str] = set()
    for modifier in order:
        found = edits_by_modifier.get(modifier.name)
        if found is None:
            continue
        for maker in sorted({maker for maker, _ in _made_by(found.select)}):
            if maker in names and maker not in below:
                raise ValueError(f"{found.name} reads what {maker} makes: {maker} must stay below it")
        below.add(found.name)


def _move_to(obj: bpy.types.Object, modifier: bpy.types.Modifier, index: int) -> None:
    if list(obj.modifiers).index(modifier) != index:
        with bpy.context.temp_override(object=obj, active_object=obj):
            _ = bpy.ops.object.modifier_move_to_index(modifier=modifier.name, index=index)


def _check_index(index: object, size: int) -> int:
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < size:
        raise ValueError(f"index must be 0 to {size - 1}, not {index!r}")
    return index


def move(obj: bpy.types.Object, name: str, index: int) -> None:
    """Move an edit (or any modifier) to ``index`` in the stack; an edit stays above those it reads."""
    obj = _mesh_object(obj)
    modifier, _ = _entry(obj, name)
    index = _check_index(index, len(obj.modifiers))
    order = [m for m in obj.modifiers if m != modifier]
    order.insert(index, modifier)
    _check_order(obj, order)
    _move_to(obj, modifier, index)


def enable(obj: bpy.types.Object, name: str, on: bool = True) -> None:
    """Turn an edit (or any modifier) on or off, in the viewport and in renders."""
    obj = _mesh_object(obj)
    if not isinstance(cast(object, on), bool):
        raise TypeError(f"on must be true or false, not {on!r}")
    modifier, _ = _entry(obj, name)
    modifier.show_viewport = modifier.show_render = on


def remove(obj: bpy.types.Object, name: str) -> None:
    """Remove an edit (its group too, once nothing uses it) or any modifier."""
    obj = _mesh_object(obj)
    modifier, found = _entry(obj, name)
    if found is not None:
        readers = [e.name for e in _edits(obj) if e is not found and found.name in {m for m, _ in _made_by(e.select)}]
        if readers:
            raise ValueError(f"{', '.join(readers)} read what {found.name} makes: remove or change them first")
    group = None if found is None else found.group
    obj.modifiers.remove(modifier)
    if group is not None and group.users == 0:
        bpy.data.node_groups.remove(group)


def instance(source: bpy.types.Object, name: str, targets: Sequence[bpy.types.Object] | bpy.types.Object, *,
             index: int | None = None) -> list[dict[str, Any]]:
    """
    Put ``source``'s edit on each target, sharing its group: an ``update`` on any changes them all.
    A selection that picks nothing on a target is reported with a warning naming it.

    :param index: The place in each target's stack (default: the top).
    :return: One edit report per target.
    """
    source = _mesh_object(source)
    found = _find(source, name)
    if isinstance(targets, bpy.types.Object):
        targets = [targets]
    if isinstance(targets, (str, bytes)) or not isinstance(targets, Sequence):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise TypeError(f"targets must be a list of mesh objects, not {type(targets).__name__}")
    checked = [_mesh_object(target) for target in targets]
    for k, target in enumerate(checked):
        if target in checked[:k]:
            raise ValueError(f"targets name {target.name!r} more than once")
        if any(e.name == found.name for e in _edits(target)):
            raise ValueError(f"{target.name!r} already has an edit {found.name!r}")
        if index is not None and (isinstance(index, bool) or not isinstance(index, int)  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
                                  or not 0 <= index <= len(target.modifiers)):
            raise ValueError(f"index must be 0 to {len(target.modifiers)} on {target.name!r}, not {index!r}")
    reports: list[dict[str, Any]] = []
    for target in checked:
        modifier = cast(bpy.types.NodesModifier, target.modifiers.new(found.group.name, 'NODES'))
        modifier.node_group = found.group
        if index is not None:
            _move_to(target, modifier, index)
        reports.append(_report(target, _find(target, found.name)))
    return reports


def make_unique(obj: bpy.types.Object, name: str) -> str:
    """
    Give the object its own copy of an instanced edit, so changes to it stay here. The edit keeps
    its name, so edits above that read what it makes still do.

    :return: The edit's name.
    """
    obj = _mesh_object(obj)
    found = _find(obj, name)
    if found.group.users > 1:
        copy = found.group.copy()
        assert isinstance(copy, bpy.types.GeometryNodeTree)
        found.modifier.node_group = copy
    return found.name


def collapse(obj: bpy.types.Object, upto: str | None = None) -> int:
    """
    Apply the modifiers from the bottom through ``upto`` (all with None) into the mesh, as Max's
    "Collapse To". Edits above keep working: what they read of the collapsed edits' making stays
    in the mesh as attributes; the other ``agent_made:*`` and every ``agent_sel:*`` go.

    :return: How many modifiers were applied.
    """
    obj = _mesh_object(obj)
    mesh = cast(bpy.types.Mesh, obj.data)
    keys = mesh.shape_keys
    if keys is not None and len(keys.key_blocks):
        raise ValueError(f"{obj.name!r} has shape keys ({', '.join(k.name for k in keys.key_blocks)}): applying "
                         "modifiers would lose them; apply or remove the keys first")
    modifiers = list(obj.modifiers)
    if not modifiers:
        return 0
    last = len(modifiers) - 1 if upto is None else modifiers.index(_entry(obj, upto)[0])
    chosen = modifiers[:last + 1]
    off = [m.name for m in chosen if not m.show_viewport]
    if off:
        raise ValueError(f"{', '.join(off)} {'is' if len(off) == 1 else 'are'} turned off: enable or remove "
                         f"{'it' if len(off) == 1 else 'them'} before collapsing")
    groups = [group for m in chosen if m.type == 'NODES'
              and _record(group := cast(bpy.types.NodesModifier, m).node_group) is not None]
    names = [m.name for m in chosen]
    for modifier_name in names:
        with bpy.context.temp_override(object=obj, active_object=obj):
            _ = bpy.ops.object.modifier_apply(modifier=modifier_name)
    for group in groups:
        if group is not None and group.users == 0:
            bpy.data.node_groups.remove(group)
    read = {f"agent_made:{maker}:{part}" for e in _edits(obj) for maker, part in _made_by(e.select)}
    mesh = cast(bpy.types.Mesh, obj.data)
    stale = [a.name for a in mesh.attributes
             if a.name.startswith("agent_sel:") or (a.name.startswith("agent_made:") and a.name not in read)]
    for attribute_name in stale:
        attribute = _attribute(mesh, attribute_name)
        if attribute is not None:
            mesh.attributes.remove(attribute)
    return len(names)
