# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Exported FBX and glTF files read back as an engine's importer reads them: the node tree with each
node's transform, mesh vertices, triangle counts and morph target names, bones, animation spans
and (FBX) the morph target curves. Nothing is imported into Blender.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np

#: FBX time units per second.
KTIME_SECOND = 46186158000


@dataclass
class Node:
    """One node of a file's scene."""

    name: str
    #: ``mesh``, ``bone`` or ``null`` (anything else: empties, an armature's node).
    kind: str
    #: Index of the parent node, -1 at the top.
    parent: int
    #: 4 x 4 transform relative to the parent.
    local: np.ndarray
    #: Vertex positions in the node's space (for a skinned glTF mesh, the scene's: glTF ignores
    #: the transform of a skinned mesh's node).
    vertices: np.ndarray | None = None
    triangles: int = 0
    skinned: bool = False
    #: The mesh's morph targets (FBX blend shape channels, glTF targets), in the file's order.
    morph_targets: list[str] = field(default_factory=list)


@dataclass
class FileScene:
    """What a file holds, in its own axes and units."""

    format: str
    nodes: list[Node]
    #: FBX: the file's up, front and coordinate axes as unit vectors (None for glTF: +Y up, +Z front).
    axes: tuple[np.ndarray, np.ndarray, np.ndarray] | None
    #: FBX's UnitScaleFactor: centimetres per file unit (glTF: metres, so 100).
    unit_scale: float
    #: Frames per second the file states (FBX), or None.
    fps: float | None
    #: Animation name, start and end in seconds.
    animations: list[tuple[str, float, float]] = field(default_factory=list)
    #: FBX: each animated morph target (blend shape channel, by name) and its keys: time in
    #: seconds, weight in percent (0-100). Empty for glTF.
    morph_curves: dict[str, list[tuple[float, float]]] = field(default_factory=dict)

    def world(self, index: int) -> np.ndarray:
        """Node ``index``'s transform in the file's scene."""
        matrix = np.eye(4)
        while index >= 0:
            node = self.nodes[index]
            matrix = node.local @ matrix
            index = node.parent
        return matrix

    def world_vertices(self, index: int) -> np.ndarray:
        """Node ``index``'s vertices in the file's scene (empty for a node without a mesh)."""
        node = self.nodes[index]
        if node.vertices is None:
            return np.zeros((0, 3))
        if node.skinned and self.format == "GLTF":
            return node.vertices
        matrix = self.world(index)
        return node.vertices @ matrix[:3, :3].T + matrix[:3, 3]

    def named(self, name: str) -> list[int]:
        return [i for i, node in enumerate(self.nodes) if node.name == name]

    def bones(self) -> list[int]:
        return [i for i, node in enumerate(self.nodes) if node.kind == "bone"]

    def root_bones(self) -> list[str]:
        """Bones whose parent is not a bone."""
        return [self.nodes[i].name for i in self.bones()
                if self.nodes[i].parent < 0 or self.nodes[self.nodes[i].parent].kind != "bone"]


def read(path: str | Path) -> FileScene:
    """Read an ``.fbx``, ``.glb`` or ``.gltf`` file."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in (".fbx", ".glb", ".gltf"):
        raise ValueError(f"cannot read {path.name!r}: not .fbx, .glb or .gltf")
    try:
        return _read_fbx(path) if suffix == ".fbx" else _read_gltf(path)
    except ValueError:
        raise
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError, UnicodeDecodeError, struct.error,
            OSError) as ex:  # a damaged or unusual file: say so rather than fail
        raise ValueError(f"cannot read {path.name!r}: {type(ex).__name__}: {ex}") from ex


# ---------------------------------------------------------------------------------------------
# FBX


def _rotation(axis: int, degrees: float) -> np.ndarray:
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    i, j = ((1, 2), (2, 0), (0, 1))[axis]
    matrix = np.eye(3)
    matrix[i, i], matrix[i, j], matrix[j, i], matrix[j, j] = c, -s, s, c
    return matrix


#: FBX rotation orders (eEulerXYZ ... eEulerZYX): the axes in the order they turn.
_ORDERS = {0: (0, 1, 2), 1: (0, 2, 1), 2: (1, 2, 0), 3: (1, 0, 2), 4: (2, 0, 1), 5: (2, 1, 0)}


def _euler(degrees: tuple[float, float, float], order: int) -> np.ndarray:
    matrix = np.eye(3)
    for axis in _ORDERS.get(order, (0, 1, 2)):
        matrix = _rotation(axis, degrees[axis]) @ matrix
    return matrix


def _props(elem: Any) -> dict[bytes, list[Any]]:
    """An element's Properties70 as name to values."""
    out: dict[bytes, list[Any]] = {}
    for child in elem.elems:
        if child.id == b"Properties70":
            for prop in child.elems:
                out[bytes(prop.props[0])] = list(prop.props[4:])
    return out


def _child(elem: Any, name: bytes) -> Any | None:
    return next((c for c in elem.elems if c.id == name), None)


def _vector(props: dict[bytes, list[Any]], name: bytes, default: float) -> tuple[float, float, float]:
    values = props.get(name)
    if not values or len(values) < 3:
        return (default, default, default)
    return (float(values[0]), float(values[1]), float(values[2]))


def _fbx_local(props: dict[bytes, list[Any]]) -> np.ndarray:
    """A node's transform: T * Rpre * R * Rpost^-1 * S (pivots and offsets, which Blender does not
    write, are left out)."""
    order = int(props.get(b"RotationOrder", [0])[0])
    rotation = _euler(_vector(props, b"Lcl Rotation", 0.0), order)
    if int(props.get(b"RotationActive", [0])[0]):
        pre = _euler(_vector(props, b"PreRotation", 0.0), 0)
        post = _euler(_vector(props, b"PostRotation", 0.0), 0)
        rotation = pre @ rotation @ post.T
    matrix = np.eye(4)
    matrix[:3, :3] = rotation @ np.diag(_vector(props, b"Lcl Scaling", 1.0))
    matrix[:3, 3] = _vector(props, b"Lcl Translation", 0.0)
    return matrix


def _fbx_name(value: object) -> str:
    raw = bytes(cast(bytes, value))
    return raw.split(b"\x00\x01")[0].decode("utf-8", "replace")


def _triangles(polygon_vertex_index: np.ndarray) -> int:
    """Triangles in FBX polygons (each polygon's last index is stored as -index - 1)."""
    ends = np.flatnonzero(polygon_vertex_index < 0)
    if len(ends) == 0:
        return 0
    sides = np.diff(np.concatenate(([-1], ends)))
    return int(np.sum(sides - 2))


def _read_fbx(path: Path) -> FileScene:
    from io_scene_fbx import parse_fbx

    try:
        root, _version = parse_fbx.parse(str(path))
    except Exception as ex:
        raise ValueError(f"{path.name!r} is not a binary FBX file Blender can read: {ex}") from ex
    settings = _child(root, b"GlobalSettings")
    global_props = _props(settings) if settings is not None else {}

    def axis(name: bytes, default: int) -> np.ndarray:
        index = int(global_props.get(name, [default])[0])
        sign = int(global_props.get(name + b"Sign", [1])[0])
        vector = np.zeros(3)
        vector[index] = 1.0 if sign >= 0 else -1.0
        return vector

    axes = (axis(b"UpAxis", 1), axis(b"FrontAxis", 2), axis(b"CoordAxis", 0))
    unit_scale = float(global_props.get(b"UnitScaleFactor", [1.0])[0])
    fps_values = global_props.get(b"CustomFrameRate")
    fps = float(fps_values[0]) if fps_values and float(fps_values[0]) > 0.0 else None

    objects = _child(root, b"Objects")
    models: dict[int, Any] = {}
    geometries: dict[int, Any] = {}
    stacks: list[Any] = []
    channels: dict[int, str] = {}  # blend shape channel -> its name
    curve_nodes: set[int] = set()
    curves: dict[int, Any] = {}
    if objects is not None:
        for elem in objects.elems:
            if elem.id == b"Model":
                models[int(elem.props[0])] = elem
            elif elem.id == b"Geometry" and bytes(elem.props[2]) == b"Mesh":
                geometries[int(elem.props[0])] = elem
            elif elem.id == b"AnimationStack":
                stacks.append(elem)
            elif elem.id == b"Deformer" and bytes(elem.props[2]) == b"BlendShapeChannel":
                channels[int(elem.props[0])] = _fbx_name(elem.props[1])
            elif elem.id == b"AnimationCurveNode":
                curve_nodes.add(int(elem.props[0]))
            elif elem.id == b"AnimationCurve":
                curves[int(elem.props[0])] = elem
    parents: dict[int, int] = {}
    geometry_of: dict[int, int] = {}
    skinned: set[int] = set()
    deformers: dict[int, int] = {}  # deformer -> geometry
    channel_of: dict[int, int] = {}  # blend shape channel -> its blend shape deformer
    weight_of: dict[int, int] = {}  # blend shape channel -> the curve node animating its DeformPercent
    curve_of: dict[int, int] = {}  # curve node -> its DeformPercent curve
    connections = _child(root, b"Connections")
    if connections is not None:
        for link in connections.elems:
            if link.id == b"C" and bytes(link.props[0]) == b"OP" and len(link.props) > 3:
                child, parent, prop = int(link.props[1]), int(link.props[2]), bytes(link.props[3])
                if child in curve_nodes and parent in channels and prop == b"DeformPercent":
                    weight_of[parent] = child
                elif child in curves and parent in curve_nodes and prop == b"d|DeformPercent":
                    curve_of[parent] = child
                continue
            if link.id != b"C" or bytes(link.props[0]) != b"OO":
                continue
            child, parent = int(link.props[1]), int(link.props[2])
            if child in models and (parent in models or parent == 0):
                parents[child] = parent
            elif child in geometries and parent in models:
                geometry_of[parent] = child
            elif parent in geometries:
                deformers[child] = parent
            elif child in channels:
                channel_of[child] = parent
    morphs: dict[int, list[str]] = {}  # geometry -> its channels' names
    for channel, name in channels.items():
        geometry = deformers.get(channel_of.get(channel, -1))
        if geometry is not None:
            morphs.setdefault(geometry, []).append(name)
    if objects is not None:
        for elem in objects.elems:
            if elem.id == b"Deformer" and bytes(elem.props[2]) == b"Skin" and int(elem.props[0]) in deformers:
                skinned.add(deformers[int(elem.props[0])])

    order = list(models)
    index_of = {uid: i for i, uid in enumerate(order)}
    nodes: list[Node] = []
    for uid in order:
        model = models[uid]
        kind_raw = bytes(model.props[2])
        kind = "mesh" if kind_raw == b"Mesh" else "bone" if kind_raw == b"LimbNode" else "null"
        parent = parents.get(uid, 0)
        node = Node(_fbx_name(model.props[1]), kind, index_of.get(parent, -1), _fbx_local(_props(model)))
        geometry_uid = geometry_of.get(uid)
        if geometry_uid is not None:
            geometry = geometries[geometry_uid]
            vertices = _child(geometry, b"Vertices")
            indices = _child(geometry, b"PolygonVertexIndex")
            if vertices is not None:
                node.vertices = np.asarray(vertices.props[0], dtype=np.float64).reshape(-1, 3)
            if indices is not None:
                node.triangles = _triangles(np.asarray(indices.props[0], dtype=np.int64))
            node.skinned = geometry_uid in skinned
            node.morph_targets = list(morphs.get(geometry_uid, []))
        nodes.append(node)
    animations: list[tuple[str, float, float]] = []
    for stack in stacks:
        props = _props(stack)
        start = int(props.get(b"LocalStart", [0])[0])
        stop = int(props.get(b"LocalStop", [0])[0])
        animations.append((_fbx_name(stack.props[1]), start / KTIME_SECOND, stop / KTIME_SECOND))
    morph_curves: dict[str, list[tuple[float, float]]] = {}
    for channel, node in weight_of.items():
        curve = curves.get(curve_of.get(node, -1))
        times = _child(curve, b"KeyTime") if curve is not None else None
        values = _child(curve, b"KeyValueFloat") if curve is not None else None
        if times is not None and values is not None:
            morph_curves[channels[channel]] = [(int(t) / KTIME_SECOND, float(v))
                                               for t, v in zip(times.props[0], values.props[0], strict=True)]
    return FileScene("FBX", nodes, axes, unit_scale, fps, animations, morph_curves)


# ---------------------------------------------------------------------------------------------
# glTF

_COMPONENTS = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _gltf_document(path: Path) -> tuple[dict[str, Any], list[bytes]]:
    data = path.read_bytes()
    if path.suffix.lower() == ".glb":
        if len(data) < 20 or data[:4] != b"glTF":
            raise ValueError(f"{path.name!r} is not a GLB file")
        offset = 12
        document: dict[str, Any] | None = None
        binary = b""
        while offset + 8 <= len(data):
            length, kind = struct.unpack_from("<I4s", data, offset)
            chunk = data[offset + 8:offset + 8 + length]
            if kind == b"JSON":
                document = json.loads(chunk)
            elif kind == b"BIN\x00":
                binary = chunk
            offset += 8 + length
        if document is None:
            raise ValueError(f"{path.name!r} has no JSON chunk")
        buffers = [binary]
        for extra in document.get("buffers", [])[1:]:
            buffers.append((path.parent / str(extra["uri"])).read_bytes())
        return document, buffers
    parsed = cast(dict[str, Any], json.loads(data))
    buffers: list[bytes] = []
    for buffer in parsed.get("buffers", []):
        uri = str(buffer.get("uri", ""))
        if uri.startswith("data:"):
            import base64

            buffers.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            buffers.append((path.parent / uri).read_bytes())
    return parsed, buffers


def _accessor(document: dict[str, Any], buffers: list[bytes], index: int) -> np.ndarray:
    accessor = document["accessors"][index]
    dtype = np.dtype(_COMPONENTS[int(accessor["componentType"])])
    width = _WIDTHS[str(accessor["type"])]
    count = int(accessor["count"])
    if "bufferView" not in accessor:
        return np.zeros((count, width), dtype=dtype)
    view = document["bufferViews"][int(accessor["bufferView"])]
    raw = buffers[int(view["buffer"])]
    start = int(view.get("byteOffset", 0)) + int(accessor.get("byteOffset", 0))
    stride = int(view.get("byteStride", 0)) or dtype.itemsize * width
    rows = np.ndarray((count, width), dtype=dtype, buffer=raw, offset=start, strides=(stride, dtype.itemsize))
    return np.array(rows)


def _gltf_local(node: dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T  # column-major
    x, y, z, w = (float(v) for v in node.get("rotation", (0.0, 0.0, 0.0, 1.0)))
    rotation = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    matrix = np.eye(4)
    matrix[:3, :3] = rotation @ np.diag([float(v) for v in node.get("scale", (1.0, 1.0, 1.0))])
    matrix[:3, 3] = [float(v) for v in node.get("translation", (0.0, 0.0, 0.0))]
    return matrix


def _read_gltf(path: Path) -> FileScene:
    try:
        document, buffers = _gltf_document(path)
    except (OSError, ValueError, KeyError, json.JSONDecodeError, struct.error) as ex:
        raise ValueError(f"cannot read {path.name!r} as glTF: {ex}") from ex
    raw_nodes: list[dict[str, Any]] = list(document.get("nodes", []))
    parents = [-1] * len(raw_nodes)
    for i, node in enumerate(raw_nodes):
        for child in node.get("children", []):
            parents[int(child)] = i
    joints: set[int] = set()
    for skin in document.get("skins", []):
        joints.update(int(j) for j in skin.get("joints", []))
    nodes: list[Node] = []
    for i, raw in enumerate(raw_nodes):
        kind = "bone" if i in joints else "mesh" if "mesh" in raw else "null"
        node = Node(str(raw.get("name", f"node_{i}")), kind, parents[i], _gltf_local(raw))
        if "mesh" in raw:
            positions: list[np.ndarray] = []
            triangles = 0
            mesh = document["meshes"][int(raw["mesh"])]
            targets = max((len(p.get("targets", [])) for p in mesh.get("primitives", [])), default=0)
            names = mesh.get("extras", {}).get("targetNames", []) if isinstance(mesh.get("extras"), dict) else []
            node.morph_targets = ([str(n) for n in names] if len(names) == targets
                                  else [f"target_{i}" for i in range(targets)])
            for primitive in mesh.get("primitives", []):
                if int(primitive.get("mode", 4)) != 4:
                    continue
                points = _accessor(document, buffers, int(primitive["attributes"]["POSITION"]))
                positions.append(points.astype(np.float64))
                if "indices" in primitive:
                    triangles += int(document["accessors"][int(primitive["indices"])]["count"]) // 3
                else:
                    triangles += len(points) // 3
            node.vertices = np.concatenate(positions) if positions else np.zeros((0, 3))
            node.triangles = triangles
            node.skinned = "skin" in raw
        nodes.append(node)
    animations: list[tuple[str, float, float]] = []
    for animation in document.get("animations", []):
        times = [document["accessors"][int(s["input"])] for s in animation.get("samplers", [])]
        starts = [float(t["min"][0]) for t in times if "min" in t]
        ends = [float(t["max"][0]) for t in times if "max" in t]
        animations.append((str(animation.get("name", "")), min(starts, default=0.0), max(ends, default=0.0)))
    return FileScene("GLTF", nodes, None, 100.0, None, animations)
