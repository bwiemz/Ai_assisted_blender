# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Dense meshes without edit mode. Edit mode converts the whole mesh to BMesh and back, about a
second per round trip at a few million faces; these work on arrays instead.

- ``extract_region`` copies part of a mesh into a small patch object (edit mode on it is fast);
  ``merge_region`` puts the edited patch back: values only when its topology is unchanged,
  otherwise by replacing the region's faces and welding the seam.
- ``select`` turns a wrangle-style expression over ``@P``, ``@N`` and attributes into a vertex
  mask; ``transform``, ``smooth``, ``delete`` and ``fill_attribute`` act on masked vertices.

Masks are per vertex: a numpy bool array (or anything that converts) with one value per vertex.
Positions are the mesh's own (object space) unless a function says otherwise. Meshes with shape
keys are refused where positions change (the basis would go stale).
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Callable, Sequence
from typing import Any, Literal, cast

import _agent
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Vector

from ._numbers import number, whole
from ._result import returns
from .health import report as _health_report

__all__ = (
    "SELECT_FUNCTIONS",
    "SelectError",
    "delete",
    "extract_region",
    "fill_attribute",
    "merge_region",
    "select",
    "smooth",
    "transform",
)

#: Custom property on a patch object: where it came from (see ``extract_region``).
_REGION = "agent_region"
_MAX_EXPRESSION = 10_000
_MAX_NODES = 2_000

Array = npt.NDArray[Any]

#: Functions ``select`` expressions can call (the wrangle set, minus sliders and noise).
SELECT_FUNCTIONS: dict[str, str] = {
    "sin": "sin(x)", "cos": "cos(x)", "tan": "tan(x)", "abs": "abs(x)", "floor": "floor(x)",
    "ceil": "ceil(x)", "frac": "frac(x): x - floor(x)", "sqrt": "sqrt(x): 0 below 0",
    "exp": "exp(x)", "log": "log(x, base=e): 0 at or below 0",
    "pow": "pow(a, b): 0 for a negative a and a fractional b", "min": "min(a, b)",
    "max": "max(a, b)", "clamp": "clamp(x, low, high)", "lerp": "lerp(a, b, t)",
    "fit": "fit(x, old_min, old_max, new_min, new_max): clamped to the new range",
    "smoothstep": "smoothstep(low, high, x)", "length": "length(v)", "normalize": "normalize(v)",
    "dot": "dot(a, b)", "cross": "cross(a, b)", "distance": "distance(a, b)",
    "vector": "vector(x, y, z) or vector(x)",
    "rand": "rand(seed): a random 0..1 per value of seed (use @ptnum for one per vertex)",
}


# --------------------------------------------------------------------------------------------
# Arguments


#: The most passes ``smooth`` makes.
_MOST_ITERATIONS = 10_000


def _mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    if not isinstance(cast(object, obj), bpy.types.Object) or not isinstance(obj.data, bpy.types.Mesh):
        raise TypeError(f"{getattr(obj, 'name', obj)!r} is not a mesh object")
    if obj.mode == 'EDIT':
        raise ValueError(f"{obj.name!r} is in Edit mode, whose changes live in a separate copy; "
                         "switch to Object mode first")
    return obj.data


def _mask(mesh: bpy.types.Mesh, mask: Any, *, required: bool = False) -> npt.NDArray[np.uint8] | None:
    """A per-vertex mask as contiguous uint8 (None stays None: every vertex)."""
    if mask is None:
        if required:
            raise ValueError("a mask is required")
        return None
    array = np.asarray(mask)
    if array.shape != (len(mesh.vertices),):
        raise ValueError(f"mask: expected one value per vertex ({len(mesh.vertices)}), got shape {array.shape}")
    if array.dtype.kind not in "biuf":
        raise TypeError(f"mask: expected booleans or numbers, got {array.dtype}")
    return np.ascontiguousarray(array != 0, dtype=np.uint8)


def _read(mesh: bpy.types.Mesh, name: str) -> Array:
    """A point attribute (or vertex group), as float64 of shape (n,) or (n, width)."""
    data, kind, width = _agent.dense_read(mesh, name)
    dtype = {"float": np.float32, "int": np.int32, "bool": np.uint8}[kind]
    values = np.frombuffer(data, dtype=dtype).astype(np.float64)
    return values if width == 1 else values.reshape(-1, width)


def _positions(mesh: bpy.types.Mesh) -> Array:
    return _read(mesh, "position")


# --------------------------------------------------------------------------------------------
# Selection expressions


class SelectError(ValueError):
    """An expression ``select`` cannot evaluate."""


_ATTRIBUTE = re.compile(r"(?<![\w.])([fvib]?)@([A-Za-z_]\w*)")
_MARK = "_at_"
_AXES = {"x": 0, "y": 1, "z": 2, "w": 3, "r": 0, "g": 1, "b": 2, "a": 3}


def _text(node: ast.AST) -> str:
    return ast.unparse(node).replace(_MARK, "@")


def _pair(a: Array, b: Array, node: ast.AST) -> tuple[Array, Array]:
    """Broadcast a scalar against a vector (per-vertex scalars gain an axis)."""
    if a.ndim == 2 and b.ndim == 1:
        b = b[:, None]
    elif b.ndim == 2 and a.ndim == 1:
        a = a[:, None]
    if a.ndim == 2 and b.ndim == 2 and a.shape[1] != b.shape[1]:
        raise SelectError(f"in {_text(node)!r}: vectors of {a.shape[1]} and {b.shape[1]} components")
    return a, b


def _scalar(value: Array, node: ast.AST, what: str) -> Array:
    if value.ndim == 2:
        raise SelectError(f"in {_text(node)!r}: {what} takes a number, not a vector (use .x, .y or .z)")
    return value


def _vector(value: Array, node: ast.AST, what: str, width: int | None = None) -> Array:
    if value.ndim != 2 or (width is not None and value.shape[1] != width):
        raise SelectError(f"in {_text(node)!r}: {what} takes a {width or ''}{'-' if width else ''}vector")
    return value


def _length(v: Array) -> Array:
    return np.sqrt(np.sum(v * v, axis=1))


def _rand(seed: Array) -> Array:
    """A hash of each integer seed to 0..1 (splitmix64)."""
    x = np.atleast_1d(np.floor(seed)).astype(np.int64).astype(np.uint64)
    x = x + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    return (x >> np.uint64(11)).astype(np.float64) * (1.0 / (1 << 53))


class _Evaluator:
    """Evaluates a parsed expression over every vertex at once, with numpy."""

    obj: bpy.types.Object
    mesh: bpy.types.Mesh
    count: int
    cache: dict[str, Array]

    def __init__(self, obj: bpy.types.Object, mesh: bpy.types.Mesh) -> None:
        self.obj = obj
        self.mesh = mesh
        self.count = len(mesh.vertices)
        self.cache = {}

    def attribute(self, name: str, node: ast.AST) -> Array:
        if name in self.cache:
            return self.cache[name]
        if name == "P":
            value = _positions(self.mesh)
        elif name == "N":
            value = np.frombuffer(_agent.dense_vertex_normals(self.mesh), dtype=np.float32)
            value = value.reshape(-1, 3).astype(np.float64)
        elif name in ("ptnum", "elemnum"):
            value = np.arange(self.count, dtype=np.float64)
        else:
            try:
                value = _read(self.mesh, name)
            except ValueError as ex:
                known = sorted({a.name for a in self.mesh.attributes if not a.name.startswith(".")}
                               | {g.name for g in self.obj.vertex_groups}
                               | {"P", "N", "ptnum"})
                raise SelectError(f"in {_text(node)!r}: {ex}; known: {', '.join(known)}") from None
        self.cache[name] = value
        return value

    def __call__(self, node: ast.AST) -> Array:
        if isinstance(node, ast.Expression):
            return self(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool | int | float):
                return np.asarray(float(node.value))
            raise SelectError(f"{_text(node)!r}: only numbers are allowed as constants")
        if isinstance(node, ast.Name):
            if node.id.startswith(_MARK):
                return self.attribute(node.id[len(_MARK):], node)
            raise SelectError(f"unknown name {node.id!r} (attributes start with @, like @P or @mask)")
        if isinstance(node, ast.Attribute):
            value = _vector(self(node.value), node, "a component")
            axis = _AXES.get(node.attr)
            if axis is None or axis >= value.shape[1]:
                raise SelectError(f"in {_text(node)!r}: no component {node.attr!r}")
            return value[:, axis]
        if isinstance(node, ast.Subscript):
            value = _vector(self(node.value), node, "an index")
            index = node.slice
            if not (isinstance(index, ast.Constant) and type(index.value) is int
                    and 0 <= index.value < value.shape[1]):
                raise SelectError(f"in {_text(node)!r}: the index must be 0 to {value.shape[1] - 1}")
            return value[:, index.value]
        if isinstance(node, ast.UnaryOp):
            operand = self(node.operand)
            if isinstance(node.op, ast.Not):
                return np.logical_not(_scalar(operand, node, "not") != 0)
            if isinstance(node.op, ast.USub):
                return -operand
            if isinstance(node.op, ast.UAdd):
                return operand
        if isinstance(node, ast.BoolOp):
            values = [_scalar(self(v), node, "and/or") != 0 for v in node.values]
            combine = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
            result = values[0]
            for value in values[1:]:
                result = combine(result, value)
            return result
        if isinstance(node, ast.BinOp):
            return self.binary(node)
        if isinstance(node, ast.Compare):
            return self.compare(node)
        if isinstance(node, ast.IfExp):
            test = _scalar(self(node.test), node, "a condition") != 0
            body, orelse = _pair(self(node.body), self(node.orelse), node)
            if test.ndim == 1 and (body.ndim == 2 or orelse.ndim == 2):
                test = test[:, None]
            return np.where(test, body, orelse)
        if isinstance(node, ast.Call):
            return self.call(node)
        raise SelectError(f"{_text(node)!r}: this syntax is not supported in a selection")

    def binary(self, node: ast.BinOp) -> Array:
        a, b = _pair(self(node.left), self(node.right), node)
        with np.errstate(divide="ignore", invalid="ignore"):
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                return np.where(b != 0, a / np.where(b != 0, b, 1.0), 0.0)
            if isinstance(node.op, ast.Mod):
                return np.where(b != 0, np.mod(a, np.where(b != 0, b, 1.0)), 0.0)
            if isinstance(node.op, ast.Pow):
                return np.nan_to_num(np.power(a, b), nan=0.0, posinf=0.0, neginf=0.0)
        raise SelectError(f"{_text(node)!r}: operator not supported")

    def compare(self, node: ast.Compare) -> Array:
        left = _scalar(self(node.left), node, "a comparison")
        result: Array | None = None
        for op, right_node in zip(node.ops, node.comparators, strict=True):
            right = _scalar(self(right_node), node, "a comparison")
            if isinstance(op, ast.Lt):
                value = left < right
            elif isinstance(op, ast.LtE):
                value = left <= right
            elif isinstance(op, ast.Gt):
                value = left > right
            elif isinstance(op, ast.GtE):
                value = left >= right
            elif isinstance(op, ast.Eq):
                value = left == right
            elif isinstance(op, ast.NotEq):
                value = left != right
            else:
                raise SelectError(f"{_text(node)!r}: comparison not supported")
            result = value if result is None else np.logical_and(result, value)
            left = right
        assert result is not None
        return result

    def call(self, node: ast.Call) -> Array:
        if not isinstance(node.func, ast.Name) or node.func.id not in SELECT_FUNCTIONS:
            name = node.func.id if isinstance(node.func, ast.Name) else _text(node.func)
            raise SelectError(f"unknown function {name!r}; functions: {', '.join(SELECT_FUNCTIONS)}")
        if node.keywords:
            raise SelectError(f"in {_text(node)!r}: pass arguments by position")
        name = node.func.id
        args = [self(arg) for arg in node.args]
        arity = {"log": (1, 2), "vector": (1, 3), "min": (2, 2), "max": (2, 2), "pow": (2, 2),
                 "dot": (2, 2), "cross": (2, 2), "distance": (2, 2), "clamp": (3, 3),
                 "lerp": (3, 3), "smoothstep": (3, 3), "fit": (5, 5)}.get(name, (1, 1))
        if not arity[0] <= len(args) <= arity[1] or (name == "vector" and len(args) == 2):
            raise SelectError(f"in {_text(node)!r}: {SELECT_FUNCTIONS[name]}")
        with np.errstate(divide="ignore", invalid="ignore"):
            simple: dict[str, Callable[[Array], Array]] = {
                "sin": np.sin, "cos": np.cos, "tan": np.tan, "abs": np.abs, "floor": np.floor,
                "ceil": np.ceil, "exp": np.exp,
                "frac": lambda x: x - np.floor(x),
                "sqrt": lambda x: np.sqrt(np.maximum(x, 0.0)),
            }
            if name in simple:
                return simple[name](args[0])
            if name == "log":
                x = _scalar(args[0], node, "log")
                base = (math.log(float(args[1])) if float(args[1]) > 0 else 1.0) if (
                    len(args) == 2 and args[1].ndim == 0) else None
                logs = np.log(np.where(x > 0, x, 1.0))
                if len(args) == 2:
                    logs = logs / (base if base is not None else np.log(np.where(args[1] > 0, args[1], math.e)))
                return np.where(x > 0, logs, 0.0)
            if name == "pow":
                a, b = _pair(args[0], args[1], node)
                return np.nan_to_num(np.power(a, b), nan=0.0, posinf=0.0, neginf=0.0)
            if name in ("min", "max"):
                a, b = _pair(args[0], args[1], node)
                return np.minimum(a, b) if name == "min" else np.maximum(a, b)
            if name == "clamp":
                x, low = _pair(args[0], args[1], node)
                x, high = _pair(x, args[2], node)
                return np.minimum(np.maximum(x, low), high)
            if name == "lerp":
                a, b = _pair(args[0], args[1], node)
                diff, t = _pair(b - a, _scalar(args[2], node, "lerp's t"), node)
                return a + diff * t
            if name == "fit":
                x, old_min, old_max, new_min, new_max = (_scalar(a, node, "fit") for a in args)
                span = np.where(old_max != old_min, old_max - old_min, 1.0)
                t = np.clip((x - old_min) / span, 0.0, 1.0)
                return new_min + (new_max - new_min) * t
            if name == "smoothstep":
                low, high, x = (_scalar(a, node, "smoothstep") for a in args)
                span = np.where(high != low, high - low, 1.0)
                t = np.clip((x - low) / span, 0.0, 1.0)
                return t * t * (3.0 - 2.0 * t)
            if name == "length":
                return _length(_vector(args[0], node, "length"))
            if name == "normalize":
                v = _vector(args[0], node, "normalize")
                lengths = _length(v)[:, None]
                return np.where(lengths > 0, v / np.where(lengths > 0, lengths, 1.0), 0.0)
            if name == "dot":
                a, b = _pair(_vector(args[0], node, "dot"), _vector(args[1], node, "dot"), node)
                return np.sum(a * b, axis=1)
            if name == "cross":
                a = _vector(args[0], node, "cross", 3)
                b = _vector(args[1], node, "cross", 3)
                return np.cross(a, b)
            if name == "distance":
                a, b = _pair(_vector(args[0], node, "distance"), _vector(args[1], node, "distance"), node)
                return _length(a - b)
            if name == "vector":
                parts = [_scalar(a, node, "vector") for a in (args * 3 if len(args) == 1 else args)]
                size = max((p.shape[0] for p in parts if p.ndim == 1), default=1)
                return np.stack([np.broadcast_to(p, (size,)) for p in parts], axis=1).astype(np.float64)
            # rand
            return _rand(_scalar(args[0], node, "rand"))


def select(obj: bpy.types.Object, *, where: str) -> npt.NDArray[np.bool_]:
    """
    Vertices where an expression holds, as a bool array (one per vertex).

    The expression uses a wrangle's syntax, read-only: ``@P`` (position, object space), ``@N``
    (normal), ``@ptnum`` (index), ``@name`` for any attribute or vertex group (others than
    point attributes are averaged onto the vertices), components ``.x .y .z .w`` (or
    ``.r .g .b .a``) and ``[i]``, ``+ - * / % **``, comparisons (chained too), ``and or not``,
    ``a if c else b`` and the ``SELECT_FUNCTIONS``. It is parsed, never run. A number counts
    as true when it is not 0. Examples::

        @P.z > 1.2 and @N.z > 0.7
        distance(@P, vector(0, 0, 1.6)) < 0.15
        @head > 0.5 or rand(@ptnum) < 0.1

    :raises SelectError: (a ValueError) for an expression that does not parse or evaluate.
    """
    mesh = _mesh_of(obj)
    if not isinstance(cast(object, where), str):
        raise TypeError(f"where must be a str, got {type(where).__name__}")
    if len(where) > _MAX_EXPRESSION:
        raise SelectError(f"the expression is longer than {_MAX_EXPRESSION} characters")
    code = _ATTRIBUTE.sub(lambda m: f"{_MARK}{m.group(2)}", where.strip())
    if "@" in code:
        raise SelectError("'@' must start an attribute name, like @P or @mask")
    try:
        tree = ast.parse(code, mode="eval")
    except SyntaxError as ex:
        raise SelectError(f"syntax error at column {ex.offset or 0}: {ex.msg}") from None
    except (ValueError, RecursionError) as ex:  # a null character; nesting too deep to parse
        raise SelectError(f"the expression cannot be parsed: {type(ex).__name__}: {ex}") from None
    if sum(1 for _ in ast.walk(tree)) > _MAX_NODES:
        raise SelectError(f"the expression has more than {_MAX_NODES} parts")
    try:
        result = np.asarray(_Evaluator(obj, mesh)(tree))
    except SelectError:
        raise
    except (ValueError, ArithmeticError, RecursionError) as ex:  # a huge literal, nesting too deep
        raise SelectError(f"the expression cannot be evaluated: {type(ex).__name__}: {ex}") from None
    if result.ndim == 2:
        raise SelectError("the expression gives a vector; compare a component, like @P.z > 0")
    return np.broadcast_to(result != 0, (len(mesh.vertices),)).copy()


# --------------------------------------------------------------------------------------------
# Regions


def _region_mask(obj: bpy.types.Object, mesh: bpy.types.Mesh, *, vertex_group: str | None,
                 sphere: tuple[Any, float] | None, box: tuple[Any, Any] | None) -> npt.NDArray[np.uint8]:
    if vertex_group is not None:
        if vertex_group not in obj.vertex_groups:
            raise ValueError(f"{obj.name!r} has no vertex group {vertex_group!r}")
        return np.ascontiguousarray(_read(mesh, vertex_group) > 0.0, dtype=np.uint8)
    matrix = np.array(obj.matrix_world, dtype=np.float64)
    local = _positions(mesh)
    world = local @ matrix[:3, :3].T + matrix[:3, 3]
    if sphere is not None:
        center, radius = sphere
        c = np.asarray(Vector(center), dtype=np.float64)
        inside = np.sum((world - c) ** 2, axis=1) <= float(radius) ** 2
    else:
        assert box is not None
        low = np.asarray(Vector(box[0]), dtype=np.float64)
        high = np.asarray(Vector(box[1]), dtype=np.float64)
        inside = np.all((world >= np.minimum(low, high)) & (world <= np.maximum(low, high)), axis=1)
    return np.ascontiguousarray(inside, dtype=np.uint8)


def extract_region(
    obj: bpy.types.Object,
    *,
    faces: Sequence[int] | Array | None = None,
    mask: Any = None,
    vertex_group: str | None = None,
    sphere: tuple[Sequence[float], float] | None = None,
    box: tuple[Sequence[float], Sequence[float]] | None = None,
    name: str | None = None,
) -> bpy.types.Object:
    """
    Copy a region of a mesh object into a new patch object, to edit (in edit mode, quickly) and
    put back with ``merge_region``. Give exactly one of:

    :param faces: Face indices.
    :param mask: A per-vertex mask (e.g. from ``select``).
    :param vertex_group: Vertices with weight above 0.
    :param sphere: ``(center, radius)`` in world space.
    :param box: ``(corner, opposite corner)`` of a world-axis-aligned box.

    With a mask, group, sphere or box the region is the faces whose vertices are all inside. The
    patch has the source's world matrix, materials, attributes, UVs and vertex groups, plus
    ``agent_src_vert``, ``agent_src_check`` and ``agent_src_face`` (keep those).

    :param name: The patch's name (default: ``<source>_patch``).
    :return: The patch object, linked to the source's first collection.
    """
    mesh = _mesh_of(obj)
    given = [x is not None for x in (faces, mask, vertex_group, sphere, box)]
    if sum(given) != 1:
        raise ValueError("give exactly one of faces, mask, vertex_group, sphere or box")
    if name is not None and not isinstance(cast(object, name), str):
        raise TypeError(f"name must be a str, got {type(name).__name__}")
    face_array: npt.NDArray[np.int32] | None = None
    vert_mask: npt.NDArray[np.uint8] | None = None
    if faces is not None:
        array = np.asarray(faces)
        if array.ndim != 1 or (array.size and array.dtype.kind not in "iu"):
            raise TypeError("faces: expected a flat sequence of face indices")
        if array.size and (int(array.min()) < 0 or int(array.max()) >= len(mesh.polygons)):
            raise ValueError(f"faces: index out of range (0 to {len(mesh.polygons) - 1})")
        face_array = np.ascontiguousarray(array, dtype=np.int32)
    elif mask is not None:
        vert_mask = _mask(mesh, mask)
    else:
        vert_mask = _region_mask(obj, mesh, vertex_group=vertex_group, sphere=sphere, box=box)

    patch_mesh = bpy.data.meshes.new(name or f"{obj.name}_patch")
    try:
        info = _agent.dense_extract(mesh, patch_mesh, faces=face_array, vert_mask=vert_mask)
    except BaseException:
        bpy.data.meshes.remove(patch_mesh)
        raise
    for material in mesh.materials:
        patch_mesh.materials.append(material)
    patch = bpy.data.objects.new(patch_mesh.name, patch_mesh)
    collections = obj.users_collection
    (collections[0] if collections else bpy.context.scene.collection).objects.link(patch)
    patch.matrix_world = obj.matrix_world.copy()
    patch[_REGION] = {
        "source": obj,
        "mesh": mesh,
        "faces": np.frombuffer(info["faces"], dtype=np.int32).tolist(),
        "hash": f"{info['region_hash']:016x}",
    }
    return patch


def _region_of(patch: bpy.types.Object) -> tuple[bpy.types.Object, npt.NDArray[np.int32], int]:
    region = patch.get(_REGION)
    if region is None or not hasattr(region, "keys") or not {"source", "mesh", "faces", "hash"} <= set(region.keys()):
        raise ValueError(f"{patch.name!r} is not a patch made by extract_region (or was merged already)")
    source = region["source"]
    if not isinstance(source, bpy.types.Object) or source.name not in bpy.data.objects:
        raise ValueError(f"the source of patch {patch.name!r} no longer exists")
    if source.data != region["mesh"]:
        raise ValueError(f"{source.name!r} uses another mesh than when {patch.name!r} was extracted")
    faces = np.asarray(region["faces"].to_list(), dtype=np.int32)
    return source, faces, int(region["hash"], 16)


def _leave_edit_mode(obj: bpy.types.Object) -> None:
    """Take ``obj`` out of edit mode (the active object is kept)."""
    view_layer = bpy.context.view_layer
    active = view_layer.objects.active
    view_layer.objects.active = obj
    try:
        with bpy.context.temp_override(active_object=obj, object=obj, edit_object=obj):
            _ = bpy.ops.object.mode_set(mode='OBJECT')
    finally:
        if active is not None and active != obj:
            view_layer.objects.active = active


@returns("mode", "faces_removed", "faces_added", "verts_welded", "edges_spliced", "verts_spliced",
          "edges_unmatched", optional=("health",),
          nested={"health": ("boundary_edges", "non_manifold_edges", "loose_verts", "degenerate_faces")})
def merge_region(patch: bpy.types.Object, *, delete_patch: bool = True) -> dict[str, Any]:
    """
    Put a patch from ``extract_region`` back into its source.

    If the patch's topology is unchanged, its positions, attributes, UVs and weights are written
    over the region. Otherwise the region's faces are replaced by the patch's, patch vertices
    traced to the region's border are welded to it, and border vertices added between them (a
    subdivided border edge) are spliced into the neighboring faces, so the seam stays closed;
    then the result is checked with ``agent.health``. A result of ``sculpt.DENSE_FACES`` faces or
    more is left in the spatial order sculpt mode builds its tree from fastest, as ``make_dense``
    and ``sculpt.remesh`` leave theirs; this renumbers its vertices and faces.

    The patch may be in edit mode (its edits are read). Vertex groups and materials the patch
    added are added to the source. If the merge is refused (the source changed since the
    extraction, say), the source is left as it was and the patch can be merged later.

    :param delete_patch: Remove the patch object (and its mesh) afterwards; otherwise it is kept
        but can't be merged again.
    :return: ``{"mode": "values" | "replace", "faces_removed", "faces_added", "verts_welded",
        "edges_spliced", "verts_spliced", "edges_unmatched" (seam edges left open), "health"
        (replace only: boundary_edges, non_manifold_edges, loose_verts, degenerate_faces)}``.
    """
    if not isinstance(cast(object, patch), bpy.types.Object) or not isinstance(patch.data, bpy.types.Mesh):
        raise TypeError(f"{getattr(patch, 'name', patch)!r} is not a mesh object")
    if not isinstance(cast(object, delete_patch), bool):
        raise TypeError("delete_patch must be a bool")
    # Read when called, since callers (and tests) may change ``sculpt.DENSE_FACES``.
    from .sculpt import DENSE_FACES

    source, faces, region_hash = _region_of(patch)
    mesh = _mesh_of(source)
    if patch.mode == 'EDIT':
        patch.update_from_editmode()
    patch_mesh = patch.data

    # The groups and slots the merge needs are added first and taken away again if it is refused.
    added_groups = [source.vertex_groups.new(name=group.name) for group in patch.vertex_groups
                    if group.name not in source.vertex_groups]
    slots = list(mesh.materials)
    added_slots = 0
    material_map: list[int] = []
    for material in patch_mesh.materials:
        if material not in slots:
            mesh.materials.append(material)
            slots.append(material)
            added_slots += 1
        material_map.append(slots.index(material))
    try:
        result: dict[str, Any] = _agent.dense_merge(
            mesh, patch_mesh, faces, region_hash,
            material_map=np.asarray(material_map, dtype=np.int32) if material_map else None,
            spatial_order=len(mesh.polygons) - len(faces) + len(patch_mesh.polygons) >= DENSE_FACES)
    except BaseException:
        for _ in range(added_slots):
            _ = mesh.materials.pop()
        for group in reversed(added_groups):
            source.vertex_groups.remove(group)
        raise
    # Merged: the patch's record goes now, so nothing below can leave it pointing at a stale region.
    del patch[_REGION]
    if result["mode"] == "replace":
        report = _health_report(source, evaluated=False, check_uv=False, self_intersections=False)
        result["health"] = {key: report[key] for key in
                            ("boundary_edges", "non_manifold_edges", "loose_verts", "degenerate_faces")}
    if delete_patch:
        if patch.mode == 'EDIT':
            _leave_edit_mode(patch)
        bpy.data.objects.remove(patch)
        if patch_mesh.users == 0:
            bpy.data.meshes.remove(patch_mesh)
    return result


# --------------------------------------------------------------------------------------------
# Bulk operations


def transform(obj: bpy.types.Object, mask: Any, matrix: Matrix | Sequence[Sequence[float]], *,
              space: str = "LOCAL") -> int:
    """
    Transform the masked vertices (None: all) by a 4x4 matrix.

    :param space: ``"LOCAL"`` (the matrix acts on the mesh's coordinates) or ``"WORLD"`` (it acts
        in world space; the object's transform is accounted for).
    :return: The number of vertices moved.
    """
    mesh = _mesh_of(obj)
    m = matrix.copy() if isinstance(matrix, Matrix) else Matrix(matrix)
    if len(m) != 4 or any(len(row) != 4 for row in m):
        raise ValueError("matrix must be 4x4")
    if space == "WORLD":
        world = obj.matrix_world
        if abs(world.determinant()) < 1e-18:
            raise ValueError(f"{obj.name!r} has zero scale on some axis")
        m = world.inverted() @ m @ world
    elif space != "LOCAL":
        raise ValueError(f"space must be 'LOCAL' or 'WORLD', got {space!r}")
    return _agent.dense_transform(mesh, _mask(mesh, mask), m)


def smooth(obj: bpy.types.Object, mask: Any, iterations: int = 1, factor: float = 0.5) -> int:
    """
    Laplacian smoothing of the masked vertices (None: all), in parallel: each moves ``factor``
    (0 to 1) of the way to the mean of its neighbors, ``iterations`` times (0 to 10,000).
    Unmasked vertices stay put.

    :return: The number of vertices smoothed.
    """
    mesh = _mesh_of(obj)
    count = whole(iterations, "iterations", low=0, high=_MOST_ITERATIONS)
    share = number(factor, "factor", low=0.0, high=1.0)
    return _agent.dense_smooth(mesh, _mask(mesh, mask), iterations=count, factor=share)


@returns("verts", "edges", "faces")
def delete(obj: bpy.types.Object, mask: Any) -> dict[str, int]:
    """
    Delete the masked vertices, with the edges and faces that use them.

    :return: ``{"verts", "edges", "faces"}``: how many of each were removed.
    """
    mesh = _mesh_of(obj)
    return _agent.dense_delete(mesh, _mask(mesh, mask, required=True))


_Domain = Literal["POINT", "EDGE", "FACE", "CORNER"]
_Type = Literal["FLOAT", "INT", "INT8", "BOOLEAN", "FLOAT2", "INT32_2D", "INT16_2D", "FLOAT_VECTOR",
                "FLOAT_COLOR", "BYTE_COLOR", "QUATERNION"]
_DOMAINS: dict[str, _Domain] = {"POINT": "POINT", "EDGE": "EDGE", "FACE": "FACE", "CORNER": "CORNER"}
_TYPES: dict[str, _Type] = {
    "FLOAT": "FLOAT", "INT": "INT", "INT8": "INT8", "BOOLEAN": "BOOLEAN", "FLOAT2": "FLOAT2",
    "INT32_2D": "INT32_2D", "INT16_2D": "INT16_2D", "FLOAT_VECTOR": "FLOAT_VECTOR",
    "FLOAT_COLOR": "FLOAT_COLOR", "BYTE_COLOR": "BYTE_COLOR", "QUATERNION": "QUATERNION",
}
_TYPES_BY_WIDTH: dict[int, _Type] = {1: "FLOAT", 2: "FLOAT2", 3: "FLOAT_VECTOR", 4: "FLOAT_COLOR"}


def fill_attribute(obj: bpy.types.Object, name: str, mask: Any, value: float | Sequence[float], *,
                   domain: str = "POINT", type: str | None = None) -> int:
    """
    Set an attribute (or vertex group) to ``value`` where the mask is set (None: everywhere).
    On an edge, face or corner attribute an element counts as masked when all its vertices are.

    A missing attribute is created first, on ``domain`` with ``type`` (a ``bpy`` attribute type;
    by default FLOAT, FLOAT2, FLOAT_VECTOR or FLOAT_COLOR for 1 to 4 numbers).

    :return: The number of elements set.
    """
    mesh = _mesh_of(obj)
    if not isinstance(cast(object, name), str) or not name:
        raise TypeError("name must be a non-empty str")
    if name not in mesh.attributes and name not in obj.vertex_groups:
        if domain not in _DOMAINS:
            raise ValueError(f"domain must be one of {', '.join(_DOMAINS)}, got {domain!r}")
        if type is not None and type not in _TYPES:
            raise ValueError(f"type must be one of {', '.join(_TYPES)}, got {type!r}")
        width = 1 if isinstance(value, int | float) else len(value)
        attribute_type = _TYPES[type] if type is not None else _TYPES_BY_WIDTH.get(width)
        if attribute_type is None:
            raise ValueError(f"value: expected 1 to 4 numbers, got {width}")
        _ = mesh.attributes.new(name, attribute_type, _DOMAINS[domain])
    return _agent.dense_fill(mesh, name, _mask(mesh, mask), value)
