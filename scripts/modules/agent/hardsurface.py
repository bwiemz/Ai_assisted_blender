# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Mid-poly hard surface, as 3ds Max's Chamfer and Weighted Normals modifiers make it: chamfer the
hard edges with a few segments, then turn each vertex normal toward the largest faces around it,
so flat faces shade flat and the chamfers shade round, with no support loops and no baked normal
map.

- ``chamfer`` adds a Bevel modifier below the weighted normals. Its width is in world units.
- ``weighted_normals`` keeps one Weighted Normal modifier above every chamfer.
- ``mid_poly`` does both, then measures the result.
- ``shading_report`` measures how far each face's corner normals turn from the face's own normal.

The bevel marks the faces it reshapes but keeps (the flats) as strong in
``__mod_weightednormals_faceweight``, its chamfer faces as medium and its corner patches as weak.
The weighted normals let only the strongest faces at a vertex set its normal, and the shading
report reads the same marks to tell the flats from the rest.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from ._numbers import finite, shown
from ._result import returns
from .modstack import edit as _stack_edit
from .modstack import remove as _stack_remove

__all__ = ("CORNERS", "EDGES", "MODES", "chamfer", "mid_poly", "shading_report", "weighted_normals")

#: The edges ``chamfer`` takes, besides a ``agent.modstack`` selection spec.
EDGES = ("ANGLE", "SHARP", "SEAM")
#: How chamfers meet at a corner: a rounded patch of quads, or a flat cut.
CORNERS = ("PATCH", "CUTOFF")
#: How ``weighted_normals`` weights each face.
MODES = ("FACE_AREA", "CORNER_ANGLE", "FACE_AREA_WITH_ANGLE")
#: The edge attributes holding marked sharp edges and seams; the bevel reads them as weights.
_MARKED = {"SHARP": "sharp_edge", "SEAM": "uv_seam"}
_STRENGTH = "__mod_weightednormals_faceweight"
_STRONG = 16384  # FACE_STRENGTH_STRONG, as the bevel writes it
#: A chamfer from a selection spec has a TAG edit "<name>.edges", tagging "chamfer.<name>", and
#: agent.modstack's names hold 40 characters.
_MAX_NAME = 32


def _mesh_object(obj: object) -> bpy.types.Object:
    if not isinstance(obj, bpy.types.Object) or obj.type != 'MESH':
        raise TypeError(f"obj must be a mesh object, not {obj!r}")
    if obj.mode == 'EDIT':
        raise ValueError(f"{obj.name!r} is in edit mode: leave it first (modifiers read the mesh as it is saved)")
    return obj


def _number(what: str, value: object, ok: Callable[[float], bool], rule: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not finite(value) or not ok(value):
        raise ValueError(f"{what} must be {rule}, not {shown(value)}")
    return float(value)


def _whole(what: str, value: object, low: int, high: int) -> int:
    return int(_number(what, value, lambda v: v == int(v) and low <= v <= high, f"a whole number from {low} to {high}"))


def _flag(what: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{what} must be true or false, not {value!r}")
    return value


def _choice(what: str, value: object, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{what} must be one of {', '.join(choices)}, not {value!r}")
    return value


def _move_to(obj: bpy.types.Object, modifier: bpy.types.Modifier, index: int) -> None:
    if list(obj.modifiers).index(modifier) != index:
        with bpy.context.temp_override(object=obj, active_object=obj):
            _ = bpy.ops.object.modifier_move_to_index(modifier=modifier.name, index=index)


@contextmanager
def _upto(obj: bpy.types.Object, top: int) -> Generator[None]:
    """Only the modifiers up to index ``top`` (inclusive) on in the viewport; as they were afterwards."""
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
    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


def _attribute(mesh: bpy.types.Mesh, name: str) -> bpy.types.Attribute | None:
    # Not attributes.get(): fake-bpy-module types it as returning only the default.
    return next((a for a in mesh.attributes if a.name == name), None)


def _face_sizes(mesh: bpy.types.Mesh) -> npt.NDArray[np.int32]:
    sizes = np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", sizes)
    return sizes


def _vectors(collection: Any, size: int) -> npt.NDArray[np.float64]:
    out = np.zeros(size * 3)
    collection.foreach_get("vector", out)
    return out.reshape(-1, 3)


def _edge_faces(mesh: bpy.types.Mesh) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """For each edge, how many faces use it, and the first two of them (-1 where there are fewer)."""
    corner_edges = np.zeros(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("edge_index", corner_edges)
    corner_faces = np.repeat(np.arange(len(mesh.polygons)), _face_sizes(mesh))
    counts = np.bincount(corner_edges, minlength=len(mesh.edges))
    pairs = np.full((len(mesh.edges), 2), -1, dtype=np.int64)
    order = np.argsort(corner_edges, kind="stable")
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    has = counts > 0
    pairs[has, 0] = corner_faces[order[starts[has]]]
    two = counts > 1
    pairs[two, 1] = corner_faces[order[starts[two] + 1]]
    return counts, pairs


def _chamfered_edges(mesh: bpy.types.Mesh, modifier: bpy.types.BevelModifier) -> int:
    """How many edges of ``mesh`` the bevel takes, by its own rules (MOD_bevel.cc)."""
    counts, pairs = _edge_faces(mesh)
    manifold = counts == 2
    if modifier.limit_method == 'ANGLE':
        normals = _vectors(mesh.polygon_normals, len(mesh.polygons))
        a, b = normals[pairs[manifold, 0]], normals[pairs[manifold, 1]]
        threshold = math.cos(modifier.angle_limit + 0.000000175)
        return int(((a * b).sum(axis=1) < threshold).sum())
    attribute = _attribute(mesh, modifier.edge_weight)
    if attribute is None or attribute.domain != 'EDGE':
        return 0
    if isinstance(attribute, bpy.types.BoolAttribute):
        weights = np.zeros(len(mesh.edges), dtype=bool)
        attribute.data.foreach_get("value", weights)
    elif isinstance(attribute, (bpy.types.FloatAttribute, bpy.types.IntAttribute)):
        weights = np.zeros(len(mesh.edges), dtype=np.float64)
        attribute.data.foreach_get("value", weights)
    else:
        return 0
    return int((manifold & (weights != 0)).sum())


def _world_scale(obj: bpy.types.Object) -> float:
    """The object's scale in the world, which must be the same along every axis."""
    matrix = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world
    m = np.array(matrix.to_3x3(), dtype=np.float64)
    gram = m.T @ m
    squared = float(np.trace(gram)) / 3.0
    lengths = tuple(round(float(v), 4) for v in np.sqrt(np.diag(gram)))
    if squared <= 1e-12 or not np.allclose(gram, squared * np.eye(3), rtol=0.0, atol=1e-4 * squared):
        raise ValueError(f"{obj.name!r} has a scale of {lengths} in the world, not the same along every axis: a "
                         "chamfer's width could not be one length in world units; apply its scale first")
    return math.sqrt(squared)


def _new_name(obj: bpy.types.Object) -> str:
    k = 1
    while obj.modifiers.get(f"Chamfer{k}") is not None or obj.modifiers.get(f"AgentEdit.TAG.Chamfer{k}.edges"):
        k += 1
    return f"Chamfer{k}"


@returns("name", "edges", "faces_added", "quads", "tris", "ngons", optional=("warning",))
def chamfer(obj: bpy.types.Object, *, edges: str | Mapping[str, Any] = "ANGLE", angle: float = 30.0,
            width: float = 0.02, segments: int = 2, profile: float = 0.5, corners: str = "PATCH",
            clamp: bool = True, name: str | None = None) -> dict[str, Any]:
    """
    Chamfer edges with a Bevel modifier, placed below the weighted normals (if any).

    :param edges: Which edges: "ANGLE" (where faces meet at more than ``angle`` degrees), "SHARP"
        (marked sharp, like smoothing-group borders in Max), "SEAM" (marked seams), or an
        ``agent.modstack`` selection spec, which a TAG edit "<name>.edges" just below stores as the
        bevel's edge weight. Marked edges are read live: marking more later chamfers them too.
    :param width: How far the new edges sit from the old, along each face, in world units. The
        object's world scale must be uniform. It is converted now: scaling the object afterwards
        scales the chamfer with it.
    :param segments: Faces across each chamfer.
    :param profile: Its shape: 0.5 round, toward 1 square, toward 0 hollow.
    :param corners: "PATCH" rounds the corners where three or more chamfers meet into quads;
        "CUTOFF" cuts them flat.
    :param clamp: Keep chamfers from overlapping where edges are short.
    :param name: The modifier's name (default "Chamfer<n>"), at most 32 characters, without ':'.
    :return: {"name", "edges" (how many edges it chamfers), "faces_added", "quads", "tris", "ngons"
        (the faces of the mesh it outputs), "warning" when it chamfers no edge}.
    """
    obj = _mesh_object(obj)
    spec: Mapping[str, Any] | None = None
    if isinstance(edges, Mapping):
        spec = edges
    else:
        edges = _choice("edges", edges, EDGES + ("a selection spec",))
    angle = _number("angle", angle, lambda v: 0.0 < v < 180.0, "a number of degrees between 0 and 180")
    width = _number("width", width, lambda v: v > 0.0, "a number of metres above 0")
    segments = _whole("segments", segments, 1, 1000)
    profile = _number("profile", profile, lambda v: 0.0 <= v <= 1.0, "a number from 0 to 1")
    corners = _choice("corners", corners, CORNERS)
    clamp = _flag("clamp", clamp)
    if name is None:
        name = _new_name(obj)
    elif not isinstance(name, str) or not name or ":" in name or len(name) > _MAX_NAME:  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"name must be a name (no ':', at most {_MAX_NAME} characters), not {name!r}")
    elif obj.modifiers.get(name) is not None:
        raise ValueError(f"{obj.name!r} already has a modifier {name!r}")
    local_width = width / _world_scale(obj)

    weighted = [i for i, m in enumerate(obj.modifiers) if m.type == 'WEIGHTED_NORMAL']
    index = weighted[0] if weighted else len(obj.modifiers)
    tagged = None
    if spec is not None:
        tagged = _stack_edit(obj, "TAG", select=spec, name=f"{name}.edges", index=index, tag=f"chamfer.{name}",
                             domain="EDGE", type="FLOAT")["name"]
        index += 1
    modifier = None
    try:
        modifier = cast(bpy.types.BevelModifier, obj.modifiers.new(name, 'BEVEL'))
        modifier.affect = 'EDGES'
        modifier.offset_type = 'OFFSET'
        modifier.width = local_width
        modifier.segments = segments
        modifier.profile = profile
        modifier.use_clamp_overlap = clamp
        modifier.harden_normals = False
        modifier.face_strength_mode = 'FSTR_AFFECTED'
        if corners == "PATCH":
            modifier.vmesh_method = 'ADJ'
            modifier.miter_outer = 'MITER_ARC'
        else:
            modifier.vmesh_method = 'CUTOFF'
        if spec is None and edges == "ANGLE":
            modifier.limit_method = 'ANGLE'
            modifier.angle_limit = math.radians(angle)
        else:
            modifier.limit_method = 'WEIGHT'
            modifier.edge_weight = f"agent_tag:chamfer.{name}" if spec is not None else _MARKED[cast(str, edges)]
        _move_to(obj, modifier, index)
        with _upto(obj, index - 1):
            before = _evaluated(obj)
            faces_before, chamfered = len(before.polygons), _chamfered_edges(before, modifier)
        with _upto(obj, index):
            sizes = _face_sizes(_evaluated(obj))
    except Exception:
        if modifier is not None:
            obj.modifiers.remove(modifier)
        if tagged is not None:
            _stack_remove(obj, tagged)
        raise
    report: dict[str, Any] = {"name": name, "edges": chamfered, "faces_added": len(sizes) - faces_before,
                              "quads": int((sizes == 4).sum()), "tris": int((sizes == 3).sum()),
                              "ngons": int((sizes > 4).sum())}
    if chamfered == 0:
        which = json.dumps(spec) if spec is not None else f"{edges} {angle:g}°" if edges == "ANGLE" else edges
        report["warning"] = f"{obj.name!r}: chamfer {name!r}'s edges ({which}) pick nothing on the mesh it gets"
    return report


def weighted_normals(obj: bpy.types.Object, *, mode: str = "FACE_AREA", weight: int = 50, threshold: float = 0.01,
                     keep_sharp: bool = True, face_influence: bool = True, name: str | None = None) -> str:
    """
    Keep one Weighted Normal modifier above every chamfer: add it at the top of the stack, or
    update the one there is (moving it above any chamfer below it). The mesh is shaded smooth (its
    marked sharp edges stay), since flat-shaded faces ignore custom normals.

    :param mode: One of ``MODES``: weight by face area, corner angle, or both.
    :param weight: 1 to 100: 50 weights faces evenly; higher favours the largest more.
    :param threshold: Weights closer than this count as equal.
    :param keep_sharp: Keep marked sharp edges sharp.
    :param face_influence: Use the face strengths chamfers mark, so flats set their normals.
    :param name: The modifier's name (default "WeightedNormals", or the existing one's).
    :return: The modifier's name.
    """
    obj = _mesh_object(obj)
    mode = _choice("mode", mode, MODES)
    weight = _whole("weight", weight, 1, 100)
    threshold = _number("threshold", threshold, lambda v: 0.0 <= v <= 10.0, "a number from 0 to 10")
    keep_sharp = _flag("keep_sharp", keep_sharp)
    face_influence = _flag("face_influence", face_influence)
    existing = next((m for m in obj.modifiers if m.type == 'WEIGHTED_NORMAL'), None)
    if name is not None:
        if not isinstance(name, str) or not name:  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
            raise ValueError(f"name must be a name, not {name!r}")
        other = obj.modifiers.get(name)
        if other is not None and other != existing:
            raise ValueError(f"{obj.name!r} already has a modifier {name!r}")
    if existing is None:
        modifier = cast(bpy.types.WeightedNormalModifier, obj.modifiers.new(name or "WeightedNormals", 'WEIGHTED_NORMAL'))
        index = len(obj.modifiers) - 1
    else:
        modifier = cast(bpy.types.WeightedNormalModifier, existing)
        if name is not None:
            modifier.name = name
        bevels = [i for i, m in enumerate(obj.modifiers) if m.type == 'BEVEL']
        index = max([list(obj.modifiers).index(modifier), *bevels])
    modifier.mode = cast(Any, mode)
    modifier.weight = weight
    modifier.thresh = threshold
    modifier.keep_sharp = keep_sharp
    modifier.use_face_influence = face_influence
    _move_to(obj, modifier, index)
    mesh = cast(bpy.types.Mesh, obj.data)
    flat = _attribute(mesh, "sharp_face")
    if flat is not None:
        mesh.attributes.remove(flat)
        mesh.update()
    return modifier.name


def _deviation(mesh: bpy.types.Mesh) -> npt.NDArray[np.float64]:
    """Per face, the largest angle in degrees between one of its corner normals and its face normal."""
    sizes = _face_sizes(mesh)
    if not len(sizes):
        return np.zeros(0)
    corners = _vectors(mesh.corner_normals, len(mesh.loops))
    faces = _vectors(mesh.polygon_normals, len(mesh.polygons))
    own = np.repeat(faces, sizes, axis=0)
    # atan2 of the cross and dot products: arccos of a dot loses precision near 0 degrees.
    angles = np.degrees(np.arctan2(np.linalg.norm(np.cross(corners, own), axis=1), (corners * own).sum(axis=1)))
    starts = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_start", starts)
    order = np.argsort(starts)  # reduceat needs the corner runs in order
    out = np.empty(len(sizes))
    out[order] = np.maximum.reduceat(angles, starts[order])
    return out


def _stats(values: npt.NDArray[np.float64]) -> dict[str, Any]:
    if not len(values):
        return {"count": 0, "p50_deg": None, "p95_deg": None, "max_deg": None}
    return {"count": len(values), "p50_deg": round(float(np.percentile(values, 50)), 4),
            "p95_deg": round(float(np.percentile(values, 95)), 4), "max_deg": round(float(values.max()), 4)}


@returns("flat", "chamfer", "faces_over_2deg", "triangles",
          nested={"flat": ("count", "p50_deg", "p95_deg", "max_deg"),
                  "chamfer": ("count", "p50_deg", "p95_deg", "max_deg")})
def shading_report(obj: bpy.types.Object, *, triangulate: bool = False) -> dict[str, Any]:
    """
    How flat the flats shade, on the evaluated mesh: per face, the largest angle between its
    corner normals and its face normal.

    The flats are the faces the chamfers marked strong: the faces they reshaped and kept. With no
    chamfer every face counts. The rest, under "chamfer", are the chamfer faces, their corner
    patches, and faces no chamfer touches (which smooth shading rounds by design).

    :param triangulate: Measure after a Triangulate modifier that keeps custom normals, as an
        engine will see the mesh (added for the measurement, then removed).
    :return: {"flat": {"count", "p50_deg", "p95_deg", "max_deg"}, "chamfer": {...} (None for
        degrees when there are no such faces), "faces_over_2deg" (flats whose shading turns more
        than 2 degrees: visible as smudges), "triangles" (the triangles the mesh renders as)}.
    """
    obj = _mesh_object(obj)
    triangulate = _flag("triangulate", triangulate)
    temporary = None
    try:
        if triangulate:
            temporary = cast(bpy.types.TriangulateModifier, obj.modifiers.new("AgentShading.triangulate", 'TRIANGULATE'))
            temporary.keep_custom_normals = True
        mesh = _evaluated(obj)
        deviation = _deviation(mesh)
        triangles = int((_face_sizes(mesh) - 2).sum())
        strength = _attribute(mesh, _STRENGTH)
        if isinstance(strength, bpy.types.IntAttribute) and strength.domain == 'FACE':
            values = np.zeros(len(mesh.polygons), dtype=np.int32)
            strength.data.foreach_get("value", values)
            flat = values == _STRONG
        else:
            flat = np.ones(len(mesh.polygons), dtype=bool)
    finally:
        if temporary is not None:
            obj.modifiers.remove(temporary)
    return {"flat": _stats(deviation[flat]), "chamfer": _stats(deviation[~flat]),
            "faces_over_2deg": int((deviation[flat] > 2.0).sum()), "triangles": triangles}


@returns("chamfer", "weighted_normals", "shading",
          nested={"chamfer": ("name", "edges", "faces_added", "quads", "tris", "ngons", "warning?"),
                  "shading": ("flat", "chamfer", "faces_over_2deg", "triangles"),
                  "shading.flat": ("count", "p50_deg", "p95_deg", "max_deg"),
                  "shading.chamfer": ("count", "p50_deg", "p95_deg", "max_deg")})
def mid_poly(obj: bpy.types.Object, **chamfer_args: Any) -> dict[str, Any]:
    """
    Chamfer (``chamfer``'s arguments), weight the normals (defaults), and measure the shading.

    :return: {"chamfer": chamfer's report, "weighted_normals": the modifier's name,
        "shading": shading_report's}.
    """
    made = chamfer(obj, **chamfer_args)
    return {"chamfer": made, "weighted_normals": weighted_normals(obj), "shading": shading_report(obj)}
