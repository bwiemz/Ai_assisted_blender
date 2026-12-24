# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Deliberate defects, for the defect benchmark (``tools/agent/bench_defects.py``): each breaks one
part of an asset the way generated assets go wrong, so each gate's catch rate can be measured.

- ``lumpy``: the part's vertices pushed along their normals by value noise, ``0.6 %`` of the
  part's size (times ``strength``) high and ``4 %`` of it across;
- ``melted_edges``: ``8 x strength`` smoothing passes (rounded) over the vertices within 2 edge
  rings of the part's edges sharper than 40 degrees, whose sharp and crease marks are cleared;
- ``proportion_drift``: the part scaled by ``1 + 0.2 x strength`` about its centroid;
- ``inconsistent_back``: the back half of the part (past the median of its depth, +Y: an asset
  faces -Y) flattened by ``50 % x strength`` towards that median plane, and its faces' base
  colour turned 120 degrees of hue;
- ``plastic``: the part's materials given roughness 0.05 and specular 1.0, with their base colour
  texture and ILM map (the toon shader's breakup) unlinked.

Only the part's own vertices move (those no face of another part uses), and a material change
goes on copies of the part's materials, given to its faces: every other face stays exactly as it
was. On a mesh with shape keys the basis is broken and every key moves with it, keeping what each
key adds. A part's size is the largest side of its bounding box in the mesh's own space.
:func:`pick_threshold` picks a learned gate's threshold from good and broken scores.
"""

from __future__ import annotations

__all__ = (
    "DEFECTS",
    "inject",
    "pick_threshold",
)

import colorsys
import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from ._numbers import number, shown, whole
from ._result import returns
from .checkpoint import transaction
from .parts import faces_of
from .schema import suggest

#: The defects :func:`inject` makes.
DEFECTS: tuple[str, ...] = ("lumpy", "melted_edges", "proportion_drift", "inconsistent_back", "plastic")
#: The highest ``strength``: twice the table's.
MAX_STRENGTH = 2.0
_LUMP_HEIGHT = 0.006
_LUMP_WIDTH = 0.04
_SHARP_DEGREES = 40.0
_RINGS = 2
_MELT_PASSES = 8
_DRIFT = 0.2
_FLATTEN = 0.5
_HUE_TURN = 1.0 / 3.0
_PLASTIC = {"Roughness": 0.05, "Specular IOR Level": 1.0}
_ILM_DEFAULT = (0.0, 0.5, 0.0, 1.0)  # the toon shader's ILM without a map: no breakup

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]


@dataclass
class _Part:
    """A mesh's arrays for one part: positions, normals, which vertices it may move."""

    mesh: bpy.types.Mesh
    faces: Ints
    co: Floats  # every vertex, mesh space (the basis shape key's, when the mesh has keys)
    written: Floats  # ``co`` as last written to the mesh
    normals: Floats  # every vertex's
    corner_verts: Ints
    corner_faces: Ints
    edges: Ints  # (E, 2)
    in_part: Bools  # per face
    verts: Bools  # vertices of the part's faces
    movable: Bools  # vertices only the part's faces use

    @property
    def size(self) -> float:
        points = self.co[self.verts]
        return float((points.max(axis=0) - points.min(axis=0)).max())


def _ints(collection: Any, prop: str, count: int, width: int = 1) -> Ints:
    found = np.zeros(count * width, dtype=np.int32)
    collection.foreach_get(prop, found)
    return found.astype(np.int64).reshape(-1, width) if width > 1 else found.astype(np.int64)


def _part(mesh: bpy.types.Mesh, faces: Ints) -> _Part:
    co = np.zeros(len(mesh.vertices) * 3, dtype=np.float32)
    keys = mesh.shape_keys
    # A mesh with shape keys is drawn from them: its basis is what the defect breaks.
    (keys.reference_key.data if keys is not None else mesh.vertices).foreach_get("co", co)
    normals = np.zeros(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertex_normals.foreach_get("vector", normals)
    corner_verts = _ints(mesh.loops, "vertex_index", len(mesh.loops))
    totals = _ints(mesh.polygons, "loop_total", len(mesh.polygons))
    corner_faces = np.repeat(np.arange(len(mesh.polygons), dtype=np.int64), totals)
    in_part = np.zeros(len(mesh.polygons), dtype=np.bool_)
    in_part[faces] = True
    verts = np.zeros(len(mesh.vertices), dtype=np.bool_)
    verts[corner_verts[in_part[corner_faces]]] = True
    others = np.zeros(len(mesh.vertices), dtype=np.bool_)
    others[corner_verts[~in_part[corner_faces]]] = True
    start = co.reshape(-1, 3).astype(np.float64)
    return _Part(mesh, faces, start, start.copy(), normals.reshape(-1, 3).astype(np.float64), corner_verts,
                 corner_faces, _ints(mesh.edges, "vertices", len(mesh.edges), 2), in_part, verts, verts & ~others)


def _write(part: _Part) -> None:
    """
    Move the mesh's vertices, and every shape key, by how far ``part.co`` moved since the last
    write: what each key adds to the basis is kept.
    """
    moved = part.co - part.written
    keys = part.mesh.shape_keys
    for data in [*(block.data for block in (keys.key_blocks if keys is not None else ())), part.mesh.vertices]:
        co = np.zeros(len(part.mesh.vertices) * 3, dtype=np.float32)
        data.foreach_get("co", co)
        data.foreach_set("co", (co.reshape(-1, 3) + moved).astype(np.float32).ravel())
    part.written = part.co.copy()
    part.mesh.update()


def _need_movable(part: _Part, what: str) -> None:
    if not part.movable.any():
        raise ValueError(f"{what}: every vertex of the part is shared with another part's faces, so none may move")


# -- Geometry ---------------------------------------------------------------------------------------------------


def _mix(values: npt.NDArray[np.uint64]) -> npt.NDArray[np.uint64]:
    """A 64-bit hash finaliser (MurmurHash3's), wrapping as unsigned integers do."""
    values = values ^ (values >> np.uint64(33))
    values = values * np.uint64(0xFF51AFD7ED558CCD)
    values = values ^ (values >> np.uint64(33))
    values = values * np.uint64(0xC4CEB9FE1A85EC53)
    return values ^ (values >> np.uint64(33))


def _lattice(cells: Ints, seed: int) -> Floats:
    """A value from -1 to 1 for each integer lattice point, fixed by ``seed``."""
    keys = cells.astype(np.uint64)  # negative coordinates wrap: still distinct
    mixed = _mix(keys[:, 0] * np.uint64(73856093) ^ _mix(keys[:, 1] * np.uint64(19349663)
                                                           ^ _mix(keys[:, 2] * np.uint64(83492791)
                                                                  ^ np.uint64(seed + 1))))
    return (mixed >> np.uint64(11)).astype(np.float64) / float(1 << 53) * 2.0 - 1.0


def _value_noise(points: Floats, seed: int) -> Floats:
    """Value noise at ``points`` (lattice units): smoothstep-weighted lattice values, -1 to 1."""
    cell = np.floor(points)
    frac = points - cell
    smooth = frac * frac * (3.0 - 2.0 * frac)
    total = np.zeros(len(points))
    for corner in itertools.product((0, 1), repeat=3):
        weight = np.prod([smooth[:, axis] if side else 1.0 - smooth[:, axis] for axis, side in enumerate(corner)],
                         axis=0)
        total += weight * _lattice((cell + np.asarray(corner)).astype(np.int64), seed)
    return total


def _lumpy(obj: bpy.types.Object, part: _Part, strength: float, seed: int) -> dict[str, Any]:
    _ = obj
    _need_movable(part, "lumpy")
    height = _LUMP_HEIGHT * part.size * strength
    width = _LUMP_WIDTH * part.size
    moving = np.flatnonzero(part.movable)
    part.co[moving] += height * _value_noise(part.co[moving] / width, seed)[:, None] * part.normals[moving]
    _write(part)
    return {"height": height, "width": width, "vertices": len(moving)}


def _sharp_edges(part: _Part) -> Ints:
    """The edges of the part's faces between two faces bent more than 40 degrees apart."""
    mesh = part.mesh
    corner_edges = _ints(mesh.loops, "edge_index", len(mesh.loops))
    face_normals = np.zeros(len(mesh.polygons) * 3, dtype=np.float32)
    mesh.polygons.foreach_get("normal", face_normals)
    normal = face_normals.reshape(-1, 3).astype(np.float64)
    order = np.argsort(corner_edges, kind="stable")
    edges, faces = corner_edges[order], part.corner_faces[order]
    starts = np.flatnonzero(np.r_[True, edges[1:] != edges[:-1]])
    counts = np.diff(np.r_[starts, len(edges)])
    two = starts[counts == 2]
    first, second = faces[two], faces[two + 1]
    bent = np.einsum("ij,ij->i", normal[first], normal[second]) < math.cos(math.radians(_SHARP_DEGREES))
    ours = part.in_part[first] | part.in_part[second]
    return edges[two][bent & ours]


def _melted_edges(obj: bpy.types.Object, part: _Part, strength: float, seed: int) -> dict[str, Any]:
    _ = obj, seed
    sharp = _sharp_edges(part)
    if not len(sharp):
        raise ValueError(f"melted_edges: the part has no edge sharper than {_SHARP_DEGREES:g} degrees: nothing to melt")
    near = np.zeros(len(part.co), dtype=np.bool_)
    near[part.edges[sharp].ravel()] = True
    for _ring in range(_RINGS):
        near[part.edges[near[part.edges].any(axis=1)].ravel()] = True
    moving = np.flatnonzero(near & part.movable)
    if not len(moving):
        raise ValueError("melted_edges: every vertex near the part's sharp edges is shared with another part's faces")
    passes = max(1, round(_MELT_PASSES * strength))
    count = np.bincount(part.edges.ravel(), minlength=len(part.co)).astype(np.float64)
    for _pass in range(passes):
        total = np.zeros_like(part.co)
        np.add.at(total, part.edges[:, 0], part.co[part.edges[:, 1]])
        np.add.at(total, part.edges[:, 1], part.co[part.edges[:, 0]])
        mean = total[moving] / np.maximum(count[moving], 1.0)[:, None]
        part.co[moving] += 0.5 * (mean - part.co[moving])
    _write(part)
    mesh = part.mesh
    for name, cleared in (("sharp_edge", False), ("crease_edge", 0.0)):
        attribute = mesh.attributes.get(name)
        if attribute is not None and attribute.domain == 'EDGE':
            for edge in sharp:
                attribute.data[int(edge)].value = cleared
    mesh.update()
    return {"passes": passes, "edges": len(sharp), "vertices": len(moving)}


def _proportion_drift(obj: bpy.types.Object, part: _Part, strength: float, seed: int) -> dict[str, Any]:
    _ = obj, seed
    _need_movable(part, "proportion_drift")
    scale = 1.0 + _DRIFT * strength
    centre = part.co[part.verts].mean(axis=0)
    moving = np.flatnonzero(part.movable)
    part.co[moving] = centre + (part.co[moving] - centre) * scale
    _write(part)
    return {"scale": round(scale, 12), "centre": [float(v) for v in centre], "vertices": len(moving)}


def _inconsistent_back(obj: bpy.types.Object, part: _Part, strength: float, seed: int) -> dict[str, Any]:
    _ = seed
    _need_movable(part, "inconsistent_back")
    median = float(np.median(part.co[part.verts, 1]))
    factor = 1.0 - _FLATTEN * strength
    # The back faces are picked before flattening: at full strength the back lies on the median.
    centres = np.zeros((len(part.mesh.polygons), 3))
    np.add.at(centres, part.corner_faces, part.co[part.corner_verts])
    centres /= np.bincount(part.corner_faces, minlength=len(part.mesh.polygons))[:, None]
    back = part.faces[centres[part.faces, 1] > median]
    moving = np.flatnonzero(part.movable & (part.co[:, 1] > median))
    part.co[moving, 1] = median + (part.co[moving, 1] - median) * factor
    _write(part)
    copies = _own_materials(obj, back, "back", _turn_hue)
    return {"median": median, "flatten": round(1.0 - factor, 12), "vertices": len(moving), "back_faces": len(back),
            "hue": 120.0, "materials": copies}


def _plastic(obj: bpy.types.Object, part: _Part, strength: float, seed: int) -> dict[str, Any]:
    _ = strength, seed
    return {**_PLASTIC, "materials": _own_materials(obj, part.faces, "plastic", _make_plastic)}


# -- Materials --------------------------------------------------------------------------------------------------


def _own_materials(obj: bpy.types.Object, faces: Ints, suffix: str,
                   change: Callable[[bpy.types.Material], None]) -> list[str]:
    """
    Give ``faces`` changed copies of their materials (a new one where a face has none), in new
    slots; other faces keep theirs. Returns the copies' names.
    """
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    if not len(faces):
        return []
    index = _ints(mesh.polygons, "material_index", len(mesh.polygons))
    if not len(mesh.materials):
        mesh.materials.append(None)  # slot 0 stays empty, as every face had it
    made: dict[int, int] = {}
    names: list[str] = []
    for old in np.unique(index[faces]):
        source = mesh.materials[int(old)] if int(old) < len(mesh.materials) else None
        copy = cast(bpy.types.Material, source.copy() if source is not None
                    else bpy.data.materials.new(f"{obj.name}_{suffix}"))
        if source is None:
            copy.use_nodes = True
        else:
            copy.name = f"{source.name}_{suffix}"
        change(copy)
        mesh.materials.append(copy)
        made[int(old)] = len(mesh.materials) - 1
        names.append(copy.name)
    for face in faces:
        index[face] = made[int(index[face])]
    mesh.polygons.foreach_set("material_index", index.astype(np.int32))
    mesh.update()
    return names


def _inputs(material: bpy.types.Material, name: str) -> list[bpy.types.NodeSocket]:
    """Every node input called ``name`` in the material's tree, Principled BSDF's first."""
    tree = material.node_tree
    if tree is None:
        return []
    nodes = sorted(tree.nodes, key=lambda node: node.type != 'BSDF_PRINCIPLED')
    return [socket for node in nodes if (socket := node.inputs.get(name)) is not None]


def _unlink(material: bpy.types.Material, socket: bpy.types.NodeSocket) -> None:
    tree = material.node_tree
    assert tree is not None
    for link in list(socket.links or ()):
        tree.links.remove(link)


def _rotated(color: Sequence[float]) -> tuple[float, float, float]:
    hue, saturation, value = colorsys.rgb_to_hsv(*color[:3])
    return colorsys.hsv_to_rgb((hue + _HUE_TURN) % 1.0, saturation, value)


def _turn_hue(material: bpy.types.Material) -> None:
    """Turn the base colour 120 degrees of hue: a Hue/Saturation node after a linked colour."""
    sockets = _inputs(material, "Base Color")
    tree = material.node_tree
    if not sockets or tree is None:
        held = cast(Sequence[float], cast(object, material.diffuse_color))
        cast(Any, material).diffuse_color = (*_rotated(held), held[3])
        return
    socket = sockets[0]
    if socket.is_linked:
        source = cast(bpy.types.NodeSocket, cast(Any, socket.links)[0].from_socket)
        turn = tree.nodes.new("ShaderNodeHueSaturation")
        cast(Any, turn.inputs["Hue"]).default_value = 0.5 + _HUE_TURN  # 0.5 leaves the hue alone
        _ = tree.links.new(source, turn.inputs["Color"])
        _ = tree.links.new(turn.outputs["Color"], socket)
    else:
        held = cast(Sequence[float], cast(Any, socket).default_value)
        cast(Any, socket).default_value = (*_rotated(held), held[3])


def _make_plastic(material: bpy.types.Material) -> None:
    """Roughness 0.05, specular 1.0, and no base colour texture or ILM breakup."""
    for name, value in _PLASTIC.items():
        for socket in _inputs(material, name):
            _unlink(material, socket)
            cast(Any, socket).default_value = value
    for socket in _inputs(material, "Base Color"):
        _unlink(material, socket)
    for socket in _inputs(material, "ILM"):
        _unlink(material, socket)
        cast(Any, socket).default_value = _ILM_DEFAULT
    for socket in _inputs(material, "Ramp ID"):
        _unlink(material, socket)
    material.roughness = _PLASTIC["Roughness"]
    material.specular_intensity = _PLASTIC["Specular IOR Level"]


_MAKERS: dict[str, Callable[[bpy.types.Object, _Part, float, int], dict[str, Any]]] = {
    "lumpy": _lumpy,
    "melted_edges": _melted_edges,
    "proportion_drift": _proportion_drift,
    "inconsistent_back": _inconsistent_back,
    "plastic": _plastic,
}


@returns("defect", "part", "faces", "params")
def inject(obj: bpy.types.Object, defect: str, *, part: str | None = None, strength: float = 1.0,
           seed: int = 0) -> dict[str, Any]:
    """
    Break ``part`` of ``obj`` (module notes), in place, as one transaction: if it fails, the file
    is as it was.

    :param obj: A mesh object.
    :param defect: One of :data:`DEFECTS`.
    :param part: A part of ``obj`` (``agent.parts``); None: the whole mesh.
    :param strength: How strongly, over 0 up to :data:`MAX_STRENGTH` (1: the table's amounts).
    :param seed: The noise's seed (``lumpy``); the others are the same for every seed.
    :return: ``defect``, ``part``, ``faces`` (the part's face count) and ``params`` (``strength``,
        ``seed`` and what the defect did).
    :raises TypeError: For ``obj`` that is not a mesh object, or ``defect`` that is not a name.
    :raises ValueError: For an unknown defect or part, ``strength`` or ``seed`` out of range, or a
        part the defect cannot change (no sharp edge to melt, no vertex of its own to move).
    """
    if not isinstance(cast(object, obj), bpy.types.Object) or not isinstance(obj.data, bpy.types.Mesh):
        raise TypeError(f"obj must be a mesh object, not {shown(obj)}")
    if not isinstance(cast(object, defect), str):
        raise TypeError(f"defect must be a defect's name, not {shown(defect)}; defects: {', '.join(DEFECTS)}")
    if defect not in DEFECTS:
        raise ValueError(f"unknown defect {defect!r}{suggest(defect, DEFECTS)}; defects: {', '.join(DEFECTS)}")
    amount = number(strength, "strength", low=0.0, above=True, high=MAX_STRENGTH)
    seeded = whole(seed, "seed", low=0)
    mesh = obj.data
    faces = np.arange(len(mesh.polygons), dtype=np.int64) if part is None else faces_of(obj, part)
    if not len(faces):
        raise ValueError(f"part {part!r} has no faces" if part is not None else f"obj {obj.name!r} has no faces")
    found = _part(mesh, faces)
    if defect == "melted_edges" and not len(_sharp_edges(found)):  # refused before the transaction
        raise ValueError(f"melted_edges: the part has no edge sharper than {_SHARP_DEGREES:g} degrees: nothing to melt")
    if defect != "plastic":
        _need_movable(found, defect)
    with transaction():
        done = _MAKERS[defect](obj, found, amount, seeded)
    return {"defect": defect, "part": part, "faces": len(faces),
            "params": {"strength": amount, "seed": seeded, **done}}


@returns("threshold", "catch_rate", "false_reject", "n_good", "n_bad")
def pick_threshold(good: Sequence[float], bad: Sequence[float], *, worst: str,
                   max_false_reject: float = 0.05) -> dict[str, Any] | None:
    """
    A learned gate's threshold from the scores of good assets and broken copies: the one that
    flags the most broken copies while flagging at most ``max_false_reject`` of the good ones
    (ties: the fewest good flagged, then the most lenient). A score is flagged past the threshold
    on its ``worst`` side.

    :param worst: ``max`` (higher is worse: flagged above) or ``min`` (flagged below).
    :return: ``threshold``, ``catch_rate``, ``false_reject``, ``n_good`` and ``n_bad``; None
        without both good and broken scores.
    :raises ValueError: For a bad ``worst`` or ``max_false_reject``, or a score that is not finite.
    """
    if worst not in ("max", "min"):
        raise ValueError(f"worst must be 'max' or 'min', not {shown(worst)}")
    most = number(max_false_reject, "max_false_reject", low=0.0, high=1.0)
    sign = 1.0 if worst == "max" else -1.0
    goods = np.asarray([number(v, "good") for v in good], dtype=np.float64) * sign
    bads = np.asarray([number(v, "bad") for v in bad], dtype=np.float64) * sign
    if not len(goods) or not len(bads):
        return None
    values = np.unique(np.concatenate([goods, bads]))
    candidates = np.r_[values[0] - 1.0, (values[:-1] + values[1:]) / 2.0, values[-1]]
    best: tuple[float, float, float] | None = None  # (catch, -false, threshold)
    for limit in candidates:
        false = float((goods > limit).mean())
        if false > most:
            continue
        key = (float((bads > limit).mean()), -false, float(limit))
        if best is None or key > best:
            best = key
    if best is None:
        return None
    return {"threshold": sign * best[2], "catch_rate": best[0], "false_reject": -best[1] + 0.0,
            "n_good": len(goods), "n_bad": len(bads)}
