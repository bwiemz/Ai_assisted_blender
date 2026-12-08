# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Part ids: named regions of a mesh (``hair_bangs``, ``pauldron_L``, ``trim_gold``) that gates,
critics and polish operators address, and that survive joins, LODs, HLOD proxies and remeshes.

A mesh keeps its parts three ways, always in step:

- the integer face attribute ``agent_part`` (:data:`PART_ATTRIBUTE`): each face's part id, 0
  for a face in no part;
- the table ``mesh["agent_parts"]`` (:data:`TABLE_PROPERTY`): ``{"<id>": {"name", "kind"}}``;
- a vertex group ``part:<name>`` (:data:`GROUP_PREFIX`) per part, weight 1 on its faces'
  vertices, for modifiers and masks (a vertex on a border is in both parts' groups).

Every writer here (:func:`stamp`, :func:`assign`, :func:`rename`, :func:`merge`, :func:`join`,
:func:`transfer`, :func:`carry`) keeps the three in step and drops a part left with no faces. An
attribute holding an id the table does not name is an error (ValueError naming ``agent_part``),
never guessed at. Blender's own copies (a bmesh copy into a new mesh, ``new_from_object``, a
join, a Boolean) keep the attribute but not the table: code that copies faces into another
mesh names them with :func:`carry`. The generators (shapes, kit pieces, buildings, roads,
bridges, rails, rocks, water, terrain, foliage, vehicles, decals, hair, garments and their
details, eyes, the head template) stamp their parts as they build.
"""

from __future__ import annotations

__all__ = (
    "AUTO_SOURCES",
    "GROUP_PREFIX",
    "NAME_PATTERN",
    "PART_ATTRIBUTE",
    "TABLE_PROPERTY",
    "assign",
    "auto",
    "carry",
    "check_name",
    "faces_of",
    "has_parts",
    "join",
    "labels",
    "mask",
    "merge",
    "names",
    "rename",
    "stamp",
    "summary",
    "transfer",
)

import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

if TYPE_CHECKING:
    from ._seams import Graph

from ._numbers import number, shown, whole
from ._result import returns

#: The integer face attribute holding each face's part id (0: no part).
PART_ATTRIBUTE = "agent_part"
#: The mesh's custom property naming each id: ``{"<id>": {"name", "kind"}}``.
TABLE_PROPERTY = "agent_parts"
#: Each part's vertex group is this followed by its name.
GROUP_PREFIX = "part:"
#: A part's name: lower case, digits and ``_``, with an optional ``_L`` or ``_R`` side.
NAME_PATTERN = r"^[a-z][a-z0-9_]*(_[LR])?$"
_NAME = re.compile(NAME_PATTERN)
#: The longest part name: its vertex group, ``part:`` and the name, holds at most 63 bytes.
LONGEST_NAME = 63 - len(GROUP_PREFIX)
_DOMAINS = ("FACE", "POINT")

Ints = npt.NDArray[np.int64]
Table = dict[int, tuple[str, str]]  # id -> (name, kind); kind "" for none


def check_name(value: object, arg: str = "part") -> str:
    """``value`` as a part name (:data:`NAME_PATTERN`), else a TypeError or ValueError naming ``arg``."""
    if not isinstance(value, str):
        raise TypeError(f"{arg} must be a part name (a string), not {shown(value)}")
    if _NAME.fullmatch(value) is None:
        raise ValueError(f"{arg} must be a part name: lower-case letters, digits and _, starting with a letter, "
                         f"with an optional _L or _R side (hair_bangs, pauldron_L), not {value!r}")
    if len(value) > LONGEST_NAME:
        raise ValueError(f"{arg} must be at most {LONGEST_NAME} characters (its vertex group, {GROUP_PREFIX}<name>, "
                         f"holds 63), not {len(value)}: {value[:24]!r}...")
    return value


def _kind(value: object) -> str:
    if value is None:
        return ""
    if not isinstance(value, str) or not value:
        raise TypeError(f"kind must be a non-empty string or None, not {shown(value)}")
    return value


def _mesh(obj: object, arg: str = "obj") -> bpy.types.Mesh:
    if not isinstance(obj, bpy.types.Object) or not isinstance(obj.data, bpy.types.Mesh):
        raise TypeError(f"{arg} must be a mesh object, not {getattr(obj, 'name', None) or type(obj).__name__!r}")
    if obj.mode == 'EDIT':
        raise ValueError(f"{arg}: {obj.name!r} is in Edit mode, whose changes live in a separate copy; switch "
                         "to Object mode")
    return obj.data


def _attribute(mesh: bpy.types.Mesh, name: str = PART_ATTRIBUTE) -> bpy.types.Attribute | None:
    return next((a for a in mesh.attributes if a.name == name), None)


def _ids(mesh: bpy.types.Mesh) -> Ints:
    """Each face's part id; zeros when the mesh has no parts."""
    ids = np.zeros(len(mesh.polygons), dtype=np.int32)
    attribute = _attribute(mesh)
    if attribute is None:
        return ids.astype(np.int64)
    if not isinstance(attribute, bpy.types.IntAttribute) or attribute.domain != 'FACE':
        raise ValueError(f"{PART_ATTRIBUTE} on {mesh.name!r} must be an integer face attribute, not "
                         f"{attribute.data_type} on {attribute.domain}")
    attribute.data.foreach_get("value", ids)
    return ids.astype(np.int64)


def _table(mesh: bpy.types.Mesh) -> Table:
    raw: object = mesh.get(TABLE_PROPERTY)
    if raw is None or _attribute(mesh) is None:  # a remesh drops the attribute and keeps the table: no parts
        return {}
    entries = cast(Any, raw).to_dict() if hasattr(raw, "to_dict") else raw
    if not isinstance(entries, Mapping):
        raise TypeError(f"{TABLE_PROPERTY} on {mesh.name!r} must map part ids to {{name, kind}}, not {shown(raw)}")
    table: Table = {}
    for key, entry in cast(Mapping[object, object], entries).items():
        name = cast(Mapping[str, object], entry).get("name") if isinstance(entry, Mapping) else None
        kind = cast(Mapping[str, object], entry).get("kind", "") if isinstance(entry, Mapping) else None
        if not isinstance(key, str) or not key.isdigit() or int(key) < 1 or not isinstance(name, str) \
                or not isinstance(kind, str):
            raise ValueError(f"{TABLE_PROPERTY} on {mesh.name!r} has a bad entry {key!r}: {shown(entry)}")
        table[int(key)] = (name, kind)
    return table


def _read(mesh: bpy.types.Mesh) -> tuple[Ints, Table]:
    """The ids and the table, checked against each other."""
    ids, table = _ids(mesh), _table(mesh)
    unnamed = sorted(set(np.unique(ids).tolist()) - set(table) - {0})
    if unnamed:
        raise ValueError(f"{PART_ATTRIBUTE} on {mesh.name!r} holds part ids {unnamed} that {TABLE_PROPERTY} does "
                         f"not name: the table and the attribute disagree")
    return ids, table


def _ranges(mesh: bpy.types.Mesh) -> tuple[Ints, Ints]:
    """Each face's first corner and corner count."""
    starts = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_start", starts)
    totals = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_total", totals)
    return starts, totals


def _corners(mesh: bpy.types.Mesh) -> tuple[Ints, Ints]:
    """Each corner's vertex, and each corner's face."""
    verts = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", verts)
    _starts, totals = _ranges(mesh)
    faces = np.repeat(np.arange(len(totals), dtype=np.int64), totals)  # a mesh's faces own its corners in order
    return verts.astype(np.int64), faces


def _write(obj: bpy.types.Object, mesh: bpy.types.Mesh, ids: Ints, table: Table) -> Table:
    """Store ``ids`` and the parts of ``table`` they use, and sync the vertex groups."""
    used = set(np.unique(ids).tolist()) - {0}
    kept = {pid: table[pid] for pid in sorted(used)}
    attribute = _attribute(mesh)
    if attribute is not None and (not isinstance(attribute, bpy.types.IntAttribute) or attribute.domain != 'FACE'):
        mesh.attributes.remove(attribute)
        attribute = None
    if attribute is None:
        attribute = mesh.attributes.new(PART_ATTRIBUTE, 'INT', 'FACE')
    assert isinstance(attribute, bpy.types.IntAttribute)
    attribute.data.foreach_set("value", ids.astype(np.int32))
    mesh[TABLE_PROPERTY] = {str(pid): {"name": name, "kind": kind} for pid, (name, kind) in kept.items()}
    # Every part's group made anew: emptying a group takes a list of every vertex, per part.
    for group in [g for g in obj.vertex_groups if g.name.startswith(GROUP_PREFIX)]:
        obj.vertex_groups.remove(group)
    for pid, members in _part_vertices(mesh, ids, kept).items():
        obj.vertex_groups.new(name=GROUP_PREFIX + kept[pid][0]).add(members.tolist(), 1.0, 'REPLACE')
    mesh.update()
    return kept


def _by_part(mesh: bpy.types.Mesh, ids: Ints) -> tuple[Ints, Ints]:
    """The corners' vertices, ordered by their faces' part ids, and those ids in that order."""
    corner_verts, corner_faces = _corners(mesh)
    corner_ids = ids[corner_faces]
    order = np.argsort(corner_ids, kind="stable")
    return corner_verts[order], corner_ids[order]


def _part_vertices(mesh: bpy.types.Mesh, ids: Ints, table: Table) -> dict[int, Ints]:
    """The vertices of each part of ``table``'s faces (one sort of the corners, not a pass per part)."""
    verts, sorted_ids = _by_part(mesh, ids)
    found: dict[int, Ints] = {}
    for pid in table:
        low, high = np.searchsorted(sorted_ids, (pid, pid + 1))
        found[pid] = np.unique(verts[low:high])
    return found


def _faces(value: object, count: int) -> Ints:
    """Face indices from a list of indices or a mask of every face."""
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, (Sequence, np.ndarray)):
        raise TypeError(f"faces must be a list of face indices or a mask of every face, not {shown(value)}")
    array = np.asarray(value)
    if array.dtype == np.bool_:
        if array.shape != (count,):
            raise ValueError(f"faces: a mask needs one value per face ({count}), not {array.shape}")
        return np.flatnonzero(array).astype(np.int64)
    if array.ndim != 1 or (array.size and not np.issubdtype(array.dtype, np.integer)):
        raise TypeError(f"faces must be a list of face indices, not {shown(value)}")
    indices = array.astype(np.int64)
    if indices.size and (indices.min() < 0 or indices.max() >= count):
        raise ValueError(f"faces: indices must be 0 to {count - 1}, not {int(indices.min())} to {int(indices.max())}")
    return np.unique(indices)


def _id_of(table: Table, name: str, obj: bpy.types.Object) -> int:
    for pid, (each, _) in table.items():
        if each == name:
            return pid
    known = ", ".join(sorted(n for n, _ in table.values())) or "none"
    raise ValueError(f"part {name!r} is not on {obj.name!r}; its parts: {known}")


def _next_id(table: Table) -> int:
    return max(table, default=0) + 1


def stamp(obj: bpy.types.Object, name: str, faces: Sequence[int] | npt.NDArray[Any] | None = None, *,
          kind: str | None = None) -> int:
    """
    Make ``faces`` of mesh object ``obj`` part ``name`` (taking them from any other part), or
    every face with ``faces=None``. The part keeps its id if it exists; a part left with no
    faces is dropped.

    :param name: The part's name (:data:`NAME_PATTERN`: ``hair_bangs``, ``pauldron_L``).
    :param faces: Face indices, a mask of every face, or None for every face.
    :param kind: What the part is (``cap``, ``trim``, …); None keeps an existing part's kind.
    :return: The part's id.
    :raises ValueError: For a bad name (naming ``part``), no faces, or indices out of range.
    """
    mesh = _mesh(obj)
    label = check_name(name)
    sort = None if kind is None else _kind(kind)
    count = len(mesh.polygons)
    chosen = np.arange(count, dtype=np.int64) if faces is None else _faces(faces, count)
    if chosen.size == 0:
        raise ValueError(f"faces: part {label!r} needs at least one face")
    # Every face anew: ids copied in without their table (see carry) are overwritten, not read.
    ids, table = (np.zeros(count, dtype=np.int64), _table(mesh)) if faces is None else _read(mesh)
    pid = next((p for p, (n, _) in table.items() if n == label), _next_id(table))
    old_kind = table.get(pid, ("", ""))[1]
    ids[chosen] = pid
    table[pid] = (label, old_kind if sort is None else sort)
    _ = _write(obj, mesh, ids, table)
    return pid


@returns(dynamic=True)
def assign(obj: bpy.types.Object, labels: Sequence[str | None]) -> dict[str, int]:
    """
    Set every face's part at once, replacing the parts ``obj`` had: ``labels`` holds one part
    name (or None: no part) per face, in face order.

    :return: Each part name's id.
    """
    mesh = _mesh(obj)
    if isinstance(labels, (str, bytes)) or not isinstance(cast(object, labels), Sequence):  # MCP callers send any JSON type
        raise TypeError(f"labels must be a list of part names (or None), one per face, not {shown(labels)}")
    if len(labels) != len(mesh.polygons):
        raise ValueError(f"labels: one per face ({len(mesh.polygons)}), not {len(labels)}")
    numbers: dict[str, int] = {}
    ids = np.zeros(len(labels), dtype=np.int64)
    for face, label in enumerate(labels):
        if label is None:
            continue
        pid = numbers.get(label) if isinstance(cast(object, label), str) else None  # once per name: MCP sends any type
        if pid is None:
            pid = numbers[check_name(label, "labels")] = len(numbers) + 1
        ids[face] = pid
    _ = _write(obj, mesh, ids, {i: (n, "") for n, i in numbers.items()})
    return numbers


def labels(obj: bpy.types.Object, *, mesh: bpy.types.Mesh | None = None, strict: bool = True) -> list[str | None]:
    """
    Each face's part name (None: no part), in face order: of mesh object ``obj``, or of ``mesh``,
    a copy of ``obj``'s mesh with its modifiers applied (whose ids ``obj``'s table names).

    :param strict: Whether an id the table does not name is an error (True) or no part (False):
        modifiers that bring in another mesh's faces, such as a Boolean, bring that mesh's ids.
    :raises ValueError: With ``strict``, when the table does not name every id the ``agent_part``
        attribute holds.
    """
    own = _mesh(obj)
    if mesh is not None and not isinstance(cast(object, mesh), bpy.types.Mesh):  # MCP callers send any JSON type
        raise TypeError(f"mesh must be a mesh or None, not {shown(mesh)}")
    if not isinstance(cast(object, strict), bool):  # MCP callers send any JSON type
        raise TypeError(f"strict must be True or False, not {shown(strict)}")
    table = _table(own)
    ids = _ids(own if mesh is None else mesh)
    unnamed = sorted(set(np.unique(ids).tolist()) - set(table) - {0})
    if unnamed and strict:
        raise ValueError(f"{PART_ATTRIBUTE} holds part ids {unnamed} that {obj.name!r}'s {TABLE_PROPERTY} does not "
                         f"name: the table and the attribute disagree")
    return [table[pid][0] if pid in table else None for pid in ids.tolist()]


@returns(dynamic=True)
def names(obj: bpy.types.Object) -> dict[int, str]:
    """
    Each part id's name, as mesh object ``obj``'s table holds it, without checking the faces
    against it: it reads in Edit mode, and after a plain join whose ids the table does not all
    name. Empty when ``obj`` has no parts.

    :raises TypeError: When ``obj`` is not a mesh object, or the table is not a mapping.
    :raises ValueError: For a table entry that is not ``{name, kind}`` under a part id.
    """
    if not isinstance(cast(object, obj), bpy.types.Object) or obj.type != 'MESH':  # MCP callers send any JSON type
        raise TypeError(f"obj must be a mesh object, not {getattr(obj, 'name', None) or type(obj).__name__!r}")
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    return {pid: name for pid, (name, _kind) in sorted(_table(mesh).items())}


def has_parts(obj: bpy.types.Object) -> bool:
    """Whether mesh object ``obj`` has any part."""
    mesh = _mesh(obj)
    return bool(_table(mesh)) or _attribute(mesh) is not None


def _world(obj: bpy.types.Object, mesh: bpy.types.Mesh) -> npt.NDArray[np.float64]:
    co = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    m = np.array(obj.matrix_world, dtype=np.float64)
    return co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]


def _face_areas(mesh: bpy.types.Mesh, world: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    mesh.calc_loop_triangles()
    tris = np.zeros(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tris)
    owner = np.zeros(len(mesh.loop_triangles), dtype=np.int32)
    mesh.loop_triangles.foreach_get("polygon_index", owner)
    a, b, c = world[tris[0::3]], world[tris[1::3]], world[tris[2::3]]
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    return np.bincount(owner, weights=areas, minlength=len(mesh.polygons))


@returns("parts", "unassigned", nested={"parts": ("id", "name", "kind", "faces", "area", "bbox")})
def summary(obj: bpy.types.Object) -> dict[str, Any]:
    """
    The parts of mesh object ``obj``, in world space.

    :return: ``parts``: one ``{"id", "name", "kind" (None for none), "faces" (count), "area" (m²),
        "bbox" ([[min x, y, z], [max x, y, z]])}`` per part, by id; ``unassigned``: faces in no part.
    :raises ValueError: When the table does not name every id the ``agent_part`` attribute holds.
    """
    mesh = _mesh(obj)
    ids, table = _read(mesh)
    world = _world(obj, mesh)
    size = max(int(ids.max(initial=0)), max(table, default=0)) + 1
    counts = np.bincount(ids, minlength=size)
    areas = np.bincount(ids, weights=_face_areas(mesh, world), minlength=size) if table else np.zeros(size)
    verts, sorted_ids = _by_part(mesh, ids)
    found: list[dict[str, Any]] = []
    for pid, (name, kind) in sorted(table.items()):
        low, high = np.searchsorted(sorted_ids, (pid, pid + 1))
        points = world[verts[low:high]]
        found.append({"id": pid, "name": name, "kind": kind or None, "faces": int(counts[pid]),
                      "area": float(areas[pid]),
                      "bbox": [points.min(axis=0).tolist(), points.max(axis=0).tolist()] if len(points) else None})
    return {"parts": found, "unassigned": int(counts[0])}


def faces_of(obj: bpy.types.Object, name: str) -> Ints:
    """
    The faces of part ``name`` of mesh object ``obj``, by index.

    :raises ValueError: For a part ``obj`` does not have (naming ``part``).
    """
    mesh = _mesh(obj)
    ids, table = _read(mesh)
    return np.flatnonzero(ids == _id_of(table, check_name(name), obj)).astype(np.int64)


def mask(obj: bpy.types.Object, name: str, *, domain: str = "FACE", grow: int = 0) -> npt.NDArray[np.bool_]:
    """
    Part ``name`` of mesh object ``obj`` as a mask: of its faces (``FACE``) or their vertices
    (``POINT``), grown ``grow`` rings (faces sharing a vertex; vertices sharing an edge).

    :raises ValueError: For a part ``obj`` does not have (naming ``part``), or a bad ``domain``.
    """
    mesh = _mesh(obj)
    if domain not in _DOMAINS:
        raise ValueError(f"domain must be one of {', '.join(_DOMAINS)}, not {shown(domain)}")
    rings = whole(grow, "grow", low=0, high=1000)
    ids, table = _read(mesh)
    chosen = ids == _id_of(table, check_name(name), obj)
    corner_verts, corner_faces = _corners(mesh)
    if domain == "FACE":
        for _ in range(rings):
            touched = np.zeros(len(mesh.vertices), dtype=np.bool_)
            touched[corner_verts[chosen[corner_faces]]] = True
            chosen = chosen.copy()
            chosen[corner_faces[touched[corner_verts]]] = True
        return chosen
    points = np.zeros(len(mesh.vertices), dtype=np.bool_)
    points[corner_verts[chosen[corner_faces]]] = True
    if rings:
        edges = np.zeros(len(mesh.edges) * 2, dtype=np.int32)
        mesh.edges.foreach_get("vertices", edges)
        ends = edges.reshape(-1, 2)
        for _ in range(rings):
            near = points[ends].any(axis=1)
            points = points.copy()
            points[ends[near].ravel()] = True
    return points


def rename(obj: bpy.types.Object, old: str, new: str) -> None:
    """
    Rename part ``old`` of mesh object ``obj`` to ``new``, its vertex group with it.

    :raises ValueError: For a part ``obj`` does not have, a bad name, or a name another part has.
    """
    mesh = _mesh(obj)
    ids, table = _read(mesh)
    pid = _id_of(table, check_name(old, "old"), obj)
    label = check_name(new, "new")
    if label != old and any(n == label for n, _ in table.values()):
        raise ValueError(f"new: {obj.name!r} already has a part {label!r}: merge the two instead")
    group = obj.vertex_groups.get(GROUP_PREFIX + old)
    if group is not None:
        group.name = GROUP_PREFIX + label
    table[pid] = (label, table[pid][1])
    _ = _write(obj, mesh, ids, table)


def merge(obj: bpy.types.Object, names: Sequence[str], into: str) -> int:
    """
    Put every face of parts ``names`` of mesh object ``obj`` into part ``into`` (one of them,
    or a new one), dropping the others.

    :return: ``into``'s id.
    :raises ValueError: For a part ``obj`` does not have, or a bad name.
    """
    mesh = _mesh(obj)
    if isinstance(names, (str, bytes)) or not isinstance(cast(object, names), Sequence) or not names:  # MCP callers send any JSON type
        raise TypeError(f"names must be a non-empty list of part names, not {shown(names)}")
    ids, table = _read(mesh)
    merged = [_id_of(table, check_name(n, "names"), obj) for n in names]
    label = check_name(into, "into")
    pid = next((p for p, (n, _) in table.items() if n == label), _next_id(table))
    ids[np.isin(ids, merged)] = pid
    table[pid] = (label, table.get(pid, ("", ""))[1])
    _ = _write(obj, mesh, ids, table)
    return pid


def join(objects: Sequence[bpy.types.Object], *, name: str | None = None) -> bpy.types.Object:
    """
    Join mesh objects into the first (Blender's join: the others are removed), keeping every
    part: parts of the same name become one, the others get new ids.

    :param objects: Two or more mesh objects in the view layer, the first kept.
    :param name: The joined object's new name; None keeps the first's.
    :return: The first object, now holding them all.
    :raises ValueError: For fewer than two objects, an object twice, or a part table that does not
        match its attribute. On any error the scene is unchanged.
    """
    if isinstance(objects, (str, bytes)) or not isinstance(cast(object, objects), Sequence):  # MCP callers send any JSON type
        raise TypeError(f"objects must be a list of mesh objects, not {shown(objects)}")
    meshes = [_mesh(obj, f"objects[{i}]") for i, obj in enumerate(objects)]
    if len(objects) < 2 or len({obj.name for obj in objects}) != len(objects):
        raise ValueError(f"objects: give two or more different mesh objects, not {[o.name for o in objects]}")
    if name is not None and (not isinstance(cast(object, name), str) or not name):  # MCP callers send any JSON type
        raise TypeError(f"name must be a non-empty string or None, not {shown(name)}")
    first = objects[0]
    read = [_read(mesh) for mesh in meshes]
    merged: Table = dict(read[0][1])
    numbers = {n: p for p, (n, _) in merged.items()}
    copies: list[bpy.types.Object] = []
    copied: list[bpy.types.Mesh] = []
    own = first.data
    try:
        for obj, (ids, table) in zip(objects[1:], read[1:], strict=True):
            remap = np.zeros(max(table, default=0) + 1, dtype=np.int64)
            for pid, (part, kind) in table.items():
                if part not in numbers:
                    numbers[part] = _next_id(merged)
                    merged[numbers[part]] = (part, kind)
                remap[pid] = numbers[part]
            copy = obj.copy()
            data = cast(bpy.types.Mesh, obj.data).copy()
            assert copy is not None and data is not None
            copied.append(data)
            copy.data = data
            copies.append(copy)
            for collection in first.users_collection:
                collection.objects.link(copy)
            if table:
                attribute = _attribute(data)
                assert isinstance(attribute, bpy.types.IntAttribute)
                attribute.data.foreach_set("value", remap[ids].astype(np.int32))
        if cast(bpy.types.Mesh, own).users > 1:
            first.data = cast(bpy.types.Mesh, own).copy()  # the join writes into the first's mesh
        group = [first, *copies]
        with bpy.context.temp_override(active_object=first, object=first, selected_objects=group,
                                       selected_editable_objects=group):
            result = bpy.ops.object.join()
        if 'FINISHED' not in result:
            raise RuntimeError(f"joining {', '.join(repr(o.name) for o in objects)} failed")
    except BaseException:
        for copy in copies:
            if _alive(copy):
                bpy.data.objects.remove(copy)
        for data in copied:
            if _alive(data) and data.users == 0:
                bpy.data.meshes.remove(data)
        if first.data != own:
            replaced = first.data
            first.data = own
            if isinstance(replaced, bpy.types.Mesh) and replaced.users == 0:
                bpy.data.meshes.remove(replaced)
        raise
    for data in copied:  # the join removed the copies and left their meshes with no user
        if _alive(data) and data.users == 0:
            bpy.data.meshes.remove(data)
    for obj, mesh in zip(objects[1:], meshes[1:], strict=True):
        bpy.data.objects.remove(obj)
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    joined = _mesh(first)
    if merged or _attribute(joined) is not None:
        _ = _write(first, joined, _ids(joined), merged)
    if name is not None:
        first.name = name
    return first


def carry(source: bpy.types.Mesh, target: bpy.types.Object,
          faces: Sequence[int] | npt.NDArray[Any] | None = None) -> None:
    """
    Name the parts of faces copied from mesh ``source`` into mesh object ``target``: a bmesh
    copy into a new mesh, ``new_from_object``, a join or a Boolean keeps the ``agent_part`` ids but
    not ``source``'s table. ``faces`` (every face when None) hold ``source``'s ids; they join
    ``target``'s parts as :func:`join` merges them (a name both have becomes one part), and the
    other faces keep ``target``'s own. Nothing is done when ``target`` has no ``agent_part``.

    :param source: The mesh the faces were copied from, its table intact.
    :param target: The mesh object holding the copies.
    :param faces: The copied faces: indices, a mask of every face, or None for all.
    :raises ValueError: When a copied face holds an id ``source``'s table does not name, or a face
        of ``target``'s own one its table does not (naming ``agent_part``).
    """
    if not isinstance(cast(object, source), bpy.types.Mesh):  # MCP callers send any JSON type
        raise TypeError(f"source must be a mesh, not {shown(source)}")
    mesh = _mesh(target, "target")
    if _attribute(mesh) is None:
        return
    ids = _ids(mesh)
    copied = np.ones(len(ids), dtype=np.bool_)
    if faces is not None:
        copied[:] = False
        copied[_faces(faces, len(ids))] = True
    theirs = _table(source)
    merged: Table = {} if faces is None else _table(mesh)
    for where, table, owner in ((copied, theirs, source.name), (~copied, merged, mesh.name)):
        unnamed = sorted(set(np.unique(ids[where]).tolist()) - set(table) - {0})
        if unnamed:
            raise ValueError(f"{PART_ATTRIBUTE} on {mesh.name!r} holds part ids {unnamed} that {TABLE_PROPERTY} "
                             f"of {owner!r} does not name: the table and the attribute disagree")
    numbers = {n: p for p, (n, _) in merged.items()}
    remap = np.zeros(max(theirs, default=0) + 1, dtype=np.int64)
    for pid, (part, kind) in theirs.items():
        if part not in numbers:
            numbers[part] = _next_id(merged)
            merged[numbers[part]] = (part, kind)
        remap[pid] = numbers[part]
    ids[copied] = remap[ids[copied]]
    _ = _write(target, mesh, ids, merged)


@returns("parts", "assigned", "unassigned")
def transfer(source: bpy.types.Object, target: bpy.types.Object, *, max_distance: float | None = None
             ) -> dict[str, int]:
    """
    Give mesh object ``target`` the parts of ``source``, each target face taking the part of
    the source face nearest its centre (in world space). For meshes made from another: LODs,
    retopology, remeshes, proxies. ``target``'s own parts are replaced.

    :param max_distance: Faces farther than this from ``source`` get no part; None: no limit.
    :return: ``parts`` (on ``target`` now), ``assigned`` and ``unassigned`` (faces).
    :raises ValueError: When ``source`` has no parts, or its table does not match its attribute.
    """
    from_mesh, to_mesh = _mesh(source, "source"), _mesh(target, "target")
    reach = None if max_distance is None else number(max_distance, "max_distance", low=0.0, above=True)
    ids, table = _read(from_mesh)
    if not table:
        raise ValueError(f"source: {source.name!r} has no parts to transfer")
    world = _world(source, from_mesh)
    tree = BVHTree.FromPolygons(world.tolist(), _polygon_lists(from_mesh))
    centres = np.zeros(len(to_mesh.polygons) * 3, dtype=np.float64)
    to_mesh.polygons.foreach_get("center", centres)
    m = np.array(target.matrix_world, dtype=np.float64)
    points = centres.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
    found = np.zeros(len(to_mesh.polygons), dtype=np.int64)
    for face, point in enumerate(points.tolist()):
        hit = tree.find_nearest(Vector(point)) if reach is None else tree.find_nearest(Vector(point), reach)
        if hit[2] is not None:
            found[face] = ids[hit[2]]
    kept = _write(target, to_mesh, found, table)
    assigned = int((found > 0).sum())
    return {"parts": len(kept), "assigned": assigned, "unassigned": len(found) - assigned}


def _polygon_lists(mesh: bpy.types.Mesh) -> list[list[int]]:
    """Each face's vertices, for ``BVHTree.FromPolygons``."""
    starts, totals = _ranges(mesh)
    flat = _corners(mesh)[0].tolist()
    return [flat[s:s + t] for s, t in zip(starts.tolist(), totals.tolist(), strict=True)]


def _alive(block: bpy.types.ID) -> bool:
    """Whether ``block`` still exists (an operator may have removed it)."""
    try:
        _ = block.name
    except ReferenceError:
        return False
    return True


# ---------------------------------------------------------------------------------------------
# Automatic parts

#: What :func:`auto` can split a mesh by, in the order it applies them.
AUTO_SOURCES: tuple[str, ...] = ("CONNECTIVITY", "MATERIAL", "BONE", "COLOR", "NORMAL", "CURVATURE")
# Body regions for the slots of agent.mocap.characterize (a finger joint is the hand's).
_BODY = {"hips": "torso", "spine": "torso", "neck": "neck", "head": "head", "clavicle": "arm", "upperarm": "arm",
         "forearm": "arm", "hand": "hand", "thigh": "leg", "calf": "leg", "foot": "foot", "toe": "foot"}
_MIRROR_SCORE = 0.8  # agent.ingest.symmetry's score from which a mesh counts as mirrored
_MIRROR_REACH = 0.02  # how near (a fraction of the bounding box diagonal) a mirrored centre must fall
_MIRROR_AREA = 1.25  # how much larger one of a mirrored pair may be than the other


def _sided(name: str) -> tuple[str, str]:
    """A part name's stem and side (``_L``, ``_R``, or ``""`` for none)."""
    return (name[:-2], name[-2:]) if name.endswith(("_L", "_R")) else (name, "")


def _auto_by(by: object) -> tuple[tuple[str, ...], bool]:
    """The sources asked for, in :data:`AUTO_SOURCES` order, and whether each must apply."""
    if by is None:
        return AUTO_SOURCES, False
    if isinstance(by, (str, bytes)) or not isinstance(by, Sequence):
        raise TypeError(f"by must be a list of sources ({', '.join(AUTO_SOURCES)}) or None, not {shown(by)}")
    asked = list(by)
    for source in asked:
        if not isinstance(source, str) or source not in AUTO_SOURCES:
            raise ValueError(f"by: {shown(source)} is not a source; sources: {', '.join(AUTO_SOURCES)}")
    if not asked:
        raise ValueError(f"by must name at least one source ({', '.join(AUTO_SOURCES)}), or be None for all")
    return tuple(s for s in AUTO_SOURCES if s in asked), True


def _auto_names(names: object) -> dict[str, str]:
    if names is None:
        return {}
    if not isinstance(names, Mapping):
        raise TypeError(f"names must map found part names to new ones, or be None, not {shown(names)}")
    renames: dict[str, str] = {}
    for old, new in cast(Mapping[object, object], names).items():
        if not isinstance(old, str):
            raise TypeError(f"names: keys must be part names, not {shown(old)}")
        renames[old] = check_name(new, "names")
    return renames


def _deformer(obj: bpy.types.Object) -> bpy.types.Object | None:
    """The armature deforming ``obj``: its first Armature modifier's, else an armature parent's."""
    for modifier in obj.modifiers:
        if isinstance(modifier, bpy.types.ArmatureModifier) and modifier.object is not None \
                and modifier.object.type == 'ARMATURE':
            return modifier.object
    parent = obj.parent
    if parent is not None and parent.type == 'ARMATURE' and obj.parent_type == 'ARMATURE':
        return parent
    return None


def _has_colors(obj: bpy.types.Object, mesh: bpy.types.Mesh) -> bool:
    """Whether ``obj`` has colour beyond its materials' own: a base-colour image or vertex colours."""
    from .ingest._colors import base_color  # see _segments

    active = mesh.color_attributes.active_color
    if isinstance(active, bpy.types.ByteColorAttribute | bpy.types.FloatColorAttribute) \
            and active.domain in ('POINT', 'CORNER'):
        return True
    return any(base_color(slot.material).image is not None for slot in obj.material_slots if slot.material)


def _split(labels: Ints, named: dict[int, str], by: Ints, by_named: dict[int, str]) -> tuple[Ints, dict[int, str]]:
    """Each face's label split by ``by``: one label per pair of labels, keeping either's name."""
    stride = int(by.max()) + 1 if by.size else 1
    pairs, inverse = np.unique(labels * stride + by, return_inverse=True)
    merged: dict[int, str] = {}
    for label, pair in enumerate(pairs.tolist()):
        old, new = divmod(int(pair), stride)
        name = named.get(old) or by_named.get(new)
        if name is not None:
            merged[label] = name
    return inverse.ravel().astype(np.int64), merged


def _centres(mesh_graph: Graph) -> npt.NDArray[np.float64]:
    """Each face's centre (the mean of its corners), world space."""
    corners = mesh_graph.positions[mesh_graph.corner_verts].astype(np.float64)
    faces = len(mesh_graph.starts)
    summed = np.stack([np.bincount(mesh_graph.face_of, corners[:, k], minlength=faces) for k in range(3)], axis=1)
    return summed / np.maximum(mesh_graph.counts, 1)[:, None]


def _loose(mesh_graph: Graph) -> Ints:
    """Each face's loose piece: faces joined through shared vertices."""
    from ._seams import components

    faces = len(mesh_graph.starts)
    roots = components(faces + len(mesh_graph.positions), mesh_graph.face_of.astype(np.int64),
                        faces + mesh_graph.corner_verts.astype(np.int64))
    return np.unique(roots[:faces], return_inverse=True)[1].ravel().astype(np.int64)


def _creases(mesh_graph: Graph, crease_angle: float) -> Ints:
    """Each face's region, grown across every edge but concave ones sharper than ``crease_angle``."""
    from ._seams import charts

    sharp = np.flatnonzero((mesh_graph.face_count == 2) & (mesh_graph.dihedral() > crease_angle))
    f0, f1 = mesh_graph.edge_faces[sharp, 0], mesh_graph.edge_faces[sharp, 1]
    centres = _centres(mesh_graph)
    # Concave: each face's centre lies in front of the other face (summed, so the test is symmetric).
    rise = np.einsum("ij,ij->i", centres[f1] - centres[f0], mesh_graph.normals[f0] - mesh_graph.normals[f1])
    cuts = np.zeros(len(mesh_graph.edges), dtype=np.bool_)
    cuts[sharp] = rise > 0.0
    return charts(mesh_graph, cuts)


def _body_part(slot: str) -> str:
    """The body region a characterized slot belongs to: ``upperarm_l`` is ``arm_L``."""
    base, *rest = slot.split("_")
    region = "hand" if len(rest) == 2 else _BODY[base]  # thumb_l_1: a finger joint
    return f"{region}_{rest[0].upper()}" if rest else region


def _bone_parts(rig: bpy.types.Object) -> dict[str, str]:
    """Each bone's body region, through the nearest characterized bone up its chain."""
    from .mocap import characterize  # agent.mocap imports modules that import this one

    data = rig.data
    assert isinstance(data, bpy.types.Armature)
    try:
        slots = characterize(rig).bones()
    except ValueError:  # not a humanoid: the bones still split the mesh, unnamed
        slots = {}
    regions: dict[str, str] = {}
    for bone in data.bones:
        walk: bpy.types.Bone | None = bone
        while walk is not None and walk.name not in slots:
            walk = walk.parent
        if walk is not None:
            regions[bone.name] = _body_part(slots[walk.name])
    return regions


def _bones(obj: bpy.types.Object, mesh: bpy.types.Mesh, mesh_graph: Graph, rig: bpy.types.Object
           ) -> tuple[Ints, dict[int, str]]:
    """Each face's label by the body region (else the bone) weighing most on its corners."""
    data = rig.data
    assert isinstance(data, bpy.types.Armature)
    regions = _bone_parts(rig)
    keys: list[str] = []  # a region's name, or "bone:<name>" for a bone in no region
    column: dict[int, int] = {}
    for group in obj.vertex_groups:
        bone = data.bones.get(group.name)
        if bone is not None and bone.use_deform:
            key = regions.get(bone.name, f"bone:{bone.name}")
            if key not in keys:
                keys.append(key)
            column[group.index] = keys.index(key)
    weights = np.zeros((len(mesh.vertices), len(keys) + 1))  # the last column: no bone
    for vertex in mesh.vertices:
        for element in vertex.groups:
            k = column.get(element.group)
            if k is not None:
                weights[vertex.index, k] += element.weight
    face_weights = np.zeros((len(mesh_graph.starts), len(keys) + 1))
    np.add.at(face_weights, mesh_graph.face_of, weights[mesh_graph.corner_verts])
    face_weights[:, -1] = np.where(face_weights[:, :-1].sum(axis=1) > 0.0, -1.0, 1.0)
    labels = face_weights.argmax(axis=1).astype(np.int64)
    return labels, {k: key for k, key in enumerate(keys) if not key.startswith("bone:")}


def _segments(obj: bpy.types.Object, mesh: bpy.types.Mesh, features: tuple[str, ...], min_faces: int,
              seed: int) -> Ints:
    """Each face's segment from agent.ingest.segment, leaving no attribute and the face sets as they were."""
    # The module, not the package: agent.ingest imports modules that import this one.
    from .ingest.parts import segment

    face_sets = ".sculpt_face_set"
    work = "agent_auto_segment"
    while _attribute(mesh, work) is not None:
        work += "_"
    held = _attribute(mesh, face_sets)
    kept: Ints | None = None
    if isinstance(held, bpy.types.IntAttribute) and held.domain == 'FACE':
        values = np.zeros(len(mesh.polygons), dtype=np.int32)
        held.data.foreach_get("value", values)
        kept = values.astype(np.int64)
    try:
        _ = segment(obj, by=features, min_faces=min_faces, seed=seed, attribute=work)
        found = _attribute(mesh, work)
        assert isinstance(found, bpy.types.IntAttribute)
        labels = np.zeros(len(mesh.polygons), dtype=np.int32)
        found.data.foreach_get("value", labels)
        return labels.astype(np.int64)
    finally:
        made = _attribute(mesh, work)
        if made is not None:
            mesh.attributes.remove(made)
        sets = _attribute(mesh, face_sets)
        if kept is None and sets is not None:
            mesh.attributes.remove(sets)
        elif kept is not None and isinstance(sets, bpy.types.IntAttribute) and sets.domain == 'FACE':
            sets.data.foreach_set("value", kept.astype(np.int32))
        mesh.update()


def _absorb(mesh_graph: Graph, labels: Ints, min_faces: int) -> tuple[Ints, Ints]:
    """
    Pieces (joined faces of one label) under ``min_faces`` faces take the label of their
    largest neighbouring piece, smallest first; a piece with no neighbour keeps its own.

    :return: Each face's new label, and each new label's old one (the label of the piece the
        others joined, never one of an absorbed piece's).
    """
    import heapq

    from ._seams import charts

    two = mesh_graph.face_count == 2
    ends = mesh_graph.edge_faces
    seams = np.zeros(len(ends), dtype=np.bool_)
    seams[two] = labels[ends[two, 0]] != labels[ends[two, 1]]
    pieces = charts(mesh_graph, seams)
    size = np.bincount(pieces).tolist()
    if min(size) >= min_faces:
        return labels, np.arange(int(labels.max()) + 1, dtype=np.int64)
    piece_label = np.zeros(len(size), dtype=np.int64)
    piece_label[pieces] = labels
    border = two & seams
    neighbours: list[set[int]] = [set() for _ in size]
    for p, q in zip(pieces[ends[border, 0]].tolist(), pieces[ends[border, 1]].tolist(), strict=True):
        neighbours[p].add(q)
        neighbours[q].add(p)
    parent = list(range(len(size)))
    queue = [(count, p) for p, count in enumerate(size) if count < min_faces]
    heapq.heapify(queue)
    while queue:
        count, p = heapq.heappop(queue)
        if parent[p] != p or count != size[p] or not neighbours[p]:
            continue
        q = max(neighbours[p], key=lambda r: (size[r], -r))  # the largest; of equals, the first
        parent[p] = q
        size[q] += size[p]
        for r in neighbours[p] - {q}:
            neighbours[r].discard(p)
            neighbours[r].add(q)
            neighbours[q].add(r)
        neighbours[q].discard(p)
        neighbours[p] = set()
        if size[q] < min_faces:
            heapq.heappush(queue, (size[q], q))
    for p in range(len(size)):
        root = p
        while parent[root] != root:
            root = parent[root]
        piece_label[p] = piece_label[root]
    old, new = np.unique(piece_label[pieces], return_inverse=True)
    return new.ravel().astype(np.int64), old.astype(np.int64)


def _mirrored(obj: bpy.types.Object, mesh_graph: Graph, labels: Ints, named: dict[int, str]
              ) -> list[tuple[int, int]]:
    """Pairs (left, right) of labels mirroring each other, when the mesh is mirrored."""
    from .ingest.prep import symmetry  # see _segments

    count = int(labels.max()) + 1
    open_ = [k for k in range(count) if not _sided(named.get(k, ""))[1]]
    if len(open_) < 2:
        return []
    plane = symmetry(obj)
    if float(plane["score"]) < _MIRROR_SCORE:
        return []
    normal = np.asarray(plane["plane_normal"], dtype=np.float64)
    point = np.asarray(plane["plane_point"], dtype=np.float64)
    areas = np.bincount(labels, mesh_graph.areas, minlength=count)
    weights = mesh_graph.areas + 1e-12  # a part of faces without area still has a centre
    centres = _centres(mesh_graph)
    middle = np.stack([np.bincount(labels, centres[:, k] * weights, minlength=count) for k in range(3)], axis=1)
    middle /= np.bincount(labels, weights, minlength=count)[:, None]
    positions = mesh_graph.positions
    reach = _MIRROR_REACH * float(np.linalg.norm(positions.max(axis=0) - positions.min(axis=0)))
    side = (middle - point) @ normal
    lefts = [k for k in open_ if side[k] > reach]
    rights = [k for k in open_ if side[k] < -reach]
    candidates: list[tuple[float, int, int]] = []
    tree = KDTree(len(rights))
    for index, right in enumerate(rights):
        tree.insert(middle[right].tolist(), index)
    tree.balance()
    for left in lefts:
        image = middle[left] - 2.0 * side[left] * normal
        for _point, index, distance in tree.find_range(image.tolist(), reach):
            right = rights[index]
            similar = max(areas[left], areas[right]) <= _MIRROR_AREA * min(areas[left], areas[right])
            if named.get(left) == named.get(right) and similar:
                candidates.append((distance, left, right))
    pairs: list[tuple[int, int]] = []
    taken: set[int] = set()
    for _distance, left, right in sorted(candidates):
        if left not in taken and right not in taken:
            taken |= {left, right}
            pairs.append((left, right))
    return pairs


def _final_names(labels: Ints, named: dict[int, str], pairs: list[tuple[int, int]], areas: npt.NDArray[np.float64]
                 ) -> list[str]:
    """Each label's part name: named regions numbered past the first, the rest ``part_NN``."""
    count = int(labels.max()) + 1
    sides = {left: "_L" for left, _ in pairs} | {right: "_R" for _, right in pairs}
    result = [""] * count
    regions: dict[tuple[str, str], list[int]] = {}
    for label, name in named.items():
        stem, side = _sided(name)
        side = side or sides.get(label, "")
        regions.setdefault((stem, side), []).append(label)
    for (stem, side), members in regions.items():
        members.sort(key=lambda k: (-areas[k], k))
        for n, label in enumerate(members):
            result[label] = f"{stem}_{n:02d}{side}" if n else f"{stem}{side}"
    partner = {left: right for left, right in pairs} | {right: left for left, right in pairs}
    units: list[tuple[float, int, list[tuple[int, str]]]] = []
    for label in range(count):
        if label in named or (label in partner and sides[label] == "_R"):
            continue
        if label in partner:
            right = partner[label]
            units.append((-max(areas[label], areas[right]), min(label, right), [(label, "_L"), (right, "_R")]))
        else:
            units.append((-areas[label], label, [(label, "")]))
    units.sort(key=lambda unit: (unit[0], unit[1]))
    for n, (_area, _first, members) in enumerate(units):
        for label, side in members:
            result[label] = f"part_{n:02d}{side}"
    return result


@returns("parts", "method", nested={"parts": ("id", "name", "kind", "faces", "area", "bbox")})
def auto(obj: bpy.types.Object, *, by: Sequence[str] | None = None, min_faces: int = 50, crease_angle: float = 50.0,
         symmetry: bool = True, seed: int = 0, names: Mapping[str, str] | None = None) -> dict[str, Any]:
    """
    Give mesh object ``obj`` parts found from its shape, for a mesh made elsewhere (an import, a
    scan, a generated model). Each source splits the parts the ones before it found:

    - ``CONNECTIVITY``: loose pieces;
    - ``MATERIAL``: material slots;
    - ``BONE``: the body region of the deform bones weighing most on each face, from
      :func:`agent.mocap.characterize` (``head``, ``neck``, ``torso``, ``arm_L``, ``hand_L``,
      ``leg_L``, ``foot_L``; a bone outside them counts as the nearest one up its chain, and on a
      rig that is not a humanoid each bone is an unnamed part);
    - ``COLOR`` and ``NORMAL``: :func:`agent.ingest.segment` (both at once when both are asked
      for); its attribute is removed and the sculpt face sets left as they were;
    - ``CURVATURE``: regions grown across every edge but concave ones sharper than ``crease_angle``.

    Then pieces under ``min_faces`` faces join their largest neighbour; with ``symmetry``, parts
    mirroring each other across the mesh's mirror plane (:func:`agent.ingest.symmetry`, when it
    scores at least 0.8) get ``_L`` (the side the plane's normal points to: a character's left,
    +X) and ``_R``. Body regions keep their names (``arm_L``; a second ``arm_L`` piece is
    ``arm_01_L``); the others are ``part_00``, ``part_01``, …, largest first (a mirrored pair is
    one number). ``obj``'s parts are replaced.

    :param by: The sources, or None for every source that applies to ``obj``: ``BONE`` when an
        armature deforms it, ``COLOR`` and ``NORMAL`` when it has a base-colour image or vertex
        colours. A ``BONE`` asked for by name needs an armature.
    :param min_faces: Pieces with fewer faces join a neighbour (0: none do).
    :param crease_angle: How sharp (degrees between face normals) a concave edge must be to cut.
    :param symmetry: Whether mirrored parts get sides.
    :param seed: Seeds :func:`agent.ingest.segment`: the same seed gives the same parts.
    :param names: Renames, found name to new name, applied last.
    :return: ``parts``: as :func:`summary` gives them; ``method``: the sources applied, in order.
    :raises ValueError: For an unknown source, ``BONE`` asked for with no armature, a mesh without
        faces, or ``names`` naming a part not found, giving a bad name or two parts one name.
    """
    mesh = _mesh(obj)
    sources, strict = _auto_by(by)
    smallest = whole(min_faces, "min_faces", low=0)
    crease = number(crease_angle, "crease_angle", low=0.0, high=180.0)
    if not isinstance(cast(object, symmetry), bool):  # MCP callers send any JSON type
        raise TypeError(f"symmetry must be True or False, not {shown(symmetry)}")
    if isinstance(seed, bool) or not isinstance(cast(object, seed), int):
        raise TypeError(f"seed must be a whole number, not {shown(seed)}")
    renames = _auto_names(names)
    if not mesh.polygons:
        raise ValueError(f"obj: {obj.name!r} has no faces to make parts of")
    rig = _deformer(obj)
    if "BONE" in sources and rig is None:
        if strict:
            raise ValueError(f"by: BONE needs an armature deforming {obj.name!r} (an Armature modifier or an "
                             "armature parent), and it has none")
        sources = tuple(s for s in sources if s != "BONE")
    if not strict and not _has_colors(obj, mesh):
        sources = tuple(s for s in sources if s not in ("COLOR", "NORMAL"))

    from ._seams import graph

    mesh_graph = graph(obj)
    labels = np.zeros(len(mesh.polygons), dtype=np.int64)
    named: dict[int, str] = {}
    features = tuple(s for s in sources if s in ("COLOR", "NORMAL"))
    for source in sources:
        by_named: dict[int, str] = {}
        if source == "CONNECTIVITY":
            split = _loose(mesh_graph)
        elif source == "MATERIAL":
            split = np.maximum(mesh_graph.materials.astype(np.int64), 0)
        elif source == "BONE":
            assert rig is not None
            split, by_named = _bones(obj, mesh, mesh_graph, rig)
        elif source in features:
            if source != features[0]:
                continue  # segmented with the source before it
            split = _segments(obj, mesh, features, smallest, seed)
        else:
            split = _creases(mesh_graph, crease)
        labels, named = _split(labels, named, split, by_named)
    if smallest > 0:
        labels, old_of = _absorb(mesh_graph, labels, smallest)
        named = {k: named[old] for k, old in enumerate(old_of.tolist()) if old in named}
    areas = np.bincount(labels, mesh_graph.areas, minlength=int(labels.max()) + 1)
    pairs = _mirrored(obj, mesh_graph, labels, named) if symmetry else []
    found = _final_names(labels, named, pairs, areas)
    unknown = sorted(set(renames) - set(found))
    if unknown:
        raise ValueError(f"names: {', '.join(unknown)} not found; the parts found: {', '.join(sorted(found))}")
    final = [renames.get(name, name) for name in found]
    if len(set(final)) < len(final):
        twice = sorted({name for name in final if final.count(name) > 1})
        raise ValueError(f"names gives two parts the name {', '.join(twice)}")
    _ = assign(obj, [final[k] for k in labels.tolist()])
    return {"parts": summary(obj)["parts"], "method": list(sources)}
