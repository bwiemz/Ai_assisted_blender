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
    "GROUP_PREFIX",
    "NAME_PATTERN",
    "PART_ATTRIBUTE",
    "TABLE_PROPERTY",
    "assign",
    "carry",
    "check_name",
    "faces_of",
    "has_parts",
    "join",
    "labels",
    "mask",
    "merge",
    "rename",
    "stamp",
    "summary",
    "transfer",
)

import re
from collections.abc import Mapping, Sequence
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector
from mathutils.bvhtree import BVHTree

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


def _attribute(mesh: bpy.types.Mesh) -> bpy.types.Attribute | None:
    return next((a for a in mesh.attributes if a.name == PART_ATTRIBUTE), None)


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
    if raw is None:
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
    names = {GROUP_PREFIX + name for name, _ in kept.values()}
    for group in [g for g in obj.vertex_groups if g.name.startswith(GROUP_PREFIX) and g.name not in names]:
        obj.vertex_groups.remove(group)
    every = list(range(len(mesh.vertices)))
    corner_verts, corner_faces = _corners(mesh)
    corner_ids = ids[corner_faces]
    for pid, (name, _) in kept.items():
        group = obj.vertex_groups.get(GROUP_PREFIX + name) or obj.vertex_groups.new(name=GROUP_PREFIX + name)
        group.remove(every)
        group.add(np.unique(corner_verts[corner_ids == pid]).tolist(), 1.0, 'REPLACE')
    mesh.update()
    return kept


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
    order = {check_name(n, "labels"): 0 for n in labels if n is not None}
    numbers = {n: i + 1 for i, n in enumerate(order)}
    ids = np.array([0 if n is None else numbers[n] for n in labels], dtype=np.int64)
    _ = _write(obj, mesh, ids, {i: (n, "") for n, i in numbers.items()})
    return numbers


def labels(obj: bpy.types.Object, *, mesh: bpy.types.Mesh | None = None) -> list[str | None]:
    """
    Each face's part name (None: no part), in face order: of mesh object ``obj``, or of ``mesh``,
    a copy of ``obj``'s mesh with its modifiers applied (whose ids ``obj``'s table names).

    :raises ValueError: When the table does not name every id the ``agent_part`` attribute holds.
    """
    own = _mesh(obj)
    if mesh is not None and not isinstance(cast(object, mesh), bpy.types.Mesh):  # MCP callers send any JSON type
        raise TypeError(f"mesh must be a mesh or None, not {shown(mesh)}")
    table = _table(own)
    ids = _ids(own if mesh is None else mesh)
    unnamed = sorted(set(np.unique(ids).tolist()) - set(table) - {0})
    if unnamed:
        raise ValueError(f"{PART_ATTRIBUTE} holds part ids {unnamed} that {obj.name!r}'s {TABLE_PROPERTY} does not "
                         f"name: the table and the attribute disagree")
    return [table[pid][0] if pid else None for pid in ids.tolist()]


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
    areas = _face_areas(mesh, world) if table else np.zeros(0)
    corner_verts, corner_faces = _corners(mesh)
    found: list[dict[str, Any]] = []
    for pid, (name, kind) in sorted(table.items()):
        chosen = ids == pid
        points = world[np.unique(corner_verts[chosen[corner_faces]])]
        found.append({"id": pid, "name": name, "kind": kind or None, "faces": int(chosen.sum()),
                      "area": float(areas[chosen].sum()),
                      "bbox": [points.min(axis=0).tolist(), points.max(axis=0).tolist()] if len(points) else None})
    return {"parts": found, "unassigned": int((ids == 0).sum())}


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
