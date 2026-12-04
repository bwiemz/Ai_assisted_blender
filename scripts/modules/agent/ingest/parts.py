# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Parts of a generated mesh: its faces grouped by base colour (and facing) into segments (hair,
skin, clothes), written as an integer face attribute and as sculpt face sets, and split into
objects of their own.
"""

from __future__ import annotations

__all__ = ("FEATURES", "segment", "separate")

import heapq
from collections.abc import Mapping, Sequence
from typing import Any

import bmesh
import bpy
import numpy as np
import numpy.typing as npt

from .._result import returns
from .._seams import Graph, charts, graph
from ._args import attribute as find_attribute
from ._args import choice, flag, mesh_object, number, whole, with_faces
from ._colors import base_color, display_pixels, lab, sample, uv_layer

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]

#: What ``segment`` groups faces by.
FEATURES = ("COLOR", "NORMAL")
#: A colour difference of this many CIELAB units (delta E) counts as one unit of feature distance.
_LAB_UNIT = 10.0
#: Normals count this much against colour: a 90 degree turn weighs like a delta E of about 4.
_NORMAL_WEIGHT = 0.3
_AUTO_PARTS = (2, 8)
#: Faces k-means and the silhouette score sample when choosing the number of parts.
_FIT_FACES = 20000
_SCORE_FACES = 2000
_STARTS = 3
_ROUNDS = 30
_REFINE_ROUNDS = 5
_SMOOTH_ROUNDS = 10
#: Openings ``separate`` caps, at most this many edges round.
_HOLE_EDGES = 256
_FACE_SETS = ".sculpt_face_set"
#: Custom property on the objects ``separate`` makes: the source object's name.
_TAG = "agent_separated_from"


# ---------------------------------------------------------------------------------------------
# Face colours


def _per_face(values: Floats, mesh_graph: Graph) -> Floats:
    """The mean of per-corner ``values`` over each face."""
    return np.add.reduceat(values, mesh_graph.starts, axis=0) / mesh_graph.counts[:, None]


def _vertex_colors(mesh: bpy.types.Mesh, mesh_graph: Graph) -> Floats | None:
    """Each face's mean display colour from the active colour attribute, if there is one."""
    attribute = mesh.color_attributes.active_color
    if not isinstance(attribute, bpy.types.ByteColorAttribute | bpy.types.FloatColorAttribute) \
            or attribute.domain not in ('POINT', 'CORNER'):
        return None
    values = np.zeros(len(attribute.data) * 4, dtype=np.float32)
    attribute.data.foreach_get("color_srgb", values)
    rgb = values.reshape(-1, 4)[:, :3].astype(np.float64)
    corners = rgb[mesh_graph.corner_verts] if attribute.domain == 'POINT' else rgb
    return _per_face(corners, mesh_graph)


def _face_colors(obj: bpy.types.Object, mesh: bpy.types.Mesh, mesh_graph: Graph) -> Floats:
    """
    Each face's display base colour: its material's image at the face's UV centre, else the
    vertex colours, else the material's colour.
    """
    colors = np.zeros((len(mesh_graph.starts), 3))
    sources = [base_color(slot.material) for slot in obj.material_slots] or [base_color(None)]
    slot_of = np.clip(mesh_graph.materials, 0, len(sources) - 1)
    vertex = _vertex_colors(mesh, mesh_graph)
    for index, source in enumerate(sources):
        faces = slot_of == index
        if not faces.any():
            continue
        layer = uv_layer(mesh, source.uv_map) if source.image is not None else None
        if source.image is not None and layer is not None:
            uv = np.zeros(len(mesh.loops) * 2, dtype=np.float32)
            layer.uv.foreach_get("vector", uv)
            centres = _per_face(uv.reshape(-1, 2).astype(np.float64), mesh_graph)
            colors[faces] = sample(display_pixels(source.image), centres[faces])[:, :3]
        elif vertex is not None:
            colors[faces] = vertex[faces]
        else:
            colors[faces] = source.color
    return np.clip(colors, 0.0, 1.0)


# ---------------------------------------------------------------------------------------------
# Clustering


def _distances(x: Floats, centres: Floats) -> Floats:
    """Squared distances, points x centres."""
    d = (x * x).sum(axis=1)[:, None] - 2.0 * (x @ centres.T) + (centres * centres).sum(axis=1)[None, :]
    return np.maximum(d, 0.0)


def _lloyd(x: Floats, weights: Floats, centres: Floats, rounds: int) -> tuple[Floats, Ints, float]:
    """Weighted k-means steps from ``centres``: (centres, labels, inertia)."""
    k = len(centres)
    labels = _distances(x, centres).argmin(axis=1)
    for _ in range(rounds):
        mass = np.bincount(labels, weights, minlength=k)
        sums = np.stack([np.bincount(labels, weights * x[:, d], minlength=k) for d in range(x.shape[1])], axis=1)
        moved = np.where(mass[:, None] > 0.0, sums / np.maximum(mass, 1e-300)[:, None], centres)
        settled = np.allclose(moved, centres, rtol=0.0, atol=1e-9)
        centres = moved
        labels = _distances(x, centres).argmin(axis=1)
        if settled:
            break
    inertia = float((weights * _distances(x, centres)[np.arange(len(x)), labels]).sum())
    return centres, labels, inertia


def _kmeans(x: Floats, weights: Floats, k: int, rng: np.random.Generator) -> tuple[Floats, Ints]:
    """The best of a few k-means++ starts (by inertia)."""
    best: tuple[Floats, Ints, float] | None = None
    share = weights / weights.sum()
    for _ in range(_STARTS):
        centres = np.empty((k, x.shape[1]))
        centres[0] = x[rng.choice(len(x), p=share)]
        nearest = ((x - centres[0]) ** 2).sum(axis=1)
        for j in range(1, k):
            mass = nearest * weights
            total = float(mass.sum())
            centres[j] = x[rng.choice(len(x), p=mass / total) if total > 0.0 else rng.integers(len(x))]
            nearest = np.minimum(nearest, ((x - centres[j]) ** 2).sum(axis=1))
        found = _lloyd(x, weights, centres, _ROUNDS)
        if best is None or found[2] < best[2]:
            best = found
    assert best is not None
    return best[0], best[1]


def _silhouette(x: Floats, labels: Ints) -> float:
    """The mean silhouette score: near 1 for tight, well-separated clusters."""
    k = int(labels.max()) + 1
    d = np.sqrt(_distances(x, x))
    counts = np.bincount(labels, minlength=k)
    sums = np.stack([d[:, labels == j].sum(axis=1) for j in range(k)], axis=1)
    rows = np.arange(len(x))
    own = counts[labels]
    a = sums[rows, labels] / np.maximum(own - 1, 1)
    means = sums / np.maximum(counts, 1)[None, :]
    means[:, counts == 0] = np.inf
    means[rows, labels] = np.inf
    b = means.min(axis=1)
    score = np.where(own > 1, (b - a) / np.maximum(np.maximum(a, b), 1e-12), 0.0)
    return float(score.mean())


def _cluster(x: Floats, weights: Floats, parts: int | None, rng: np.random.Generator) -> Floats:
    """Cluster centres: ``parts`` of them, or (None) the count from 2 to 8 scoring best."""
    pick = rng.choice(len(x), min(len(x), _FIT_FACES), replace=False)
    xs, ws = x[pick], weights[pick]
    distinct = len(np.unique(np.round(xs, 6), axis=0))
    if parts is not None:
        centres, _labels = _kmeans(xs, ws, min(parts, distinct), rng)
    elif distinct < 2:
        centres = xs[:1]
    else:
        best: tuple[float, Floats] | None = None
        low, high = _AUTO_PARTS
        for k in range(low, min(high, distinct) + 1):
            centres, labels = _kmeans(xs, ws, k, rng)
            score = _silhouette(xs[:_SCORE_FACES], labels[:_SCORE_FACES])
            if best is None or score > best[0] + 1e-9:
                best = (score, centres)
        assert best is not None
        centres = best[1]
    return _lloyd(x, weights, centres, _REFINE_ROUNDS)[0]


def _smooth(costs: Floats, mesh_graph: Graph, smooth: float, rng: np.random.Generator) -> Ints:
    """
    Labels by iterated conditional modes on a Potts model: each face's cost for a label plus
    ``smooth`` for each neighbour (weighted by the shared edge's length over the mean) with
    another label. Half the faces that would change do, each round, so neighbours do not swap
    back and forth.
    """
    labels = costs.argmin(axis=1)
    if smooth == 0.0:
        return labels
    two = mesh_graph.face_count == 2
    f0, f1 = mesh_graph.edge_faces[two, 0], mesh_graph.edge_faces[two, 1]
    lengths = mesh_graph.lengths[two]
    mean = float(lengths.mean()) if lengths.size else 0.0
    w = lengths / mean if mean > 0.0 else np.ones(len(lengths))
    a, b, ww = np.concatenate((f0, f1)), np.concatenate((f1, f0)), np.concatenate((w, w))
    faces, k = costs.shape
    total = np.bincount(a, ww, minlength=faces)
    for _ in range(_SMOOTH_ROUNDS):
        agree = np.stack([np.bincount(a, ww * (labels[b] == j), minlength=faces) for j in range(k)], axis=1)
        best = (costs + smooth * (total[:, None] - agree)).argmin(axis=1)
        changing = best != labels
        if not changing.any():
            break
        labels = np.where(changing & (rng.random(faces) < 0.5), best, labels)
    return labels


def _merge_specks(mesh_graph: Graph, labels: Ints, min_faces: int) -> Ints:
    """
    Pieces (joined faces of one label) under ``min_faces`` faces take the label of the piece
    they share the longest boundary with, smallest first; a piece with no neighbour keeps its own.
    """
    two = mesh_graph.face_count == 2
    ends = mesh_graph.edge_faces
    seams = np.zeros(len(ends), dtype=np.bool_)
    seams[two] = labels[ends[two, 0]] != labels[ends[two, 1]]
    pieces = charts(mesh_graph, seams)
    size = np.bincount(pieces).tolist()
    if min(size) >= min_faces:
        return labels
    piece_label = np.zeros(len(size), dtype=np.int64)
    piece_label[pieces] = labels
    border = two & seams
    neighbours: list[dict[int, float]] = [{} for _ in size]
    for p, q, length in zip(pieces[ends[border, 0]].tolist(), pieces[ends[border, 1]].tolist(),
                            mesh_graph.lengths[border].tolist(), strict=True):
        neighbours[p][q] = neighbours[p].get(q, 0.0) + length
        neighbours[q][p] = neighbours[q].get(p, 0.0) + length
    parent = list(range(len(size)))
    queue = [(count, p) for p, count in enumerate(size) if count < min_faces]
    heapq.heapify(queue)
    while queue:
        count, p = heapq.heappop(queue)
        if parent[p] != p or count != size[p] or not neighbours[p]:
            continue
        q = max(neighbours[p], key=neighbours[p].__getitem__)
        parent[p] = q
        size[q] += size[p]
        for r, length in neighbours[p].items():
            if r != q:
                neighbours[q][r] = neighbours[q].get(r, 0.0) + length
                neighbours[r][q] = neighbours[r].get(q, 0.0) + neighbours[r].pop(p)
        del neighbours[q][p]
        neighbours[p] = {}
        if size[q] < min_faces:
            heapq.heappush(queue, (size[q], q))
    root = np.arange(len(size))
    for p in range(len(size)):
        r = p
        while parent[r] != r:
            r = parent[r]
        root[p] = r
    return piece_label[root[pieces]]


# ---------------------------------------------------------------------------------------------
# Attributes


def _int_attribute(mesh: bpy.types.Mesh, name: str, *, create: bool) -> bpy.types.IntAttribute | None:
    """The integer face attribute ``name``; ValueError if another attribute has the name."""
    attribute = find_attribute(mesh, name)
    if attribute is not None and (not isinstance(attribute, bpy.types.IntAttribute) or attribute.domain != 'FACE'):
        raise ValueError(f"attribute {name!r} of {mesh.name!r} holds {attribute.data_type} values on the "
                         f"{attribute.domain} domain, not integers on faces: choose another name")
    if attribute is None and create:
        made = mesh.attributes.new(name, 'INT', 'FACE')
        assert isinstance(made, bpy.types.IntAttribute)
        return made
    return attribute


def _write(mesh: bpy.types.Mesh, name: str, values: Ints) -> None:
    attribute = find_attribute(mesh, name)
    if attribute is not None and (attribute.data_type != 'INT' or attribute.domain != 'FACE'):
        mesh.attributes.remove(attribute)
    attribute = _int_attribute(mesh, name, create=True)
    assert attribute is not None
    attribute.data.foreach_set("value", values.astype(np.int32))


def _parts_arg(parts: object) -> int | None:
    if parts == "AUTO":
        return None
    try:
        return whole("parts", parts, low=1)
    except ValueError:
        raise ValueError(f"parts must be a number of parts (1 or more) or 'AUTO', not {parts!r}") from None


def _by_arg(by: object) -> tuple[str, ...]:
    if isinstance(by, str) or not isinstance(by, Sequence):
        raise TypeError(f"by must be a sequence of {', '.join(FEATURES)}, not {by!r}")
    names = tuple(choice("by", name, FEATURES) for name in by)
    if not names or len(set(names)) != len(names):
        raise ValueError(f"by must name each of {', '.join(FEATURES)} at most once, and one at least, not {by!r}")
    return names


def _attribute_arg(attribute: object) -> str:
    if not isinstance(attribute, str) or not attribute or attribute.startswith("."):
        raise ValueError(f"attribute must be a name not starting with '.', not {attribute!r}")
    return attribute


@returns("segments", "attribute", nested={"segments": ("id", "faces", "area", "mean_color", "bbox")})
def segment(
    obj: bpy.types.Object,
    *,
    parts: int | str = "AUTO",
    by: Sequence[str] = ("COLOR", "NORMAL"),
    smooth: float = 2.0,
    min_faces: int = 50,
    seed: int = 0,
    attribute: str = "segment",
) -> dict[str, Any]:
    """
    Group a generated mesh's faces into parts by base colour (hair, skin, clothes): k-means in
    CIELAB colour, with the face normals weighing a little (a 90 degree turn counts like a just
    visible colour difference), smoothed so neighbours agree, and pieces under ``min_faces``
    faces joined to the neighbour they share the longest boundary with. A face's colour is its
    material's base-colour image at the face's UV centre, else the vertex colours, else the
    material's colour.

    The segment of each face is written to the integer face attribute ``attribute`` and as
    sculpt face sets (segment + 1). Segments are numbered by area, largest first; one may hold
    several pieces (both shoes).

    :param parts: How many colour groups to look for, or ``"AUTO"``: the count from 2 to 8 whose
        clusters are best separated (silhouette score). Joining specks can leave fewer.
    :param by: What groups faces: ``"COLOR"`` and ``"NORMAL"`` (``FEATURES``).
    :param smooth: How strongly neighbouring faces are pulled to one segment (0: not at all).
    :param min_faces: Pieces with fewer faces join a neighbour (0: none do).
    :param seed: Seeds the sampling and k-means starts: the same seed gives the same segments.
    :param attribute: The face attribute to write (not starting with ``.``).
    :return: {"segments": [{"id", "faces": count, "area": world area, "mean_color": display RGB
        (area-weighted), "bbox": [[min x, y, z], [max x, y, z]] in world space}], "attribute"}.
    :raises TypeError: If ``obj`` is not a mesh object.
    :raises ValueError: For bad arguments, a mesh without faces, an attribute of that name that
        is not an integer face attribute, or Edit Mode.
    """
    obj, mesh = mesh_object(obj)
    count = _parts_arg(parts)
    features = _by_arg(by)
    weight = number("smooth", smooth)
    smallest = whole("min_faces", min_faces)
    if isinstance(seed, bool) or not isinstance(seed, int):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise TypeError(f"seed must be a whole number, not {seed!r}")
    name = _attribute_arg(attribute)
    with_faces(obj, mesh)
    _ = _int_attribute(mesh, name, create=False)

    mesh_graph = graph(obj)
    colors = _face_colors(obj, mesh, mesh_graph)
    columns: list[Floats] = []
    if "COLOR" in features:
        columns.append(lab(colors) / _LAB_UNIT)
    if "NORMAL" in features:
        columns.append(mesh_graph.normals * _NORMAL_WEIGHT)
    x = np.hstack(columns)
    areas = mesh_graph.areas
    weights = areas / areas.sum() if areas.sum() > 0.0 else np.full(len(areas), 1.0 / len(areas))
    weights = np.maximum(weights, 1e-12)

    rng = np.random.default_rng(seed)
    centres = _cluster(x, weights, count, rng)
    labels = _smooth(_distances(x, centres), mesh_graph, weight, rng)
    if smallest > 0:
        labels = _merge_specks(mesh_graph, labels, smallest)

    used = np.unique(labels)
    by_area = used[np.argsort(-np.bincount(labels, areas)[used], kind="stable")]
    ids = np.zeros(int(labels.max()) + 1, dtype=np.int64)
    ids[by_area] = np.arange(len(by_area))
    faces = ids[labels]
    _write(mesh, name, faces)
    _write(mesh, _FACE_SETS, faces + 1)
    mesh.update()

    corner_ids = faces[mesh_graph.face_of]
    segments: list[dict[str, Any]] = []
    for index in range(len(by_area)):
        members = faces == index
        area = float(areas[members].sum())
        mean = (colors[members] * areas[members, None]).sum(axis=0) / area if area > 0.0 \
            else colors[members].mean(axis=0)
        points = mesh_graph.positions[mesh_graph.corner_verts[corner_ids == index]]
        segments.append({
            "id": index,
            "faces": int(members.sum()),
            "area": area,
            "mean_color": [round(float(c), 4) for c in mean],
            "bbox": [points.min(axis=0).tolist(), points.max(axis=0).tolist()],
        })
    return {"segments": segments, "attribute": name}


# ---------------------------------------------------------------------------------------------
# Separate


def _match_winding(face: bmesh.types.BMFace, made: set[bmesh.types.BMFace]) -> None:
    """Turn a cap face to wind against the face across its first edge with an old face."""
    for loop in face.loops:
        other = next((o for o in loop.link_loops if o.face not in made), None)
        if other is not None:
            if other.vert == loop.vert:  # both run the edge the same way: one faces in
                face.normal_flip()
            face.material_index = other.face.material_index
            return


def _fill(bm: bmesh.types.BMesh, layer: bmesh.types.BMLayerItem[int] | None, value: int) -> None:
    """
    Cap the openings of up to ``_HOLE_EDGES`` edges: fill each, relax its rim once (each rim
    vertex halfway to the middle of its two rim neighbours, smoothing the zigzag a cut along
    triangle edges leaves), then triangulate the cap.
    """
    boundary = [edge for edge in bm.edges if edge.is_boundary]
    if not boundary:
        return
    made: list[bmesh.types.BMFace] = bmesh.ops.holes_fill(bm, edges=boundary, sides=_HOLE_EDGES)["faces"]
    if not made:
        return
    cap = set(made)
    moved: dict[bmesh.types.BMVert, Any] = {}
    for face in made:
        _match_winding(face, cap)
        if layer is not None:
            face[layer] = value
        for loop in face.loops:
            middle = (loop.link_loop_prev.vert.co + loop.link_loop_next.vert.co) * 0.5
            moved[loop.vert] = loop.vert.co * 0.5 + middle * 0.5
    for vert, co in moved.items():
        vert.co = co
    _ = bmesh.ops.triangulate(bm, faces=made, quad_method='BEAUTY', ngon_method='BEAUTY')


def _part_mesh(mesh: bpy.types.Mesh, attribute: str, value: int, fill_holes: bool, name: str) -> bpy.types.Mesh:
    part = mesh.copy()
    assert part is not None
    part.name = name
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        layer = bm.faces.layers.int.get(attribute)
        assert layer is not None
        drop: list[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace] = [
            face for face in bm.faces if face[layer] != value]
        bmesh.ops.delete(bm, geom=drop, context='FACES')
        if fill_holes:
            _fill(bm, layer, value)
        bm.to_mesh(part)
    except BaseException:
        bpy.data.meshes.remove(part)
        raise
    finally:
        bm.free()
    return part


def _part_object(source: bpy.types.Object, name: str, part: bpy.types.Mesh) -> tuple[bpy.types.Object, bool]:
    """
    The object ``name`` showing ``part``: one ``separate`` made from ``source`` before, or a new
    one (True).
    """
    # Not objects.get(): fake-bpy-module types it as returning only the default.
    existing = next((obj for obj in bpy.data.objects if obj.name == name), None)
    old = existing.data if existing is not None else None
    if existing is not None and isinstance(old, bpy.types.Mesh) and existing.get(_TAG) == source.name:
        existing.data = part
        if old.users == 0:
            bpy.data.meshes.remove(old)
        existing.matrix_world = source.matrix_world.copy()
        return existing, False
    obj = bpy.data.objects.new(name, part)
    collections = source.users_collection or (bpy.context.scene.collection,)
    for collection in collections:
        collection.objects.link(obj)
    obj[_TAG] = source.name
    obj.matrix_world = source.matrix_world.copy()
    return obj, True


def _names_arg(names: object, ids: list[int], obj: bpy.types.Object) -> dict[int, str]:
    if names is None:
        return {}
    if not isinstance(names, Mapping):
        raise TypeError(f"names must map segment ids to names, not {names!r}")
    checked: dict[int, str] = {}
    for key, value in names.items():
        if key not in ids:
            raise ValueError(f"names has id {key!r}, which is not a segment of {obj.name!r} (ids: {ids})")
        if not isinstance(value, str) or not value:
            raise ValueError(f"names[{key!r}] must be a non-empty name, not {value!r}")
        checked[int(key)] = value
    return checked


def separate(
    obj: bpy.types.Object,
    *,
    attribute: str = "segment",
    fill_holes: bool = True,
    names: Mapping[int, str] | None = None,
) -> list[bpy.types.Object]:
    """
    Split ``obj`` along its segments into one object per segment, ``<obj>_<name or id>``, with
    ``obj``'s transform, materials and collections; ``obj`` is kept as it is. Running it again
    replaces the meshes of the objects it made before.

    :param attribute: The integer face attribute holding the segments (``segment`` writes it).
    :param fill_holes: Cap each opening the split leaves (up to 256 edges round): fill it, relax
        its rim once, and triangulate the cap.
    :param names: Names for segment ids (``{1: "hair"}`` gives ``<obj>_hair``); others keep
        their id.
    :return: The objects, in order of segment id.
    :raises TypeError: If ``obj`` is not a mesh object, or ``fill_holes`` not a bool.
    :raises ValueError: If ``obj`` has no integer face attribute ``attribute``, for names of ids
        it does not have, a mesh without faces, or Edit Mode.
    """
    obj, mesh = mesh_object(obj)
    name = _attribute_arg(attribute)
    found = _int_attribute(mesh, name, create=False)
    if found is None:
        listed = [a.name for a in mesh.attributes
                  if a.data_type == 'INT' and a.domain == 'FACE' and not a.name.startswith(".")]
        raise ValueError(f"{obj.name!r} has no integer face attribute {name!r}: run segment first "
                         f"(integer face attributes: {', '.join(listed) or 'none'})")
    fill = flag("fill_holes", fill_holes)
    with_faces(obj, mesh)
    values = np.zeros(len(mesh.polygons), dtype=np.int32)
    found.data.foreach_get("value", values)
    ids = np.unique(values).tolist()
    titles = _names_arg(names, ids, obj)

    made: list[bpy.types.Object] = []
    created: list[bpy.types.Object] = []
    try:
        for value in ids:
            title = f"{obj.name}_{titles.get(value, value)}"
            part, new = _part_object(obj, title, _part_mesh(mesh, name, value, fill, title))
            made.append(part)
            if new:
                created.append(part)
    except BaseException:
        for part in created:
            data = part.data
            bpy.data.objects.remove(part)
            if isinstance(data, bpy.types.Mesh) and data.users == 0:
                bpy.data.meshes.remove(data)
        raise
    return made
