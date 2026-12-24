# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
What the person at Blender means by "this": the faces they selected, where they are looking from,
and what they circled, crossed out or drew an arrow to with Blender's Annotate tool.

``look`` tells all of it, with a picture from their own viewpoint; ``target`` gives the faces
meant, to work on. Neither changes the scene, and both work on a file without a window (the view
is the one saved in it). Notes are drawn with the Annotate tool, or the Show the AI panel's button,
and stay until ``clear_notes``.

Typical use, for "make this part rounder"::

    seen = agent.pointing.look(picture="/tmp/view.png")
    seen["summary"]        # "Edit Mode on Chair: 24 faces selected. Note 1: a red circle on Chair (31 faces)."
    for obj, faces in agent.pointing.target():
        ...                # faces: indices into obj.data.polygons
"""

from __future__ import annotations

__all__ = ("clear_notes", "look", "target")

import itertools
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from . import image, parts
from ._drawn_from import Seen, drawn_from, strokes_of
from ._eye import (
    Sight,
    View,
    by_part,
    find_view,
    flat_view,
    metres,
    past_view,
    pixels_of,
    see,
)
from ._links import components
from ._numbers import shown, whole
from ._result import returns
from ._strokes import Mark, inside, marks, resampled

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int32]
Bools = npt.NDArray[np.bool_]

_MOST_LISTED = 200  # indices, in what ``look`` returns
_MOST_OBJECTS = 40
_MOST_NOTES = 60
_MOST_VIEWS = 12  # viewpoints, for notes that were drawn from somewhere else
_ALL = 0.95  # of what shows of an object: a note round this much is about all of it
_ALIKE = 0.6  # the share of a stroke that must show in the view for it to be read there
_OWN_SIZE = 360  # pixels: the view a note is read in when it does not show in the person's own

_COLOURS: dict[str, tuple[float, float, float]] = {
    "red": (0.9, 0.1, 0.1), "orange": (1.0, 0.55, 0.05), "yellow": (0.95, 0.9, 0.1), "green": (0.1, 0.75, 0.15),
    "cyan": (0.1, 0.85, 0.9), "light blue": (0.4, 0.65, 0.85), "blue": (0.1, 0.25, 0.95), "purple": (0.55, 0.15, 0.85), "pink": (1.0, 0.45, 0.75),
    "white": (0.95, 0.95, 0.95), "grey": (0.5, 0.5, 0.5), "black": (0.05, 0.05, 0.05)}
_SELECTED = np.array((1.0, 0.55, 0.1))


# -- What is selected -----------------------------------------------------------------------------


@dataclass(eq=False)
class _Chosen:
    """What is selected of one object."""

    obj: bpy.types.Object
    element: str  # FACE, EDGE, VERT, POINT or BONE
    indices: Ints
    names: list[str] = field(default_factory=list[str])
    places: Floats | None = None  # where it is, in world space
    remembered: bool = False  # from the last time in Edit Mode


def _flags(items: Any, prop: str = "select") -> Bools:
    out = np.zeros(len(items), dtype=np.bool_)
    if len(items):
        items.foreach_get(prop, out)
    return out


def _world(obj: bpy.types.Object, mesh: bpy.types.Mesh) -> Floats:
    """The world places of a mesh's vertices: as posed where its modifiers keep them one for one."""
    co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    shape = evaluated.data
    source = shape if obj.mode != 'EDIT' and isinstance(shape, bpy.types.Mesh) \
        and len(shape.vertices) == len(mesh.vertices) else mesh
    source.vertices.foreach_get("co", co)
    matrix = np.array(cast(Any, evaluated.matrix_world), dtype=np.float64)
    return co.reshape(-1, 3).astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3]


def _of_mesh(obj: bpy.types.Object, *, remembered: bool) -> _Chosen | None:
    mesh = cast(bpy.types.Mesh, obj.data)
    faces = _flags(mesh.polygons)
    if remembered and (not faces.any() or faces.all()):
        return None  # nothing, or all of it as a new mesh has it: that is the object
    if faces.any():
        return _Chosen(obj, "FACE", np.flatnonzero(faces).astype(np.int32), remembered=remembered)
    if remembered:
        return None
    for element, items in (("EDGE", mesh.edges), ("VERT", mesh.vertices)):
        flags = _flags(items)
        if flags.any():
            return _Chosen(obj, element, np.flatnonzero(flags).astype(np.int32))
    return None


def _of_curve(obj: bpy.types.Object) -> _Chosen | None:
    data = cast(bpy.types.Curve, obj.data)
    names: list[str] = []
    places: list[tuple[float, float, float]] = []
    for k, spline in enumerate(data.splines):
        bezier = spline.type == 'BEZIER'
        points: Iterable[Any] = spline.bezier_points if bezier else spline.points
        for n, point in enumerate(points):
            if cast(Any, point).select_control_point if bezier else cast(Any, point).select:
                x, y, z = (obj.matrix_world @ point.co.to_3d())[:]
                names.append(f"spline {k}, point {n}")
                places.append((x, y, z))
    if not names:
        return None
    return _Chosen(obj, "POINT", np.arange(len(names), dtype=np.int32), names, np.array(places))


def _of_rig(obj: bpy.types.Object) -> _Chosen | None:
    rig = cast(bpy.types.Armature, obj.data)
    bones: list[Any] = [bone for bone in rig.edit_bones if bone.select] if obj.mode == 'EDIT' else \
        [bone for bone in cast(Any, obj.pose).bones if bone.select]
    if not bones:
        return None
    places = np.array([(obj.matrix_world @ end)[:] for bone in bones for end in (bone.head, bone.tail)])
    return _Chosen(obj, "BONE", np.arange(len(bones), dtype=np.int32), [bone.name for bone in bones], places)


def _objects() -> list[bpy.types.Object]:
    """The view layer's objects; it has a None for each just removed."""
    return [obj for obj in cast("Iterable[bpy.types.Object | None]", bpy.context.view_layer.objects) if obj is not None]


def _settle() -> None:
    """Edit Mode keeps its changes to itself: bring them to the objects' data."""
    for obj in _objects():
        if obj.mode == 'EDIT':
            _ = obj.update_from_editmode()


def _selection() -> list[_Chosen]:
    """What is selected inside objects: in the mode the person is in, else what faces the selected objects
    kept from the last time in Edit Mode."""
    layer = bpy.context.view_layer
    active = layer.objects.active
    mode = 'OBJECT' if active is None else active.mode
    found: list[_Chosen | None] = []
    if mode == 'OBJECT':
        found = [_of_mesh(obj, remembered=True) for obj in layer.objects.selected if obj.type == 'MESH']
        return [chosen for chosen in found if chosen is not None]
    for obj in [obj for obj in _objects() if obj.mode == mode and obj.type == cast(bpy.types.Object, active).type]:
        if obj.type == 'MESH' and (mode == 'EDIT' or cast(bpy.types.Mesh, obj.data).use_paint_mask):
            found.append(_of_mesh(obj, remembered=False))
        elif obj.type in {'CURVE', 'SURFACE'} and mode == 'EDIT':
            found.append(_of_curve(obj))
        elif obj.type == 'ARMATURE' and mode in {'EDIT', 'POSE'}:
            found.append(_of_rig(obj))
    return [chosen for chosen in found if chosen is not None]


def _rounded(values: Iterable[float], digits: int = 4) -> list[float]:
    return [round(float(value), digits) + 0.0 for value in values]


def _corner_faces(mesh: bpy.types.Mesh) -> tuple[Ints, Ints]:
    """The face and the vertex of every corner."""
    verts, totals = np.empty(len(mesh.loops), dtype=np.int32), np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", verts)
    mesh.polygons.foreach_get("loop_total", totals)
    return np.repeat(np.arange(len(totals), dtype=np.int32), totals), verts


def _faces_told(obj: bpy.types.Object, faces: Ints) -> dict[str, Any]:
    """The names of the parts and materials faces are of."""
    mesh = cast(bpy.types.Mesh, obj.data)
    told: dict[str, Any] = {}
    if parts.PART_ATTRIBUTE in mesh.attributes:
        # In Edit Mode a mesh keeps its attributes to itself: read a copy's.
        readable = cast(bpy.types.Mesh, mesh.copy()) if obj.mode == 'EDIT' else mesh
        try:
            ids, table = parts._read(readable)  # pyright: ignore[reportPrivateUsage]
        finally:
            if readable != mesh:
                bpy.data.meshes.remove(readable)
        told["parts"] = sorted({table[number][0] for number in np.unique(ids[faces]).tolist() if number in table})
    if len(mesh.materials):
        slots = np.empty(len(mesh.polygons), dtype=np.int32)
        mesh.polygons.foreach_get("material_index", slots)
        used = np.unique(np.clip(slots[faces], 0, len(mesh.materials) - 1)).tolist()
        told["materials"] = [material.name for slot in used if (material := mesh.materials[slot]) is not None]
    return told


def _selected_told(chosen: _Chosen) -> dict[str, Any]:
    """A selection as ``look`` returns it."""
    obj, indices = chosen.obj, chosen.indices
    told: dict[str, Any] = {"object": obj.name, "element": chosen.element, "count": len(indices),
                            "remembered": chosen.remembered}
    if chosen.names:
        told["names"] = chosen.names[:_MOST_LISTED]
    else:
        told["indices"] = indices[:_MOST_LISTED].tolist()
    places = chosen.places
    if places is None:
        mesh = cast(bpy.types.Mesh, obj.data)
        co = _world(obj, mesh)
        if chosen.element == "FACE":
            corner_face, corner_vert = _corner_faces(mesh)
            picked = np.zeros(len(mesh.polygons), dtype=np.bool_)
            picked[indices] = True
            of_them = picked[corner_face]
            verts, owners = corner_vert[of_them], corner_face[of_them]
            places = co[np.unique(verts)]
            following = np.roll(verts, -1)
            last = np.append(owners[1:] != owners[:-1], True)
            starts = np.concatenate(([0], np.flatnonzero(last)[:-1] + 1))
            following[last] = verts[starts]
            middle = places.mean(axis=0)
            area = 0.5 * np.cross(co[verts] - middle, co[following] - middle).sum(axis=0)
            each = np.zeros((len(mesh.polygons), 3))
            np.add.at(each, owners, 0.5 * np.cross(co[verts] - middle, co[following] - middle))
            told["area"] = round(float(np.linalg.norm(each, axis=1).sum()), 6)
            size = float(np.linalg.norm(area))
            told["normal"] = _rounded(area / size) if size > 0.05 * told["area"] else None
            # Faces hang together by the vertices they share: count the pieces.
            number = np.unique(np.concatenate([owners, verts + len(mesh.polygons)]), return_inverse=True)[1]
            pairs = np.column_stack([number[:len(owners)], number[len(owners):]])
            told["pieces"] = len(np.unique(components(int(number.max()) + 1, pairs)))
            told.update(_faces_told(obj, indices))
        elif chosen.element == "EDGE":
            ends = np.empty(2 * len(mesh.edges), dtype=np.int32)
            mesh.edges.foreach_get("vertices", ends)
            places = co[np.unique(ends.reshape(-1, 2)[indices])]
        else:
            places = co[indices]
    low, high = places.min(axis=0), places.max(axis=0)
    told["centre"], told["size"] = _rounded(0.5 * (low + high)), _rounded(high - low)
    return told


# -- Notes ----------------------------------------------------------------------------------------


@dataclass(eq=False)
class _Stroke:
    """One stroke of the Annotate tool."""

    colour: tuple[float, float, float]
    layer: str
    world: Floats | None  # where it was drawn on or by, n x 3; None for one on the screen
    screen: Floats | None  # percent of the view, from the bottom left
    seen: Seen | None  # the view it was drawn in, when known


@dataclass(eq=False)
class _Note:
    """A mark, and the view it is read in."""

    mark: Mark
    strokes: list[_Stroke]
    sight: Sight
    in_view: bool  # that is the person's view as it is now


def _strokes() -> list[_Stroke]:
    scene = bpy.context.scene
    assert scene is not None
    found: list[_Stroke] = []
    for layer, stroke in strokes_of(scene):
        co = np.empty(3 * len(stroke.points), dtype=np.float32)
        stroke.points.foreach_get("co", co)
        points = co.reshape(-1, 3).astype(np.float64)
        solid = stroke.display_mode == '3DSPACE'
        colour = cast("tuple[float, float, float]", tuple(layer.color[:3]))
        found.append(_Stroke(colour, layer.info, points if solid else None, None if solid else points[:, :2],
                             drawn_from(stroke)))
    return found


def _on_screen(stroke: _Stroke, view: View) -> Floats:
    """A stroke's points in a view's picture."""
    if stroke.world is not None:
        return view.project(stroke.world)[0]
    assert stroke.screen is not None
    low, high = np.array(((0.0, 0.0), (1.0, 1.0))) if view.frame is None else view.frame
    share = stroke.screen / 100.0
    return (low + np.column_stack([share[:, 0], 1.0 - share[:, 1]]) * (high - low)) * (view.width, view.height)


def _shows(stroke: _Stroke, sight: Sight) -> bool:
    """Whether most of a stroke is in the view and not behind anything."""
    if stroke.world is None:
        return True
    points, depth = sight.view.project(stroke.world)
    rows, columns = pixels_of(points)
    within = (rows >= 0) & (rows < sight.view.height) & (columns >= 0) & (columns < sight.view.width)
    if within.mean() < _ALIKE:
        return False
    surface = sight.depth[rows[within], columns[within]]
    slack = 0.01 * depth[within] + 3.0 * sight.view.pixel_size(float(np.median(depth[within])))
    return float((depth[within] <= surface + slack).sum()) / len(depth) >= _ALIKE


def _edge_on(points: Floats, view: View) -> bool:
    """Whether strokes that go round something are seen from the side, as a line."""
    seen = view.project(points)[0]
    if len(points) < 3 or not np.isfinite(seen).all():
        return False
    across, within = (np.linalg.svd(each - each.mean(axis=0), compute_uv=False) for each in (seen, points))
    return bool(across[1] < 0.12 * across[0] and within[1] > 0.4 * within[0])


def _ways(points: Floats, eye: Floats) -> list[Floats]:
    """The sides to look at strokes from: square on to them, on both sides; all round a straight one."""
    middle = points.mean(axis=0)
    _u, spread, axes = np.linalg.svd(points - middle, full_matrices=False) if len(points) > 2 else (0, np.zeros(3), np.eye(3))
    if spread[1] > 0.06 * max(float(spread[0]), 1e-9):
        ways = [axes[2], -axes[2]]
    else:
        along, side = axes[0], np.array((0.0, 0.0, 1.0)) if abs(axes[0][2]) < 0.9 else np.array((1.0, 0.0, 0.0))
        side = np.cross(along, side)
        side /= np.linalg.norm(side)
        other = np.cross(along, side)
        ways = [side * math.cos(turn) + other * math.sin(turn) for turn in np.arange(8) * math.pi / 4.0]
    return sorted(ways, key=lambda way: -float(way @ (eye - middle)))


def _own_sight(points: Floats, sight: Sight) -> tuple[Sight, bool]:
    """The best view of strokes that do not show in the person's, and whether they are on a surface in it."""
    low, high = points.min(axis=0), points.max(axis=0)
    centre = 0.5 * (low + high)
    radius = max(0.75 * float(np.linalg.norm(high - low)), 0.005)
    best: tuple[float, Sight] | None = None
    for way in _ways(points, sight.view.eye):
        near = 1.05 * float(((points - centre) @ way).max()) + 0.15 * radius
        own = see(flat_view(centre, way, radius, _OWN_SIZE, near=max(near, 0.01 * radius)), sight.cache)
        spots, depth = own.view.project(points)
        surface = own.depth[pixels_of(spots)]
        lies = float((np.abs(surface - depth) < 0.04 * radius).mean())
        if best is None or lies > best[0] + 0.05:
            best = lies, own
    assert best is not None
    if best[0] >= 0.5:
        return best[1], True
    # Round something, not on it: all of that thing, from the side it was more likely drawn from.
    return see(flat_view(centre, _ways(points, sight.view.eye)[0], radius, _OWN_SIZE, near=2.0 * radius), sight.cache), False


def _piles(strokes: Sequence[_Stroke], among: Iterable[int]) -> list[list[int]]:
    """Strokes (those numbered ``among``) in piles: one after another and close together is one note."""
    piles: list[list[int]] = []
    for k in among:
        points = cast(Floats, strokes[k].world)
        if piles and strokes[piles[-1][-1]].layer == strokes[k].layer:
            before = np.concatenate([cast(Floats, strokes[j].world) for j in piles[-1]])
            reach = float(np.linalg.norm(np.ptp(np.concatenate([before, points]), axis=0)))
            if reach < 1.6 * max(float(np.linalg.norm(np.ptp(before, axis=0))), float(np.linalg.norm(np.ptp(points, axis=0)))):
                piles[-1].append(k)
                continue
        piles.append([k])
    return piles


def _readings(strokes: Sequence[_Stroke], sight: Sight) -> list[tuple[list[int], Sight]]:
    """The strokes to read together, and the view to read each lot in: the one they were drawn in if known,
    else the person's as it is now if they show in it, else one square on to them."""
    view = sight.view
    theirs: list[int] = []
    past: list[tuple[Seen, list[int]]] = []
    unknown: list[int] = []
    current = view.seen
    for k, stroke in enumerate(strokes):
        if stroke.seen is not None and not stroke.seen.same(current):
            known = next((members for seen, members in past if seen.same(stroke.seen)), None)
            if known is None:
                past.append((stroke.seen, [k]))
            else:
                known.append(k)
        elif stroke.seen is not None or stroke.world is None:
            theirs.append(k)
        else:
            unknown.append(k)
    readings = [(members, see(past_view(seen, max(view.width, view.height)), sight.cache)) for seen, members in past[-_MOST_VIEWS:]]
    for pile in _piles(strokes, unknown):
        points = np.concatenate([cast(Floats, strokes[k].world) for k in pile])
        if all(_shows(strokes[k], sight) for k in pile) and not _edge_on(points, view):
            theirs += pile
            continue
        if len(readings) >= 2 * _MOST_VIEWS:
            continue
        own, lies = _own_sight(points, sight)
        flat = abs(float(own.view.direction @ view.direction)) > 0.9
        rows, columns = pixels_of(view.project(points)[0])
        within = (rows >= 0) & (rows < view.height) & (columns >= 0) & (columns < view.width)
        # Drawn on the plane of the 3D cursor, from here, inside or behind what it is about: read it from here.
        readings.append((pile, sight if not lies and flat and within.mean() >= _ALIKE else own))
    return [(sorted(theirs), sight), *readings] if theirs else readings


def _notes(sight: Sight) -> tuple[list[_Note], int]:
    """What is drawn, each mark in the view it reads best in, and how many strokes were too many to read."""
    strokes = _strokes()
    found: list[tuple[int, _Note]] = []
    readings = _readings(strokes, sight)
    for members, seen in readings:
        spots = [_on_screen(strokes[k], seen.view) for k in members]
        spots = [points[np.isfinite(points).all(axis=1)] for points in spots]
        kept = [(k, points) for k, points in zip(members, spots, strict=True) if len(points)]
        diagonal = math.hypot(seen.view.width, seen.view.height)
        for mark in marks([points for _k, points in kept], diagonal):
            of_it = [kept[n][0] for n in mark.strokes]
            found.append((of_it[0], _Note(mark, [strokes[k] for k in of_it], seen, seen is sight)))
    notes = [note for _first, note in sorted(found, key=lambda entry: entry[0])]
    unread = len(strokes) - sum(len(members) for members, _seen in readings)
    return notes[:_MOST_NOTES], unread + sum(len(note.strokes) for note in notes[_MOST_NOTES:])


@dataclass(frozen=True, eq=False)
class _Cover:
    """What an outline in the picture has of a part."""

    part: int
    faces: Ints  # as drawn
    share: float  # of the inside of the outline
    enclosed: float  # of what shows of the part
    within_a_face: bool

    @property
    def likely(self) -> float:
        """How likely the part is meant: a ring round a cup on a table may be mostly on the table."""
        return self.share ** 0.75 * (0.05 + self.enclosed)


def _covered(sight: Sight, outline: Floats) -> list[_Cover]:
    """What an outline in the picture goes round, the likeliest meant first."""
    view = sight.view
    low = np.clip(np.floor(outline.min(axis=0)), 0, (view.width - 1, view.height - 1)).astype(np.int64)
    high = np.clip(np.ceil(outline.max(axis=0)), 0, (view.width - 1, view.height - 1)).astype(np.int64)
    rows, columns = (axis.ravel() for axis in np.mgrid[low[1]:high[1] + 1, low[0]:high[0] + 1])
    within = inside(np.column_stack([columns + 0.5, rows + 0.5]), outline)
    rows, columns = rows[within], columns[within]
    if not len(rows):
        return []
    labels = sight.part[rows, columns]
    around = float(np.linalg.norm(high - low))
    found: list[_Cover] = []
    for part in np.unique(labels[labels >= 0]).tolist():
        here = labels == part
        share = float(here.mean())
        if share < 0.01:
            continue
        table = sight.table(part)
        count = len(table.materials)
        # Faces most of what shows of is inside ...
        triangles = sight.triangle[rows[here], columns[here]]
        of_all = np.bincount(table.faces[sight.triangle[sight.part == part]], minlength=count)
        of_these = np.bincount(table.faces[triangles], minlength=count)
        chosen = (of_these > 0) & (of_these >= 0.5 * of_all)
        # ... and the ones too small for a pixel of their own, by their middles.
        matrix = sight.parts[part].matrix
        middles = np.zeros((count, 3))
        for corner in range(3):
            np.add.at(middles, table.faces, table.positions[table.verts[:, corner]].astype(np.float64))
        middles /= 3.0 * np.maximum(np.bincount(table.faces, minlength=count), 1)[:, None]
        spots, depth = view.project(middles @ matrix[:3, :3].T + matrix[:3, 3])
        near = np.isfinite(spots).all(axis=1) & (spots >= low - 1).all(axis=1) & (spots <= high + 1).all(axis=1)
        near[near] = inside(spots[near], outline)
        r, c = pixels_of(spots[near])
        r, c = np.clip(r, 0, view.height - 1), np.clip(c, 0, view.width - 1)
        surface = sight.depth[r, c]
        slack = np.maximum(3.0 * view.pixel_size(float(np.median(depth[near]))), 0.01 * around
                           * view.pixel_size(float(np.median(depth[near])))) if near.any() else 0.0
        seen = np.zeros(count, dtype=np.bool_)
        seen[near] = (sight.part[r, c] == part) & (np.abs(depth[near] - surface) <= slack)
        chosen |= seen & (of_all == 0)
        one = not chosen.any()
        if one:
            chosen[int(of_these.argmax())] = True
        found.append(_Cover(part, np.flatnonzero(chosen).astype(np.int32), share, float(of_these.sum() / of_all.sum()), one))
    return sorted(found, key=lambda cover: -cover.likely)


def _meant(covers: Sequence[_Cover]) -> list[_Cover]:
    """The parts meant by an outline: the likeliest, and any about as likely."""
    return [cover for cover in covers if cover.likely >= 0.5 * covers[0].likely]


def _own(sight: Sight, part: int, drawn: Ints) -> Ints:
    """The object's own faces that faces of a part as drawn come from."""
    table, matrix = sight.table(part), sight.parts[part].matrix
    first = np.full(len(table.materials), 0, dtype=np.int64)
    first[table.faces[::-1]] = np.arange(len(table.faces))[::-1]
    places = table.positions[table.verts[first[drawn]]].astype(np.float64).mean(axis=1) @ matrix[:3, :3].T + matrix[:3, 3]
    own = sight.own_faces(part, drawn, places)
    return np.unique(own[own >= 0]).astype(np.int32)


def _point_told(sight: Sight, point: Floats) -> dict[str, Any] | None:
    """What is at a pixel: the object, its face, the place; None for nothing."""
    rows, columns = pixels_of(point.reshape(1, 2))
    part, face, places, normals = sight.at(rows, columns)
    if part[0] < 0:
        return None
    seen = sight.parts[int(part[0])]
    own = sight.own_faces(int(part[0]), face, places)
    return {"object": seen.owner.name, "face": int(own[0]) if own[0] >= 0 else None, "point": _rounded(places[0]),
            "normal": _rounded(normals[0])}


def _name_of(colour: Sequence[float]) -> str:
    given = np.asarray(colour[:3], dtype=np.float64)
    # By hue first: the tool's colours are often dark or pale ones.
    spread = float(np.ptp(given))
    if spread < 0.12:
        return "white" if given.mean() > 0.75 else "black" if given.mean() < 0.15 else "grey"
    pure = (given - given.min()) / spread
    names = [name for name in _COLOURS if name not in ("white", "grey", "black")]

    def off(name: str) -> float:
        known = np.array(_COLOURS[name])
        return float(np.linalg.norm((known - known.min()) / np.ptp(known) - pure)) + 0.4 * abs(
            float(known.min()) - float(given.min()))
    return min(names, key=off)


def _note_told(number: int, note: _Note, view: View) -> dict[str, Any]:
    """A note as ``look`` returns it."""
    mark, sight = note.mark, note.sight
    told: dict[str, Any] = {"number": number, "kind": mark.kind, "colour": _name_of(note.strokes[0].colour),
                            "layer": note.strokes[0].layer, "in_view": note.in_view}
    if note.in_view:
        drawn = np.concatenate([_on_screen(stroke, view) for stroke in note.strokes])
        drawn = np.clip(drawn[np.isfinite(drawn).all(axis=1)], 0, (view.width, view.height))
        told["box"] = [*np.floor(drawn.min(axis=0)).astype(int).tolist(), *np.ceil(drawn.max(axis=0)).astype(int).tolist()]
    if mark.outline is not None:
        covered = _covered(sight, mark.outline)
        told["on"] = []
        meant = _meant(covered)
        for cover in covered[:_MOST_OBJECTS]:
            seen = sight.parts[cover.part]
            own = _own(sight, cover.part, cover.faces)
            entry: dict[str, Any] = {"object": seen.owner.name, "meant": cover in meant, "share": round(cover.share, 3),
                                     "enclosed": round(cover.enclosed, 3), "count": len(own),
                                     "faces": own[:_MOST_LISTED].tolist(), "within_a_face": cover.within_a_face}
            if seen.source is not None and seen.source != seen.owner:
                entry["copy_of"] = seen.source.name
            if seen.source is not None and len(own):
                entry.update(_faces_told(seen.source, own))
            told["on"].append(entry)
        if covered:
            middle = _point_told(sight, 0.5 * (mark.outline.min(axis=0) + mark.outline.max(axis=0)))
            rows, columns = np.nonzero(sight.part == covered[0].part)
            within = inside(np.column_stack([columns + 0.5, rows + 0.5]).astype(np.float64), mark.outline)
            _part, _face, places, normals = sight.at(rows[within], columns[within])
            told["centre"] = _rounded(np.median(places, axis=0))
            facing = normals.mean(axis=0)
            told["normal"] = _rounded(facing / max(float(np.linalg.norm(facing)), 1e-9))
            told["middle"] = middle
            told["size"] = round(metres(sight.view, mark.outline, float(np.median(sight.depth[rows[within], columns[within]]))), 4)
        return told
    path = cast(Floats, mark.path)
    told["from"], told["to"] = _point_told(sight, path[0]), _point_told(sight, path[-1])
    if mark.kind == "ARROW" and told["to"] is None:
        told["to"] = _ahead(sight, path)
    along = resampled(path, 12) if len(path) > 1 else path
    _part, _face, places, _normals = sight.at(*pixels_of(along))
    told["path"] = [_rounded(place) for place in places if np.isfinite(place).all()]
    return told


def _ahead(sight: Sight, path: Floats) -> dict[str, Any] | None:
    """What an arrow that stops short of things points to: the first thing on, up to its own length."""
    way = path[-1] - path[-max(2, len(path) // 3)]
    long = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    way /= max(float(np.linalg.norm(way)), 1e-9)
    for step in np.arange(2.0, max(long, 40.0), 2.0):
        told = _point_told(sight, path[-1] + way * step)
        if told is not None:
            return told
    return None


# -- The picture ----------------------------------------------------------------------------------


def _colour_of(material: bpy.types.Material | None) -> Floats:
    if material is None:
        return np.array((0.6, 0.6, 0.6))
    tree = material.node_tree
    shader = None if tree is None else next((node for node in tree.nodes if node.type == 'BSDF_PRINCIPLED'), None)
    base = None if shader is None else shader.inputs.get("Base Color")
    if base is not None and not base.is_linked:
        return np.array(cast(Any, base).default_value[:3], dtype=np.float64)
    return np.array(material.diffuse_color[:3], dtype=np.float64)


def _line(top: npt.NDArray[np.float32], points: Floats, width: float, colour: Sequence[float] | Floats) -> None:
    """Draw a line through points on a picture (top row first), in place."""
    if not np.isfinite(points).any():
        return
    points = points[np.isfinite(points).all(axis=1)]
    pieces = [points[:1]]
    for a, b in itertools.pairwise(points):
        steps = min(math.ceil(float(np.linalg.norm(b - a))), 4096)
        pieces.append(a + (b - a) * (np.arange(1, steps + 1) / max(steps, 1))[:, None])
    dots = np.unique(np.round(np.concatenate(pieces)), axis=0)
    reach = np.arange(-math.ceil(width), math.ceil(width) + 1)
    x, y = (axis.ravel() for axis in np.meshgrid(reach, reach))
    disc = np.column_stack([x, y])[x * x + y * y <= 0.25 * width * width + 0.5]
    spots = (dots[:, None] + disc[None]).reshape(-1, 2).astype(np.int64)
    within = (spots >= 0).all(axis=1) & (spots[:, 0] < top.shape[1]) & (spots[:, 1] < top.shape[0])
    top[spots[within, 1], spots[within, 0], :3] = np.asarray(colour[:3], dtype=np.float32)


def _drawn(sight: Sight, selection: Sequence[_Chosen], notes: Sequence[_Note]) -> npt.NDArray[np.float32]:
    """The person's view as a picture, top row first: what is selected in orange, and the notes numbered."""
    view = sight.view
    rows, columns = np.nonzero(sight.part >= 0)
    part, face, places, normals = sight.at(rows, columns)
    colours = np.zeros((len(rows), 3))
    picked = np.zeros(len(rows), dtype=np.bool_)
    chosen = {entry.obj.session_uid: entry.indices for entry in selection if entry.element == "FACE"}
    for k, here in by_part(part):
        table, seen = sight.table(k), sight.parts[k]
        palette = np.array([_colour_of(material) for material in table.slots] or [(0.6, 0.6, 0.6)])
        colours[here] = palette[np.clip(table.materials[face[here]], 0, len(palette) - 1)]
        indices = None if seen.source is None else chosen.get(seen.source.session_uid)
        if indices is not None:
            picked[here] = np.isin(sight.own_faces(k, face[here], places[here]), indices)
    light = view.view_to_world[:3, :3] @ (np.array((-0.4, 0.55, 0.75)) / np.linalg.norm((-0.4, 0.55, 0.75)))
    toward = view.view_to_world[:3, 2]
    facing = np.where(np.einsum("nk,k->n", normals, toward)[:, None] < 0.0, -normals, normals)
    shade = 0.32 + 0.68 * np.clip(facing @ light, 0.0, 1.0)
    colours = np.clip(colours, 0.0, 1.0) ** (1.0 / 2.2) * shade[:, None]
    colours[picked] = 0.35 * colours[picked] + 0.65 * _SELECTED * shade[picked, None]

    top = np.empty((view.height, view.width, 4), dtype=np.float32)
    top[...] = (0.2, 0.2, 0.21, 1.0)
    top[rows, columns, :3] = colours
    owners = np.array([seen.owner.session_uid for seen in sight.parts] or [0])
    ids = np.where(sight.part >= 0, owners[sight.part], -1)
    edge = np.zeros(ids.shape, dtype=np.bool_)
    edge[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    edge[1:] |= ids[1:] != ids[:-1]
    top[edge, :3] *= 0.45
    active = bpy.context.view_layer.objects.active
    if active is None or active.mode == 'OBJECT':  # whole objects: their outline
        whole_ones = np.isin(ids, [obj.session_uid for obj in bpy.context.view_layer.objects.selected])
        around = whole_ones.copy()
        for step in (1, 2):
            around[step:] |= whole_ones[:-step]
            around[:-step] |= whole_ones[step:]
            around[:, step:] |= whole_ones[:, :-step]
            around[:, :-step] |= whole_ones[:, step:]
        top[around & ~whole_ones, :3] = _SELECTED
    for entry in selection:
        if entry.element == "BONE" and entry.places is not None:
            for ends in entry.places.reshape(-1, 2, 3)[:_MOST_LISTED]:
                _line(top, view.project(ends)[0], 4.0, _SELECTED)
        elif entry.element != "FACE":
            _draw_elements(top, view, entry)

    size = max(15, round(0.022 * max(view.width, view.height)))
    numbers: list[tuple[int, Floats]] = []
    for number, note in enumerate(notes, 1):
        lines = [_on_screen(stroke, view) for stroke in note.strokes]
        for width, tint in ((6.0, (0.02, 0.02, 0.02)), (3.0, note.strokes[0].colour)):
            if width > 3.0 and sum(tint) < 0.3:
                tint = (0.95, 0.95, 0.95)
            for points in lines:
                _line(top, points, width, tint)
        every = np.concatenate(lines)
        if np.isfinite(every).any():
            on_view = every[np.isfinite(every).all(axis=1)]
            # An arrow's number at its tail, away from what it points to; others' at the upper left.
            first = 0 if note.mark.path is not None else int(np.argmin(on_view[:, 0] + on_view[:, 1]))
            numbers.append((number, on_view[first]))
    for number, spot in numbers:
        x = int(np.clip(spot[0] - 1.2 * size, 0, view.width - 1.4 * size))
        y = int(np.clip(spot[1] - 1.2 * size, 0, view.height - 1.4 * size))
        wide = round(size * (0.65 * len(str(number)) + 0.5))
        top[y:y + round(1.3 * size), x:x + wide, :3] = (0.02, 0.02, 0.02)
        top = image.text(top, str(number), (x + round(0.25 * size), y), origin="TOP", size_px=size)
    return top


def _draw_elements(top: npt.NDArray[np.float32], view: View, chosen: _Chosen) -> None:
    """Draw selected edges, vertices or points on a picture."""
    if chosen.element == "EDGE":
        mesh = cast(bpy.types.Mesh, chosen.obj.data)
        ends = np.empty(2 * len(mesh.edges), dtype=np.int32)
        mesh.edges.foreach_get("vertices", ends)
        spots = view.project(_world(chosen.obj, mesh)[ends.reshape(-1, 2)[chosen.indices[:20 * _MOST_LISTED]]].reshape(-1, 3))[0]
        for pair in spots.reshape(-1, 2, 2):
            _line(top, pair, 3.0, _SELECTED)
        return
    places = chosen.places if chosen.places is not None else _world(
        chosen.obj, cast(bpy.types.Mesh, chosen.obj.data))[chosen.indices]
    for spot in view.project(places[:20 * _MOST_LISTED])[0]:
        _line(top, spot.reshape(1, 2), 7.0, _SELECTED)


# -- Together -------------------------------------------------------------------------------------


def _view_told(sight: Sight) -> dict[str, Any]:
    view = sight.view
    names = sorted({seen.owner.name for seen in sight.parts})
    number = {name: k for k, name in enumerate(names)}
    rows, columns = np.nonzero(sight.part >= 0)
    owners = np.array([number[seen.owner.name] for seen in sight.parts] or [0], dtype=np.int32)[sight.part[rows, columns]]
    shares: dict[str, int] = {}
    boxes: dict[str, list[int]] = {}
    largest = sorted(by_part(owners), key=lambda entry: -len(entry[1]))
    for k, here in largest[:_MOST_OBJECTS]:
        shares[names[k]] = len(here)
        r, c = rows[here], columns[here]
        boxes[names[k]] = [int(c.min()), int(r.min()), int(c.max()) + 1, int(r.max()) + 1]
    return {"from": view.origin, "live": not bpy.app.background and view.origin != "OVERVIEW",
            "eye": _rounded(view.eye), "direction": _rounded(view.direction), "up": _rounded(view.view_to_world[:3, 1]),
            "perspective": view.perspective, "lens": None if view.lens is None else round(view.lens, 2),
            "looking_at": _point_told(sight, np.array((0.5 * view.width, 0.5 * view.height))),
            "objects": [{"object": name, "share": round(shares[name] / sight.part.size, 4), "box": boxes[name]} for name in boxes],
            "more_objects": len(largest) - len(boxes), "not_drawn": sight.left_out}


def _extent(entry: dict[str, Any]) -> str:
    """How much of an object a note is on."""
    if entry["enclosed"] >= _ALL:
        return "all of it"
    return "within one face" if entry["within_a_face"] else f"{entry['count']} face{'' if entry['count'] == 1 else 's'}"


def _summary(mode: str, selected: Sequence[str], selection: Sequence[dict[str, Any]], notes: Sequence[dict[str, Any]],
             view: dict[str, Any]) -> str:
    """All of it in words."""
    said: list[str] = []
    active = bpy.context.view_layer.objects.active
    if mode != 'OBJECT' and active is not None:
        said.append(f"{mode.replace('_', ' ').title()} Mode on {active.name}"
                    + ("." if selection else ", nothing selected."))
    elif selected:
        named = ", ".join(selected[:6]) + (f" and {len(selected) - 6} more" if len(selected) > 6 else "")
        said.append(f"Selected: {named}.")
    else:
        said.append("No object selected.")
    names = {"FACE": "face", "EDGE": "edge", "VERT": "vertex", "POINT": "point", "BONE": "bone"}
    for entry in selection:
        count, name = entry["count"], names[entry["element"]]
        many = name if count == 1 else "vertices" if name == "vertex" else f"{name}s"
        when = " from the last time in Edit Mode" if entry["remembered"] else ""
        where = f" (of {', '.join(entry['parts'][:4])})" if entry.get("parts") else ""
        said.append(f"{count} {many} of {entry['object']} selected{when}{where}.")
    for note in notes:
        what = f"Note {note['number']}: {'an' if note['colour'] == 'orange' else 'a'} {note['colour']} {note['kind'].lower()}"
        if note["kind"] in ("ARROW", "LINE", "CURVE", "DOT"):
            start, end = (None if note[key] is None else note[key]["object"] for key in ("from", "to"))
            if note["kind"] == "DOT" or start == end:
                what += f" on {end}" if end else " in empty space"
            else:
                what += f" from {start or 'empty space'} to {end or 'empty space'}"
        elif note["on"]:
            what += " on " + " and ".join(f"{entry['object']} ({_extent(entry)})" for entry in note["on"][:4] if entry["meant"])
        else:
            what += " in empty space"
        said.append(what + (" (read it in the picture)." if note["kind"] == "WRITING" and note["in_view"] else
                            "." if note["in_view"] else ", drawn from another side."))
    if view["looking_at"] is not None and not selection and not notes:
        said.append(f"In the middle of the view: {view['looking_at']['object']}.")
    return " ".join(said)


@returns("summary", "mode", "active", "selected", "selection", "notes", "unread_strokes", "view", "cursor", "picture",
         nested={"selection": ("object", "element", "count", "remembered", "centre", "size", "indices?", "names?", "area?",
                               "normal?", "pieces?", "parts?", "materials?"),
                 "notes": ("number", "kind", "colour", "layer", "in_view", "box?", "on?", "centre?", "normal?", "middle?",
                           "size?", "from?", "to?", "path?"),
                 "view": ("from", "live", "eye", "direction", "up", "perspective", "lens", "looking_at", "objects",
                          "more_objects", "not_drawn")})
def look(picture: str | Path | None = None, *, size: int = 1024) -> dict[str, Any]:
    """
    What the person has selected, sees and has drawn, in names, face indices and world space.

    :param picture: Write what their 3D view shows to this PNG: the selection in orange, each note
        as they drew it with its number.
    :param size: The picture's longer side in pixels, 256 to 2048 (notes and faces are found at
        this size, with or without a picture).
    :return:
        - ``summary``: all of it in a few sentences.
        - ``mode``, ``active`` and ``selected`` (objects' names; the active one None without one).
        - ``selection``: per object with something selected in it, ``element`` (FACE, EDGE, VERT,
          POINT or BONE), ``count``, up to 200 ``indices`` (into the object's own mesh; ``target``
          gives all) or ``names``, ``centre``, ``size`` (along x, y and z) and for faces ``area``,
          ``normal`` (None when they face all ways), ``pieces``, ``parts`` and ``materials``.
          ``remembered``: they are in Object Mode, and these are the faces left selected from the
          last time in Edit Mode, which may be long ago.
        - ``notes``: what is drawn, in the order it was. ``kind``: CIRCLE, SCRIBBLE, CROSS or
          WRITING, with what each is ``on``, the likeliest first (``object``, ``meant``: not just
          behind it, ``share`` of the inside, ``enclosed``: how much of what shows of the object is
          inside, ``faces``, ``parts`` ...; ``within_a_face`` when it is smaller than the face), its ``centre``, ``normal``, ``size``
          in metres and what is at its ``middle``; or ARROW, LINE, CURVE or DOT, with what it goes
          ``from`` and ``to`` (None for nothing) and its ``path`` over the surfaces. ``box`` is where it
          is in the picture (left, top, right, bottom); a note with ``in_view`` false was drawn
          from somewhere else, and was read from there.
        - ``view``: ``from`` (VIEWPORT, CAMERA, or OVERVIEW when there is neither), ``live`` (a
          person is there, not a file without a window), the ``eye``, ``direction`` and ``up``,
          what it is ``looking_at`` in the middle, and the ``objects`` in it, the largest first.
        - ``cursor``: the 3D cursor. ``picture``: the file written, or None.
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For a size out of range.
    """
    size = whole(size, "size", low=256, high=2048)
    if picture is not None and not isinstance(cast(object, picture), str | Path):
        raise TypeError(f"picture must be a path, not {shown(picture)}")
    scene, layer = bpy.context.scene, bpy.context.view_layer
    assert scene is not None
    _settle()
    selection = _selection()
    sight = see(find_view(size))
    notes, unread = _notes(sight)
    drawn = None if picture is None else _drawn(sight, selection, notes)
    selection_told = [_selected_told(chosen) for chosen in selection]
    notes_told = [_note_told(number, note, sight.view) for number, note in enumerate(notes, 1)]
    view_told = _view_told(sight)
    active = layer.objects.active
    mode = 'OBJECT' if active is None else active.mode
    selected = [obj.name for obj in layer.objects.selected]
    written = None if picture is None or drawn is None else str(image.write(picture, drawn, origin="TOP"))
    return {"summary": _summary(mode, selected, selection_told, notes_told, view_told), "mode": mode,
            "active": None if active is None else active.name, "selected": selected, "selection": selection_told,
            "notes": notes_told, "unread_strokes": unread, "view": view_told, "cursor": _rounded(scene.cursor.location), "picture": written}


def target(note: int | None = None) -> list[tuple[bpy.types.Object, Ints]]:
    """
    The faces the person means by "this": those selected in Edit Mode (or by a paint mask); else what
    their notes are on; else the faces the selected objects kept from Edit Mode; else what is in
    the middle of their view.

    :param note: The faces of this note alone (its ``number`` in ``look``).
    :return: Per object, the object and all the faces' indices into its own mesh, sorted. A note
        gives the faces inside it of what it is round or on (not of what is behind that), all of an
        object that is wholly inside; an arrow, the face it points to. Empty when there is nothing there.
    :raises TypeError: For a ``note`` that is not a whole number.
    :raises ValueError: For a ``note`` there is not.
    """
    _settle()
    if note is None:
        selection = [(chosen.obj, chosen.indices) for chosen in _selection()
                     if chosen.element == "FACE" and not chosen.remembered]
        if selection:
            return selection
    sight = see(find_view(1024))
    notes, _unread = _notes(sight)
    if note is not None:
        number = whole(note, "note", low=1)
        if number > len(notes):
            raise ValueError(f"note: there is no note {number}; there {'is 1' if len(notes) == 1 else f'are {len(notes)}'}")
        notes = [notes[number - 1]]
    found: dict[int, tuple[bpy.types.Object, list[Ints]]] = {}

    def add(obj: bpy.types.Object | None, faces: Ints) -> None:
        if obj is not None and len(faces):
            found.setdefault(obj.session_uid, (obj, []))[1].append(faces)

    for entry in notes:
        if entry.mark.outline is not None:
            for cover in _meant(_covered(entry.sight, entry.mark.outline)):
                source = entry.sight.parts[cover.part].source
                if source is not None and source.type == 'MESH' and cover.enclosed >= _ALL:
                    add(source, np.arange(len(cast(bpy.types.Mesh, source.data).polygons), dtype=np.int32))
                else:
                    add(source, _own(entry.sight, cover.part, cover.faces))
            continue
        end = _point_told(entry.sight, cast(Floats, entry.mark.path)[-1])
        if end is None and entry.mark.kind == "ARROW":
            end = _ahead(entry.sight, cast(Floats, entry.mark.path))
        if end is not None and end["face"] is not None:
            add(bpy.data.objects[end["object"]], np.array([end["face"]], dtype=np.int32))
    if not found and note is None:
        for chosen in _selection():
            add(chosen.obj, chosen.indices if chosen.element == "FACE" else np.empty(0, dtype=np.int32))
    if not found and note is None:
        view = sight.view
        part, face, places, _normals = sight.at(np.array([view.height // 2]), np.array([view.width // 2]))
        if part[0] >= 0:
            own = sight.own_faces(int(part[0]), face, places)
            add(sight.parts[int(part[0])].source, own[own >= 0])
    return [(obj, np.unique(np.concatenate(faces)).astype(np.int32)) for obj, faces in found.values()]


def clear_notes() -> int:
    """
    Rub out every annotation shown in the scene, once what they ask for is done. Hidden layers and the
    Measure tool's rulers stay.

    :return: How many strokes there were.
    """
    scene = bpy.context.scene
    notes = None if scene is None else scene.annotation
    count = 0
    for layer in () if notes is None else notes.layers:
        if layer.annotation_hide or layer.is_ruler:
            continue
        for frame in layer.frames:
            for stroke in list(frame.strokes):
                frame.strokes.remove(stroke)
                count += 1
    return count
