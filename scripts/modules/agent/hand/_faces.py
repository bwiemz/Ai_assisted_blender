# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Steps of ``agent.hand.do`` that work on the faces and edges the picture shows: pull out, set in, cut, round off,
delete, give a thickness or a colour, and cut one form with another."""

from __future__ import annotations

__all__ = ("edges", "faces", "fewer", "merge", "slice_", "surface")

import math
from collections.abc import Callable, Sequence
from itertools import pairwise, product
from typing import Any, cast

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Vector
from mathutils.kdtree import KDTree

from .. import sculpt as _sculpt
from .. import uv
from .._links import components
from .._numbers import number, shown, whole
from .._outline import OUTLINE_MODIFIER
from .._strokes import inside
from ..retopo import quad_remesh
from ..schema import suggest
from ._carry import carried, is_pictured
from ._eyes import things
from ._form import offset, take_over
from ._layout import lay_out
from ._paint import new_material, own_material, pixel_sizes, shell_of, shows_at
from ._picture import base_socket
from ._place import taken_out
from ._pose import posed, tied_as
from ._work import (
    LAID_OUT,
    Work,
    check_colour,
    flips,
    linear,
    path_arg,
    resampled,
    symmetry,
)

Floats = npt.NDArray[np.float64]
Bools = npt.NDArray[np.bool_]

FACE_OPS = ("EXTRUDE", "INSET", "DELETE", "FLIP", "SMOOTH", "FLAT", "COLOUR", "COVER", "SEPARATE", "DISSOLVE", "SUBDIVIDE", "SCALE")
EDGE_OPS = ("BEVEL", "SHARP", "CREASE", "SEAM", "DISSOLVE", "LOOP", "FILL", "COLLAPSE", "CLEAR", "EVEN")
SURFACE_OPS = ("SMOOTH", "FLAT", "SUBSURF", "SHELL", "MIRROR", "APPLY", "UNWRAP", "RELAX", "REDUCE", "QUADS")
MERGE_OPS = ("JOIN", "FUSE", "CUT", "INTERSECT")


def _one_of(value: object, arg: str, options: Sequence[str]) -> str:
    if not isinstance(value, str) or value.upper() not in options:
        raise ValueError(f"{arg} must be one of {', '.join(options)}, not {shown(value)}{suggest(str(value).upper(), options)}")
    return value.upper()


# -- Choosing -------------------------------------------------------------------------------------


def _chosen_faces(work: Work, obj: bpy.types.Object, at: object, area: object, path: object, width: float, *, through: bool) -> Bools:
    """Which of an object's own faces pixels, an outline or a stroke are on."""
    mesh = cast(bpy.types.Mesh, obj.data)
    out = np.zeros(len(mesh.polygons), dtype=np.bool_)
    if sum(entry is not None for entry in (at, area, path)) != 1:
        raise ValueError("choose faces with one of 'at' (pixels), 'area' (an outline round them), 'path' (a stroke over them) or 'all': true")
    sight = work.sight
    if at is not None:
        spots = path_arg(at, "at")
        snapped = work.snapped(spots, obj, 6)
        if not np.isfinite(snapped).all():
            missed = spots[~np.isfinite(snapped).all(axis=1)][0]
            raise ValueError(f"at: {obj.name!r} does not show at [{missed[0]:g}, {missed[1]:g}]")
        rows, columns = np.floor(snapped[:, 1]).astype(np.int64), np.floor(snapped[:, 0]).astype(np.int64)
        work.marks.append(spots)
        return _own(work, rows, columns, out)
    now, carries = posed(work, obj, mesh)
    if carries is None:
        mesh_centres = np.empty(3 * len(mesh.polygons), dtype=np.float32)
        mesh.polygons.foreach_get("center", cast(Any, mesh_centres))
        matrix = np.array(cast(Any, obj.matrix_world), dtype=np.float64)
        centres = mesh_centres.reshape(-1, 3).astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
    else:
        centres = np.array([now[list(face.vertices)].mean(axis=0) for face in mesh.polygons])
    if area is not None:
        line = path_arg(area, "area", least=3)
        work.marks.append(np.concatenate([line, line[:1]]))

        def within(spots: Floats) -> Bools:
            return inside(spots, cast(Any, line))
    else:
        line, _along = resampled(path_arg(path, "path"), 2.0)
        reach = 0.5 * number(width, "width", low=1.0, high=4000.0)
        work.marks.append(line)

        def within(spots: Floats) -> Bools:
            away = np.full(len(spots), np.inf)
            for point in line:
                away = np.minimum(away, np.hypot(*(spots - point).T))
            return away <= reach
    if through:
        spots, _depths = work.view.project(centres)
        return within(np.nan_to_num(spots, nan=-1e9))
    rows, columns = np.nonzero(work.parts_of(obj))
    centres_ = cast(Any, np.column_stack([columns + 0.5, rows + 0.5]))
    under = within(centres_)
    if not under.any():
        raise ValueError(f"nothing of {obj.name!r} shows there")
    part = sight.part[rows, columns]
    total, taken = np.zeros(len(out)), np.zeros(len(out))
    for k in np.unique(part).tolist():
        here = part == k
        _p, face, places, _n = sight.at(rows[here], columns[here])
        own = sight.own_faces(k, face, places)
        good = own >= 0
        total += np.bincount(own[good], minlength=len(out))
        taken += np.bincount(own[good & under[here]], minlength=len(out))
    # A face is meant when most of what shows of it is inside, or when it is so small that a stroke covers it.
    return taken > (0.5 if area is not None else 0.25) * np.maximum(total, 1.0)


def _own(work: Work, rows: npt.NDArray[np.int64], columns: npt.NDArray[np.int64], out: Bools) -> Bools:
    part, face, places, _normals = work.sight.at(rows, columns)
    for k in np.unique(part).tolist():
        if k >= 0:
            own = work.sight.own_faces(k, face[part == k], places[part == k])
            out[own[own >= 0]] = True
    return out


def _grown(mesh: bpy.types.Mesh, chosen: Bools, grow: int, like: str | None) -> Bools:
    """The faces round chosen ones too: ``grow`` rings, or all that are joined to them (ISLAND) or lie flat with them."""
    if like is None and not grow:
        return chosen
    count = len(mesh.polygons)
    totals, verts = np.empty(count, dtype=np.int32), np.empty(len(mesh.loops), dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", totals)
    face = np.repeat(np.arange(count), totals)
    if like is None:
        mesh.loops.foreach_get("vertex_index", verts)
        for _round in range(abs(grow)):
            touched = np.zeros(len(mesh.vertices), dtype=np.bool_)
            state = chosen if grow > 0 else ~chosen
            touched[verts[state[face]]] = True
            wider = np.zeros(count, dtype=np.bool_)
            wider[face[touched[verts]]] = True
            chosen = wider if grow > 0 else ~wider
        return chosen
    mesh.loops.foreach_get("edge_index", verts)
    order = np.argsort(verts, kind="stable")
    pair = verts[order[1:]] == verts[order[:-1]]
    a, b = face[order[1:][pair]], face[order[:-1][pair]]
    if like == "FLAT":
        normals = np.empty(3 * count, dtype=np.float32)
        mesh.polygons.foreach_get("normal", cast(Any, normals))
        n = normals.reshape(-1, 3)
        flat = np.einsum("nk,nk->n", n[a], n[b]) > math.cos(math.radians(8.0))
        a, b = a[flat], b[flat]
    chosen = chosen.copy()
    while True:
        more = chosen.copy()
        more[b[chosen[a]]] = True
        more[a[chosen[b]]] = True
        if (more == chosen).all():
            return chosen
        chosen = more


def _edges_near(work: Work, obj: bpy.types.Object, path: object, near: float, *, through: bool, loops: bool) -> Bools:
    """Which of an object's own edges run along a line drawn on it."""
    mesh = cast(bpy.types.Mesh, obj.data)
    line, _along = resampled(path_arg(path, "path"), 2.0)
    work.marks.append(line)
    ends = np.empty(2 * len(mesh.edges), dtype=np.int32)
    mesh.edges.foreach_get("vertices", ends)
    ends = ends.reshape(-1, 2)
    world = work.world(obj, mesh)
    spots, depths = work.view.project(world)
    a, b = np.nan_to_num(spots[ends[:, 0]], nan=1e9), np.nan_to_num(spots[ends[:, 1]], nan=1e9)
    if through:
        shows = np.ones(len(ends), dtype=np.bool_)
    else:
        slack = 4.0 * np.broadcast_to(np.asarray(pixel_sizes(work.view, depths)), depths.shape)
        seen = shows_at(work, obj, spots, depths, slack + shell_of(obj))
        shows = seen[ends[:, 0]] & seen[ends[:, 1]]
    reach = number(near, "near", low=0.5, high=500.0)
    middle, half = 0.5 * (a + b), 0.5 * np.linalg.norm(b - a, axis=1)
    out = np.zeros(len(ends), dtype=np.bool_)
    way = np.gradient(line, axis=0) if len(line) > 1 else np.zeros((1, 2))
    for k in np.flatnonzero(shows & (half < 1e8)):
        gap = np.linalg.norm(line - middle[k], axis=1)
        if gap.min() > reach + half[k]:
            continue
        along = b[k] - a[k]
        length = max(float(np.linalg.norm(along)), 1e-9)
        t = np.clip(((line - a[k]) @ along) / length ** 2, 0.0, 1.0)
        away = np.linalg.norm(line - a[k] - t[:, None] * along, axis=1)
        nearest = int(away.argmin())
        if away[nearest] > reach:
            continue
        drawn = way[nearest]
        size = float(np.linalg.norm(drawn))
        out[k] = size < 1e-9 or abs(float(drawn @ along)) > 0.75 * size * length
    if not out.any():
        raise ValueError(f"path: no edge of {obj.name!r} runs along it within {reach:g} pixels (wire: true in look shows them)")
    if loops:
        out = _whole_loops(mesh, out)
    return out


def _whole_loops(mesh: bpy.types.Mesh, chosen: Bools) -> Bools:
    """The whole edge loops that chosen edges are part of."""
    graph = bmesh.new()
    try:
        graph.from_mesh(mesh)
        graph.edges.ensure_lookup_table()
        out = chosen.copy()
        for k in np.flatnonzero(chosen).tolist():
            for end in graph.edges[k].verts:
                edge, vert = graph.edges[k], end
                while len(vert.link_edges) == 4:
                    faces_ = set(edge.link_faces)
                    onward = next((other for other in vert.link_edges if other is not edge and not faces_ & set(other.link_faces)), None)
                    if onward is None or out[onward.index]:
                        break
                    out[onward.index] = True
                    edge, vert = onward, onward.other_vert(vert)
        return out
    finally:
        graph.free()


# -- Changing -------------------------------------------------------------------------------------


def _graph(work: Work, obj: bpy.types.Object, change: Callable[[bmesh.types.BMesh], None], *, topology: bool = True) -> None:
    """Change a mesh in place through bmesh."""
    mesh = work.editable(obj)
    if topology and mesh.shape_keys is not None:
        raise ValueError(f"{obj.name!r} has shape keys: its faces cannot be changed without breaking them")
    graph = bmesh.new()
    try:
        graph.from_mesh(mesh)
        graph.verts.ensure_lookup_table()
        graph.edges.ensure_lookup_table()
        graph.faces.ensure_lookup_table()
        change(graph)
        graph.normal_update()
        graph.to_mesh(mesh)
    finally:
        graph.free()
    mesh.update()
    work.touch(obj)


def _pixel(work: Work, obj: bpy.types.Object) -> float:
    """How large a pixel is on an object, in its own units."""
    rows, columns = np.nonzero(work.parts_of(obj))
    far = float(np.median(work.sight.depth[rows, columns])) if len(rows) else work.held.focus_depth
    matrix = np.array(cast(Any, obj.matrix_world), dtype=np.float64)[:3, :3]
    return float(work.view.pixel_size(far) / max(np.cbrt(abs(np.linalg.det(matrix))), 1e-12))


def faces(work: Work, *, op: str, at: object = None, area: object = None, path: object = None, everything: bool = False,
          width: float = 20, by: float | None = None, times: int = 1, scale: float | None = None, grow: int = 0,
          like: str | None = None, through: bool = False, each: bool = False, to: object = None, colour: object = None,
          taut: float = 0.0, open_: object = None, name: str | None = None, on: str | None = None, mirror: object = None) -> dict[str, Any]:
    """Work on faces: EXTRUDE, INSET, DELETE, COVER, SEPARATE, COLOUR and so on."""
    kind = _one_of(op, "op", FACE_OPS)
    group = None if like is None else _one_of(like, "like", ("ISLAND", "FLAT"))
    if open_ is not None and kind != "COVER":
        raise ValueError(f"open goes with op COVER, not {kind}: it is what the new sheet leaves free")
    first = at if at is not None else area if area is not None else path
    obj = work.target(np.zeros((1, 2)) if first is None else _first(first), on)
    mesh = cast(bpy.types.Mesh, obj.data)
    if everything:
        chosen = np.ones(len(mesh.polygons), dtype=np.bool_)
    else:
        chosen = _grown(mesh, _chosen_faces(work, obj, at, area, path, width, through=bool(through)), whole(grow, "grow", low=-50, high=50), group)
    neat = None  # a new sheet ends where the outline is drawn, not where the faces under it do
    if kind == "COVER" and area is not None and not everything and group is None and not grow:
        neat = path_arg(area, "area", least=3)
        chosen |= _touched(work, obj, neat, through=bool(through))
    if not chosen.any():
        raise ValueError(f"no face of {obj.name!r} is chosen there")
    axes = work.mirror if mirror is None else symmetry(mirror)
    if axes and not everything:
        chosen = _mirrored(mesh, chosen, axes)
        if neat is not None:  # the halves need not be cut into the same faces: what the mirrored outline runs over, beside those
            beside = np.ones(len(chosen), dtype=np.bool_) if through else _grown(mesh, chosen, 2, None)
            for sign in flips(axes)[1:]:
                chosen |= beside & _touched(work, obj, neat, through=True, sign=sign)
    picked = np.flatnonzero(chosen).tolist()
    pixel = _pixel(work, obj)
    reach = None if by is None else number(by, "by", low=-1e5, high=1e5) * pixel
    size = None if scale is None else number(scale, "scale", low=0.0, high=100.0)
    turns = whole(times, "times", low=1, high=64)
    result: dict[str, Any] = {"on": obj.name, "chosen": len(picked)}

    if kind == "COLOUR":
        if colour is None:
            raise ValueError("colour: which colour?")
        result["material"] = _coloured(work, obj, picked, check_colour(colour), whole_thing=len(picked) == len(mesh.polygons))
        return result
    if kind == "SEPARATE":
        result["made"] = _separated(work, obj, picked, name)
        return result
    if kind == "COVER":
        result["made"] = _cover(work, obj, picked, 4.0 if by is None else number(by, "by", low=-1e5, high=1e5), name, colour, neat, axes,
                                 number(taut, "taut", low=0.0, high=1.0), _outlines(open_, "open"))
        return result

    way: Any = None
    if to is not None:
        if kind != "EXTRUDE":
            raise ValueError(f"to: only EXTRUDE goes to a pixel, not {kind}")
        spots = path_arg(to, "to")
        centre = np.mean([mesh.polygons[k].center[:] for k in picked], axis=0)
        matrix = np.array(cast(Any, obj.matrix_world), dtype=np.float64)
        place = matrix[:3, :3] @ centre + matrix[:3, 3]
        far = float(work.view.project(place[None])[1][0])
        way = np.linalg.inv(matrix[:3, :3]) @ (work.on_plane(spots[:1], far)[0] - place)

    def change(graph: bmesh.types.BMesh) -> None:
        nonlocal picked
        found: list[Any] = [graph.faces[k] for k in picked]
        if kind == "DELETE":
            _ = bmesh.ops.delete(graph, geom=found, context='FACES')
        elif kind == "FLIP":
            _ = bmesh.ops.reverse_faces(graph, faces=found)
        elif kind in {"SMOOTH", "FLAT"}:
            for face in found:
                face.smooth = kind == "SMOOTH"
        elif kind == "DISSOLVE":
            _ = bmesh.ops.dissolve_faces(graph, faces=found, use_verts=True)
        elif kind == "SUBDIVIDE":
            border = list({edge for face in found for edge in face.edges})
            _ = bmesh.ops.subdivide_edges(graph, edges=border, cuts=turns, use_grid_fill=True)
        elif kind == "SCALE":
            _scaled(found, 0.8 if size is None else size)
        elif kind == "INSET":
            deep = 4.0 * pixel if reach is None else abs(reach)
            for _round in range(turns):
                if each:
                    _ = bmesh.ops.inset_individual(graph, faces=found, thickness=deep, use_even_offset=True)
                else:
                    _ = bmesh.ops.inset_region(graph, faces=found, thickness=deep, use_even_offset=True, use_boundary=True)
        else:  # EXTRUDE
            far = 20.0 * pixel if reach is None else reach
            for _round in range(turns):
                if each:
                    made = bmesh.ops.extrude_discrete_faces(graph, faces=found)["faces"]
                    for face in made:
                        step = face.normal * (far / turns)
                        for vert in face.verts:
                            vert.co += step
                    found = list(made)
                else:
                    normal: Any = sum((face.normal * face.calc_area() for face in found), start=found[0].normal * 0.0)
                    normal = normal.normalized() if normal.length > 0.0 else found[0].normal.copy()
                    made = bmesh.ops.extrude_face_region(graph, geom=found)["geom"]
                    _ = bmesh.ops.delete(graph, geom=cast(Any, [face for face in found if face.is_valid]), context='FACES')
                    found = [entry for entry in made if isinstance(entry, bmesh.types.BMFace)]
                    step = normal * (far / turns) if way is None else type(normal)((way / turns).tolist())
                    for vert in {vert for face in found for vert in face.verts}:
                        vert.co += step
                if size is not None:
                    _scaled(found, size ** (1.0 / turns))

    _graph(work, obj, change, topology=kind != "DELETE")  # what is left keeps its place in every shape key
    result["faces"] = len(cast(bpy.types.Mesh, obj.data).polygons)
    return result


def _first(value: object) -> Floats:
    return path_arg(value, "at")


def _mirrored(mesh: bpy.types.Mesh, chosen: Bools, axes: str) -> Bools:
    """Chosen faces and their counterparts across an object's axes."""
    centres = np.empty(3 * len(mesh.polygons), dtype=np.float32)
    mesh.polygons.foreach_get("center", cast(Any, centres))
    places = centres.reshape(-1, 3).astype(np.float64)
    if not chosen.any():
        return chosen.copy()
    near = 2e-3 * max(float(np.ptp(places, axis=0).max()), 1e-9)
    taken = np.flatnonzero(chosen)
    low, high = places[taken].min(axis=0) - near, places[taken].max(axis=0) + near
    out = chosen.copy()
    tree = KDTree(len(places))
    for k, place in enumerate(places.tolist()):
        tree.insert(place, k)
    tree.balance()
    for sign in flips(axes)[1:]:
        # Asked of the faces over there, not of the chosen ones: two of those may have the same counterpart, and that leaves a hole.
        across = places * sign
        for k in np.flatnonzero(~out & ((across >= low) & (across <= high)).all(axis=1)).tolist():
            _place, found, away = tree.find(across[k].tolist())
            out[k] = found is not None and away is not None and away < near and bool(chosen[found])
    return out


def _scaled(found: Sequence[Any], size: float) -> None:
    verts = {vert for face in found for vert in face.verts}
    middle = sum((vert.co for vert in verts), start=next(iter(verts)).co * 0.0) / len(verts)
    for vert in verts:
        vert.co = middle + (vert.co - middle) * size


def _coloured(work: Work, obj: bpy.types.Object, picked: Sequence[int], colour: Floats, *, whole_thing: bool) -> str:
    """Give faces a plain material of a colour."""
    mesh = work.editable(obj)
    value = (*linear(colour).tolist(), 1.0)
    if whole_thing and len(obj.material_slots) <= 1:
        material = own_material(work, obj, 0, colour)
        base = base_socket(material)
        if base is not None and not base.is_linked:
            before = tuple(base.default_value)
            shown_ = tuple(material.diffuse_color)

            def back() -> None:
                base.default_value = before
                material.diffuse_color = shown_

            work.journal.ways.append(back)
            base.default_value = value
            material.diffuse_color = value
            work.touch(obj)
            return material.name
    if not len(mesh.materials):
        _ = own_material(work, obj, 0)
    name = "{} {:02x}{:02x}{:02x}".format(obj.name, *(round(255.0 * float(v)) for v in colour))
    index = next((k for k, entry in enumerate(mesh.materials) if entry is not None and entry.name == name), None)
    if index is None:
        mesh.materials.append(new_material(work, name, colour))
        index = len(mesh.materials) - 1
    for k in picked:
        mesh.polygons[k].material_index = index
    mesh.update()
    work.touch(obj)
    return name


def _of_faces(work: Work, obj: bpy.types.Object, picked: Sequence[int], name: str, lifts: Floats | None = None, places: Floats | None = None) -> bpy.types.Object:
    """An object of its own with a copy of some faces, each vertex moved outwards by its lift; ``places``: where they are first, in the world."""
    made = cast(bpy.types.Mesh, cast(bpy.types.Mesh, obj.data).copy())
    made.name = name
    new = bpy.data.objects.new(name, made)
    if made.shape_keys is not None:
        new.shape_key_clear()
    if places is not None:
        back = np.array(cast(Any, obj.matrix_world.inverted()), dtype=np.float64)
        made.vertices.foreach_set("co", cast(Any, (places @ back[:3, :3].T + back[:3, 3]).astype(np.float32).ravel()))
        made.update()
    keep = set(picked)
    graph = bmesh.new()
    try:
        graph.from_mesh(made)
        if lifts is not None:
            # Square to each face, by as much as its corners need: folds and ends keep their distance.
            steps = [vert.normal * (lift * min(vert.calc_shell_factor(), 2.0)) for vert, lift in zip(graph.verts, lifts.tolist(), strict=True)]
            for vert, step in zip(graph.verts, steps, strict=True):
                vert.co += step
        _ = bmesh.ops.delete(graph, geom=cast(Any, [face for face in graph.faces if face.index not in keep]), context='FACES')
        graph.to_mesh(made)
    finally:
        graph.free()
    made.update()
    if LAID_OUT in cast(bpy.types.Mesh, obj.data):
        made[LAID_OUT] = -1  # laid out by hand's own rules, but for more than it is now
    new.matrix_world = obj.matrix_world.copy()
    collection = bpy.context.collection
    assert collection is not None
    collection.objects.link(new)
    return work.made(new)


def _touched(work: Work, obj: bpy.types.Object, line: Floats, *, through: bool, sign: Floats | None = None) -> Bools:
    """The faces that have any part inside an outline, those that show there or all. ``sign``: as if the thing were mirrored so."""
    mesh = cast(bpy.types.Mesh, obj.data)
    world = posed(work, obj, mesh)[0]
    if sign is not None:
        matrix = np.array(cast(Any, obj.matrix_world), dtype=np.float64)
        world = (world - matrix[:3, 3]) @ np.linalg.inv(matrix[:3, :3]).T * sign @ matrix[:3, :3].T + matrix[:3, 3]
    spots, depths = work.view.project(world)
    shown_ = np.isfinite(spots).all(axis=1)
    if not through:
        shown_ &= shows_at(work, obj, spots, depths, 0.01 * float(np.ptp(world, axis=0).max()) + shell_of(obj))
    within = inside(np.nan_to_num(spots, nan=-1e9), cast(Any, line)) & shown_
    corners = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", cast(Any, corners))
    starts = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", cast(Any, starts))
    # With a corner in it, or an edge that it runs across: of a face it only clips no corner need be inside.
    onward = np.arange(1, len(corners) + 1)
    onward[np.append(starts[1:], len(corners)) - 1] = starts
    a, b = corners, corners[onward]
    out = np.logical_or.reduceat(within[a] | (_crossed(spots[a], spots[b], line) & (shown_[a] | shown_[b])), starts)
    if not through:  # and those larger than the outline, which have no corner in it
        rows, columns = np.nonzero(work.parts_of(obj))
        under = inside(cast(Any, np.column_stack([columns + 0.5, rows + 0.5])), cast(Any, line))
        out = _own(work, rows[under], columns[under], out) if under.any() else out
    return out


def _crossed(a: Floats, b: Floats, line: Floats) -> Bools:
    """Which of the stretches from ``a`` to ``b`` a closed outline runs across."""
    out = np.zeros(len(a), dtype=np.bool_)
    low, high = np.minimum(a, b), np.maximum(a, b)
    near = np.flatnonzero((high >= line.min(axis=0)).all(axis=1) & (low <= line.max(axis=0)).all(axis=1))  # none that is not a number
    for start, end in zip(np.roll(line, 1, axis=0), line, strict=True):
        left = near[~out[near] & (high[near] >= np.minimum(start, end)).all(axis=1) & (low[near] <= np.maximum(start, end)).all(axis=1)]
        one, other, way, ahead = a[left] - start, b[left] - start, end - start, b[left] - a[left]
        sides = (one[:, 0] * way[1] - one[:, 1] * way[0]) * (other[:, 0] * way[1] - other[:, 1] * way[0])
        first = one[:, 1] * ahead[:, 0] - one[:, 0] * ahead[:, 1]
        last = (a[left, 1] - end[1]) * ahead[:, 0] - (a[left, 0] - end[0]) * ahead[:, 1]
        out[left[(sides < 0.0) & (first * last < 0.0)]] = True
    return out


def _outlines(value: object, arg: str) -> list[Floats]:
    """One outline or several, each three pixels or more."""
    if value is None:
        return []
    many = isinstance(value, (list, tuple)) and bool(value) and isinstance(value[0], (list, tuple)) and bool(value[0]) and isinstance(value[0][0], (list, tuple))
    return [path_arg(line, arg, least=3) for line in (cast(Any, value) if many else [value])]


def _cut_to(work: Work, obj: bpy.types.Object, line: Floats, axes: str, *, hole: bool = False) -> None:
    """Trim a sheet to an outline in the picture, straight through; ``axes``: and to its mirrored counterpart.

    ``hole``: take out what is inside it instead, and only of the side that is turned to the viewer.
    """
    mesh = cast(bpy.types.Mesh, obj.data)
    matrix = np.array(cast(Any, obj.matrix_world), dtype=np.float64)
    back = np.linalg.inv(matrix)
    far = float(np.nanmedian(work.view.project(work.world(obj, mesh))[1]))
    near_, far_ = work.on_plane(line, far), work.on_plane(line, 1.5 * far)
    fine = 0.15 * _pixel(work, obj)
    sides = flips(axes)

    def seen(places: Any, sign: Floats) -> Floats:
        local = np.array(places, dtype=np.float64).reshape(-1, 3) * sign
        return np.nan_to_num(work.view.project(local @ matrix[:3, :3].T + matrix[:3, 3])[0], nan=-1e9)

    def laid(found: Sequence[Any], sign: Floats) -> tuple[Floats, npt.NDArray[np.int64]]:
        """Where faces' corners are in the picture, one face after the other, and where each starts."""
        count = np.array([len(face.verts) for face in found], dtype=np.int64)
        return seen([vert.co[:] for face in found for vert in face.verts], sign), np.cumsum(count) - count

    def turned_here(found: Sequence[Any], sign: Floats) -> Bools:
        """Which faces are turned to the viewer."""
        middles = np.array([face.calc_center_median()[:] for face in found], dtype=np.float64).reshape(-1, 3) * sign
        normals = np.array([face.normal[:] for face in found], dtype=np.float64).reshape(-1, 3) * sign
        world = middles @ matrix[:3, :3].T + matrix[:3, 3]
        spots, depths = work.view.project(world)
        beyond = work.view.project(world + 1e-3 * _pixel(work, obj) * (normals @ back[:3, :3]))[1]
        return np.isfinite(spots).all(axis=1) & (beyond < depths)

    graph = bmesh.new()
    try:
        graph.from_mesh(mesh)
        old, usual = set(graph.verts), float(np.median([edge.calc_length() for edge in graph.edges])) if len(graph.edges) else 0.0
        for sign in sides:
            # Only faces the outline runs over are cut, each along the whole of the lines that cross it.
            border = list(graph.faces)
            if hole:
                border = [face for face, here in zip(border, turned_here(border, sign).tolist(), strict=True) if here]
                if not border:
                    continue
            spots, starts = laid(border, sign)
            low, high = np.minimum.reduceat(spots, starts), np.maximum.reduceat(spots, starts)
            ends = np.roll(line, 1, axis=0)
            least, most = np.minimum(line, ends), np.maximum(line, ends)
            over = ((most[None] >= low[:, None]) & (least[None] <= high[:, None])).all(axis=2).any(axis=1)
            border = [border[k] for k in np.flatnonzero(over).tolist()]
            fresh = True
            for k in range(len(line)):
                if not border:
                    break
                if fresh:
                    spots, starts = laid(border, sign)
                    low, high = np.minimum.reduceat(spots, starts), np.maximum.reduceat(spots, starts)
                    fresh = False
                a, b = line[k - 1], line[k]
                off = (spots - a) @ np.array((b[1] - a[1], a[0] - b[0]))
                cut = (high >= least[k]).all(axis=1) & (low <= most[k]).all(axis=1)
                cut &= (np.minimum.reduceat(off, starts) < 0.0) & (np.maximum.reduceat(off, starts) > 0.0)
                crossed = [border[n] for n in np.flatnonzero(cut).tolist()]
                if not crossed:
                    continue
                normal = np.cross(near_[k] - near_[k - 1], far_[k - 1] - near_[k - 1])
                place = (back[:3, :3] @ near_[k - 1] + back[:3, 3]) * sign
                turned = (matrix[:3, :3].T @ normal) * sign
                around: list[Any] = [*{vert for face in crossed for vert in face.verts}, *{edge for face in crossed for edge in face.edges}, *crossed]
                made = bmesh.ops.bisect_plane(graph, geom=around, dist=0.0, plane_co=place.tolist(),
                                              plane_no=(turned / np.linalg.norm(turned)).tolist())["geom"]
                border = list({*border, *(entry for entry in made if isinstance(entry, bmesh.types.BMFace))})
                fresh = True
        middles = [face.calc_center_median()[:] for face in graph.faces]
        kept = np.zeros(len(middles), dtype=np.bool_)
        for sign in sides:
            within = inside(seen(middles, sign), cast(Any, line))
            kept |= within & turned_here(list(graph.faces), sign) if hole else within
        if hole:
            kept = ~kept
        if not kept.any():
            raise ValueError("area: nothing is left inside that outline")
        _ = bmesh.ops.delete(graph, geom=cast(Any, [face for face, stays in zip(graph.faces, kept.tolist(), strict=True) if not stays]), context='FACES')
        rim = [vert for vert in graph.verts if vert.is_boundary]
        _ = bmesh.ops.remove_doubles(graph, verts=rim, dist=fine)
        _swept(graph, old, 0.3 * usual)
        graph.normal_update()
        graph.to_mesh(mesh)
    finally:
        graph.free()
    mesh.update()
    work.touch(obj)


def _swept(graph: bmesh.types.BMesh, old: set[Any], near: float) -> None:
    """Take the splinters out that a cut leaves beside it: they have no way of their own, and would be shaded and painted as they please.
    What lies nearly on the new edge goes onto it, and what was made inside (not ``old``) and is nearly one becomes one; the edge stays.
    No face turns over by that; and an ear of the edge that is next to nothing goes, for it may be turned over as it is."""
    graph.normal_update()
    onto: dict[Any, Any] = {}

    def join(vert: Any, others: Sequence[Any]) -> None:
        """Lay a vertex on the first of others by which no face round it turns over."""
        out = sum((face.calc_area() * face.normal for face in vert.link_faces), Vector()) if others else None
        for other in others:
            onto[vert] = other
            if all(_faces_so(face, out, onto) for face in vert.link_faces):
                return
            del onto[vert]

    def beside(vert: Any) -> list[tuple[float, Any]]:
        found = [(edge.calc_length(), edge.other_vert(vert)) for edge in vert.link_edges]
        return sorted((pair for pair in found if pair[0] < near), key=lambda pair: pair[0])

    for vert in graph.verts:
        if not vert.is_boundary:
            join(vert, [other for _long, other in beside(vert) if other.is_boundary])
    if onto:
        bmesh.ops.weld_verts(graph, targetmap=onto)
        onto.clear()
    taken: set[Any] = set()
    for vert in [vert for vert in graph.verts if vert not in old and not vert.is_boundary]:
        if vert in taken:
            continue
        join(vert, [other for _long, other in beside(vert) if other not in old and other not in onto and not other.is_boundary])
        if vert in onto:
            taken.add(onto[vert])
    if onto:
        bmesh.ops.weld_verts(graph, targetmap=onto)
    ears = [face for face in graph.faces if sum(edge.is_boundary for edge in face.edges) >= len(face.edges) - 1
            and 2.0 * face.calc_area() < 0.1 * near * max(edge.calc_length() for edge in face.edges)]
    if 0 < len(ears) < len(graph.faces):
        _ = bmesh.ops.delete(graph, geom=cast(Any, ears), context='FACES')


def _faces_so(face: Any, out: Any, onto: dict[Any, Any]) -> bool:
    """Whether a face looks a way with some of its corners laid on others, or is gone then."""
    corners = list(dict.fromkeys(onto.get(vert, vert) for vert in face.verts))
    if len(corners) < 3:
        return True
    first = corners[0].co
    turned = sum(((one.co - first).cross(other.co - first) for one, other in pairwise(corners[1:])), Vector())
    return float(turned.dot(out)) > 0.0


def _cover(work: Work, obj: bpy.types.Object, picked: Sequence[int], lift: float, name: str | None, colour: object,
           neat: Floats | None, axes: str, taut: float, holes: Sequence[Floats] = ()) -> str:
    """Lay a new sheet over faces, ``lift`` pixels off them, such as a sleeve over an arm; what is below stays."""
    view, mesh = work.view, cast(bpy.types.Mesh, obj.data)
    scale = float(np.cbrt(abs(obj.matrix_world.to_3x3().determinant())))
    now, carries = posed(work, obj, mesh)
    built = work.world(obj, mesh)
    if carries is not None and float(np.linalg.norm(now - built, axis=1).max()) < 0.003 * float(np.ptp(built, axis=0).max()):
        now, carries = built, None  # it stands as it was built, but for what its controls leave: clothes are tied when it is posed
    if carries is not None and axes and neat is not None and _lopsided(work, obj, now, axes):
        raise ValueError("mirror: the figure is posed, and its other side stands otherwise: cover one side after the other")
    # As many pixels near and far.
    depths = view.project(now)[1] if view.perspective else np.ones(len(mesh.vertices))
    known = np.where(np.isfinite(depths) & (depths > 0.0), depths, 0.0)
    new = _of_faces(work, obj, picked, name or f"{obj.name} cover", known * view.pixel_size(1.0) * lift / max(scale, 1e-12),
                    None if carries is None else now)
    if taut > 0.0:
        _drawn_taut(cast(bpy.types.Mesh, new.data), taut, 0.7 * max(lift, 0.0) * _pixel(work, new))
    if neat is not None:
        _cut_to(work, new, neat, axes)
    for hole in holes:
        _cut_to(work, new, hole, axes, hole=True)
    if colour is not None:
        mesh = cast(bpy.types.Mesh, new.data)
        mesh.materials.clear()
        mesh.materials.append(new_material(work, new.name, check_colour(colour)))
        mesh[LAID_OUT] = 0  # its share of the picture under it is too small: it is laid out anew when painted
    if carries is not None:
        tied_as(work, new, obj)
    return new.name


def _lopsided(work: Work, obj: bpy.types.Object, now: Floats, axes: str) -> bool:
    """Whether a posed thing stands otherwise on its two sides."""
    matrix = np.array(cast(Any, obj.matrix_world), dtype=np.float64)
    local = (now - matrix[:3, 3]) @ np.linalg.inv(matrix[:3, :3]).T
    tree = KDTree(len(local))
    for k, place in enumerate(local.tolist()):
        tree.insert(place, k)
    tree.balance()
    some = local[:: max(len(local) // 400, 1)]
    off = np.array([tree.find(place)[2] for sign in flips(axes)[1:] for place in (some * sign).tolist()], dtype=np.float64)
    return float(np.quantile(off, 0.9)) > 6.0 * _pixel(work, obj)


def _drawn_taut(mesh: bpy.types.Mesh, taut: float, slack: float) -> None:
    """Pull a sheet tight, as cloth is: small bumps under it no longer show, up to ``slack`` high, and it spans hollows."""
    count = len(mesh.vertices)
    co, normals = np.empty(3 * count, dtype=np.float32), np.empty(3 * count, dtype=np.float32)
    mesh.vertices.foreach_get("co", cast(Any, co))
    start = co.reshape(-1, 3).astype(np.float64)
    places = _evened(mesh, start, round(120 * taut))
    ends, corners = np.empty(2 * len(mesh.edges), dtype=np.int32), np.empty(len(mesh.loops), dtype=np.int32)
    mesh.edges.foreach_get("vertices", cast(Any, ends))
    mesh.loops.foreach_get("edge_index", cast(Any, corners))
    a, b = ends.reshape(-1, 2).T
    many = np.maximum(np.bincount(ends, minlength=count), 1)
    free = np.ones(count)
    free[ends.reshape(-1, 2)[np.bincount(corners, minlength=len(mesh.edges)) < 2]] = 0.0
    mesh.vertices.foreach_set("co", cast(Any, places.astype(np.float32).ravel()))
    mesh.update()
    mesh.vertex_normals.foreach_get("vector", cast(Any, normals))
    out = normals.reshape(-1, 3).astype(np.float64)
    height = np.maximum(np.einsum("nk,nk->n", start - places, out) - slack, 0.0)  # never through what it lies on
    places += (free * height)[:, None] * out
    for _round in range(round(90 * taut)):
        near = np.column_stack([np.bincount(a, places[b, k], count) + np.bincount(b, places[a, k], count) for k in range(3)])
        hollow = np.einsum("nk,nk->n", near / many[:, None] - places, out)
        places += (0.6 * free * np.maximum(hollow, 0.0))[:, None] * out
    mesh.vertices.foreach_set("co", places.astype(np.float32).ravel())
    mesh.update()


def _separated(work: Work, obj: bpy.types.Object, picked: Sequence[int], name: str | None) -> str:
    """Move faces to an object of their own."""
    if len(picked) == len(cast(bpy.types.Mesh, obj.data).polygons):
        raise ValueError(f"these are all the faces of {obj.name!r}: there is nothing to separate them from")
    new = _of_faces(work, obj, picked, name or f"{obj.name} part")
    _graph(work, obj, lambda graph: bmesh.ops.delete(graph, geom=[graph.faces[k] for k in picked], context='FACES'))
    return new.name


def edges(work: Work, *, op: str, path: object = None, sharp: float | None = None, everything: bool = False, near: float = 8,
          loops: bool = False, by: float | None = None, pieces: int = 2, times: int = 1, amount: float = 1.0,
          through: bool = False, on: str | None = None) -> dict[str, Any]:
    """Work on edges: BEVEL, SHARP, CREASE, SEAM, DISSOLVE, FILL a hole, a new LOOP across them, or draw an open one EVEN."""
    kind = _one_of(op, "op", EDGE_OPS)
    if kind == "EVEN":
        from ._hem import evened  # which needs steps that need this module

        if path is None:
            raise ValueError("path: EVEN is for the open edge nearest to one pixel, or the stretch of it that a line runs beside")
        points = path_arg(path, "path")
        cloth = work.target(points, on, edit=False, reach=40.0)
        moved, most = evened(work, cloth, points, number(60.0 if by is None else by, "by", low=1.0, high=1e5))
        return {"on": cloth.name, "moved": moved, "moved_px": round(most, 1)}
    obj = work.target(np.zeros((1, 2)) if path is None else path_arg(path, "path"), on)
    mesh = cast(bpy.types.Mesh, obj.data)
    if (path is not None) + (sharp is not None) + bool(everything) != 1:
        raise ValueError("choose edges with one of 'path' (a line along them), 'sharp' (all that turn more than so many degrees) or 'all': true")
    if path is not None:
        chosen = _edges_near(work, obj, path, near, through=bool(through), loops=bool(loops))
    elif sharp is not None:
        limit = math.radians(number(sharp, "sharp", low=0.0, high=180.0))
        graph = bmesh.new()
        try:
            graph.from_mesh(mesh)
            chosen = np.array([len(edge.link_faces) == 2 and edge.calc_face_angle(0.0) > limit for edge in graph.edges], dtype=np.bool_)
        finally:
            graph.free()
        if not chosen.any():
            raise ValueError(f"sharp: no edge of {obj.name!r} turns more than {sharp:g} degrees")
    else:
        chosen = np.ones(len(mesh.edges), dtype=np.bool_)
    picked = np.flatnonzero(chosen).tolist()
    pixel = _pixel(work, obj)
    turns = whole(times, "times", low=1, high=64)
    share = number(amount, "amount", low=0.0, high=1.0)

    def change(graph: bmesh.types.BMesh) -> None:
        found: list[Any] = [graph.edges[k] for k in picked]
        if kind == "BEVEL":
            wide = (4.0 if by is None else number(by, "by", low=0.0, high=1e5)) * pixel
            found = _roomy(work, graph, found, wide)
            _ = bmesh.ops.bevel(graph, geom=found, offset=wide, offset_type='OFFSET', segments=whole(pieces, "pieces", low=1, high=32),
                                profile=0.5, affect='EDGES', clamp_overlap=True, harden_normals=False)
        elif kind in {"SHARP", "SEAM", "CLEAR"}:
            for edge in found:
                if kind != "SEAM":
                    edge.smooth = kind == "CLEAR"
                if kind != "SHARP":
                    edge.seam = kind == "SEAM"
        elif kind == "DISSOLVE":
            _ = bmesh.ops.dissolve_edges(graph, edges=found, use_verts=True, use_face_split=False)
        elif kind == "COLLAPSE":
            _ = bmesh.ops.collapse(graph, edges=found, uvs=True)
        elif kind == "FILL":
            rim = _rims(graph, found)
            if not rim:
                raise ValueError(f"path: these edges of {obj.name!r} are not round a hole")
            _ = bmesh.ops.holes_fill(graph, edges=rim, sides=0)
        elif kind == "LOOP":
            _ = bmesh.ops.subdivide_edgering(graph, edges=_ring(found[0]), cuts=turns, interp_mode='LINEAR', profile_shape='SMOOTH')

    if kind == "CREASE":
        _ = work.editable(obj)
        layer: Any = mesh.attributes.get("crease_edge") or mesh.attributes.new("crease_edge", 'FLOAT', 'EDGE')
        values = np.zeros(len(mesh.edges), dtype=np.float32)
        layer.data.foreach_get("value", values)
        values[picked] = share
        layer.data.foreach_set("value", values)
        work.touch(obj)
    else:
        _graph(work, obj, change, topology=kind not in {"SHARP", "SEAM", "CLEAR"})
    return {"on": obj.name, "chosen": len(picked), "faces": len(cast(bpy.types.Mesh, obj.data).polygons)}


def _roomy(work: Work, graph: bmesh.types.BMesh, found: list[Any], wide: float) -> list[Any]:
    """Make room for a bevel: no part of it gets wider than the shortest edge it meets, so one tiny edge would take the
    whole bevel away. The points of a few such edges are joined; the edges to bevel then."""
    met = {edge for chosen in found for vert in chosen.verts for edge in vert.link_edges}
    short = [edge for edge in met if edge.calc_length() < 0.7 * wide]
    if not short:
        return found
    if len(short) > max(3, len(graph.edges) // 6):
        work.note(f"the bevel is narrower than asked: {len(short)} edges there are shorter than it is wide. Give a smaller 'by', or "
                  "thin the mesh first (detail)")
        return found
    _ = bmesh.ops.collapse(graph, edges=short, uvs=True)
    _ = bmesh.ops.dissolve_degenerate(graph, dist=1e-6 * wide, edges=list(graph.edges))
    work.note(f"{len(short)} edges shorter than the bevel were closed up to make room for it")
    return [edge for edge in found if edge.is_valid]


def _rims(graph: bmesh.types.BMesh, found: Sequence[Any]) -> list[Any]:
    """All the edges of the holes that edges are on."""
    out: set[Any] = set()
    waiting = [edge for edge in found if edge.is_boundary]
    while waiting:
        edge = waiting.pop()
        if edge in out:
            continue
        out.add(edge)
        waiting += [other for vert in edge.verts for other in vert.link_edges if other.is_boundary and other not in out]
    del graph
    return list(out)


def _ring(edge: Any) -> list[Any]:
    """The edges across a strip of quads from one."""
    out = [edge]
    seen = {edge}
    for face in edge.link_faces:
        here, at = edge, face
        while len(at.edges) == 4:
            loop = next(entry for entry in at.loops if entry.edge is here)
            here = loop.link_loop_next.link_loop_next.edge
            if here in seen:
                break
            seen.add(here)
            out.append(here)
            onward = [entry for entry in here.link_faces if entry is not at]
            if len(onward) != 1:
                break
            at = onward[0]
    return out


def slice_(work: Work, *, path: object, keep: str = "BOTH", close: bool = True, on: str | None = None) -> dict[str, Any]:
    """Cut a thing with a straight line across the picture, straight through; keep BOTH sides, or one."""
    points = path_arg(path, "path", least=2)
    if len(points) != 2:
        raise ValueError("path: a slice is one straight line, two pixels; use merge CUT with a drawn form for other shapes")
    side = _one_of(keep, "keep", ("BOTH", "LEFT", "RIGHT"))
    obj = work.target(resampled(points, 4.0)[0], on)
    mesh = cast(bpy.types.Mesh, obj.data)
    far = work.depth_near(resampled(points, 8.0)[0], obj)
    a, b = work.on_plane(points, far)
    deeper = work.on_plane(points[:1], 1.5 * far)[0] - a
    normal = np.cross(b - a, deeper)  # to the right of the line, as it is drawn
    if float(normal @ work.step(np.array((-(points[1] - points[0])[1], (points[1] - points[0])[0])), far)[0]) < 0.0:
        normal = -normal
    normal /= np.linalg.norm(normal)
    matrix = np.array(cast(Any, obj.matrix_world), dtype=np.float64)
    local = np.linalg.inv(matrix) @ np.append(a, 1.0)
    turned = matrix[:3, :3].T @ normal
    turned /= np.linalg.norm(turned)
    before = len(mesh.polygons)

    def change(graph: bmesh.types.BMesh) -> None:
        cut = bmesh.ops.bisect_plane(graph, geom=[*graph.verts, *graph.edges, *graph.faces], plane_co=local[:3].tolist(),
                                     plane_no=turned.tolist(), clear_outer=side == "LEFT", clear_inner=side == "RIGHT")["geom_cut"]
        if close and side != "BOTH":
            rim = [entry for entry in cut if isinstance(entry, bmesh.types.BMEdge)]
            if rim:
                _ = bmesh.ops.holes_fill(graph, edges=rim, sides=0)

    _graph(work, obj, change)
    work.marks.append(points)
    left = len(cast(bpy.types.Mesh, obj.data).polygons)
    if side != "BOTH" and left < 0.35 * before:
        work.note(f"the slice took away {1.0 - left / max(before, 1):.0%} of the faces of {obj.name!r}: 'keep' is the side of the line as one "
                  "goes along it from its first pixel to its second")
    return {"on": obj.name, "faces_before": before, "faces": left}


# -- Whole things ---------------------------------------------------------------------------------


def _has_corners(mesh: bpy.types.Mesh) -> bool:
    """Whether a mesh turns sharply at more than a stray place, as a box does and cloth does not."""
    if not len(mesh.polygons):
        return False
    corners, normals, faces = np.empty(len(mesh.loops), dtype=np.int32), np.empty(3 * len(mesh.vertices), dtype=np.float32), np.empty(3 * len(mesh.polygons), dtype=np.float32)
    sizes = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", cast(Any, corners))
    mesh.vertices.foreach_get("normal", cast(Any, normals))
    mesh.polygons.foreach_get("normal", cast(Any, faces))
    mesh.polygons.foreach_get("loop_total", cast(Any, sizes))
    turned = np.einsum("nk,nk->n", normals.reshape(-1, 3)[corners], np.repeat(faces.reshape(-1, 3), sizes, axis=0)) < 0.9
    return float(turned.mean()) > 0.02


def surface(work: Work, *, op: str, on: str | None = None, at: object = None, angle: float = 40, levels: int = 2, thick: float = 4,
            axis: str = "X", texture: int = 2048, times: int = 5, faces: int = 5000, mirror: object = None) -> dict[str, Any]:
    """The surface of a whole thing: SMOOTH or FLAT shading, a live SUBSURF, a SHELL's thickness, a live MIRROR, APPLY
    what is live, UNWRAP it, RELAX it (its lumps evened out), or give it fewer faces: REDUCE to triangles that keep the
    form, QUADS in even rows."""
    kind = _one_of(op, "op", SURFACE_OPS)
    if on is None and at is None and work.on is None:
        raise ValueError("surface needs 'on' (an object's name) or 'at' (a pixel on it)")
    obj = work.target(np.zeros((1, 2)) if at is None else path_arg(at, "at"), on)
    mesh = work.editable(obj)
    if kind == "SMOOTH":
        mesh.shade_smooth()
        mesh.set_sharp_from_angle(angle=math.radians(number(angle, "angle", low=0.0, high=180.0)))
    elif kind == "FLAT":
        mesh.shade_flat()
    elif kind == "RELAX":
        world = work.world(obj, mesh)
        _ = offset(work, obj, _evened(mesh, world, whole(times, "times", low=1, high=200)) - world)
    elif kind == "UNWRAP":
        if work.changed and obj.mode != 'OBJECT':
            raise ValueError(f"{obj.name!r} must be in Object Mode to be unwrapped")
        size = whole(texture, "texture", low=64, high=8192)
        if is_pictured(mesh):
            before = cast(bpy.types.Mesh, mesh.copy())
            try:
                carried(work, obj, before, size)
            finally:
                bpy.data.meshes.remove(before)
        else:
            _ = lay_out(obj, size)
            mesh[LAID_OUT] = len(mesh.polygons)
    elif kind in {"REDUCE", "QUADS"}:
        many = whole(faces, "faces", low=8, high=1_000_000)
        axes = work.mirror if mirror is None else symmetry(mirror)
        fewer(work, obj, many, quads=kind == "QUADS", alike="X" in axes)
    elif kind == "APPLY":
        if mesh.shape_keys is not None:
            raise ValueError(f"{obj.name!r} has shape keys, which applying modifiers would lose")
        live = [modifier.name for modifier in obj.modifiers if modifier.show_viewport]
        if not live:
            raise ValueError(f"{obj.name!r} has no modifiers to apply")
        if any(modifier.type == 'ARMATURE' for modifier in obj.modifiers):
            raise ValueError(f"{obj.name!r} is moved by an armature: applying that would freeze its pose")
        depsgraph = bpy.context.evaluated_depsgraph_get()
        made = bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph), preserve_all_data_layers=True, depsgraph=depsgraph)
        for name in live:
            _take_off(work, obj, obj.modifiers[name])
        take_over(work, mesh, made)
    else:
        label = {"SUBSURF": "Hand Subdivision", "SHELL": "Hand Shell", "MIRROR": "Hand Mirror"}[kind]
        old = obj.modifiers.get(label)
        if old is not None:
            _take_off(work, obj, old)
        added: Any = obj.modifiers.new(label, cast(Any, {"SUBSURF": 'SUBSURF', "SHELL": 'SOLIDIFY', "MIRROR": 'MIRROR'}[kind]))
        if kind == "SUBSURF":
            added.levels = added.render_levels = whole(levels, "levels", low=0, high=5)
            added.use_custom_normals = mesh.has_custom_normals  # a face keeps the shading it was given
        elif kind == "SHELL":
            added.thickness, added.offset = number(thick, "thick", low=0.0, high=1e4) * _pixel(work, obj), 0.0
            # Walls keep their thickness round corners; cloth has none, and a fold of it in a pose would shoot out as a spike.
            added.use_even_offset = _has_corners(mesh)
            _rim_sharp(cast(bpy.types.Mesh, obj.data))
        else:
            chosen = symmetry(axis)
            for k in range(3):
                added.use_axis[k] = "XYZ"[k] in chosen
            added.use_clip = True
        if (line := obj.modifiers.find(OUTLINE_MODIFIER)) >= 0:  # the line is drawn round the form that is shown
            obj.modifiers.move(len(obj.modifiers) - 1, line)
        work.journal.ways.append(lambda: _dropped(obj, label))
    work.touch(obj)
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return {"on": obj.name, "faces": len(cast(bpy.types.Mesh, obj.data).polygons), "faces_shown": len(cast(bpy.types.Mesh, evaluated.data).polygons)}


def _rim_sharp(mesh: bpy.types.Mesh) -> None:
    """Mark open edges sharp: a sheet given a thickness is then lit up to its edge as the sheet is, not as its rim."""
    met = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("edge_index", cast(Any, met))
    sharp = np.empty(len(mesh.edges), dtype=np.bool_)
    mesh.edges.foreach_get("use_edge_sharp", cast(Any, sharp))
    mesh.edges.foreach_set("use_edge_sharp", sharp | (np.bincount(met, minlength=len(mesh.edges)) == 1))


def fewer(work: Work, obj: bpy.types.Object, many: int, *, quads: bool, alike: bool) -> None:
    """Give an object about ``many`` faces, the same form and its paint; ``alike``: the same on both sides of its X axis."""
    mesh = cast(bpy.types.Mesh, obj.data)
    if mesh.shape_keys is not None:
        raise ValueError(f"{obj.name!r} has shape keys, which a new mesh would lose")
    mesh.calc_loop_triangles()
    had = len(mesh.polygons) if quads else len(mesh.loop_triangles)
    if had <= many:
        raise ValueError(f"faces: {obj.name!r} has {had:,} {'faces' if quads else 'triangles'} already; ask for fewer")
    # Of the mesh itself: what its modifiers add stays live.
    bare = bpy.data.objects.new(".hand_fewer", mesh)
    bpy.context.scene.collection.objects.link(bare)
    made: bpy.types.Mesh | None = None
    before: bpy.types.Mesh | None = None
    try:
        if quads:
            found = quad_remesh(bare, many, symmetry_x=alike)
            made = cast(bpy.types.Mesh, found.data)
            bpy.data.objects.remove(found)
        else:
            fewer = cast(bpy.types.DecimateModifier, bare.modifiers.new("Fewer", 'DECIMATE'))
            fewer.ratio = many / had
            fewer.use_symmetry, fewer.symmetry_axis = alike, 'X'
            depsgraph = bpy.context.evaluated_depsgraph_get()
            made = bpy.data.meshes.new_from_object(bare.evaluated_get(depsgraph), preserve_all_data_layers=True, depsgraph=depsgraph)
        smooth = np.empty(len(mesh.polygons), dtype=np.bool_)
        mesh.polygons.foreach_get("use_smooth", cast(Any, smooth))
        if quads and smooth.any():
            made.shade_smooth()
        if is_pictured(mesh):
            before = cast(bpy.types.Mesh, mesh.copy())
        elif quads and mesh.color_attributes:
            work.note(f"{obj.name!r} is a new mesh: the colours painted on its vertices are gone")
    finally:
        bpy.data.objects.remove(bare)
    try:
        take_over(work, mesh, made)
        made[LAID_OUT] = 0
        if before is not None:
            carried(work, obj, before)
    finally:
        if before is not None:
            bpy.data.meshes.remove(before)


def _dropped(obj: bpy.types.Object, name: str) -> None:
    found = obj.modifiers.get(name)
    if found is not None:
        obj.modifiers.remove(found)


def _take_off(work: Work, obj: bpy.types.Object, modifier: Any) -> None:
    """Remove a modifier so that it can come back."""
    name, kind, index = modifier.name, modifier.type, obj.modifiers.find(modifier.name)
    values: dict[str, Any] = {}
    for prop in modifier.bl_rna.properties:
        if not prop.is_readonly and prop.identifier not in {"name", "type"}:
            value = getattr(modifier, prop.identifier)
            values[prop.identifier] = tuple(value) if getattr(prop, "is_array", False) else value

    def back() -> None:
        again = obj.modifiers.new(name, kind)
        for key, value in values.items():
            try:
                setattr(again, key, value)
            except (AttributeError, TypeError, ValueError):
                pass
        obj.modifiers.move(len(obj.modifiers) - 1, index)

    if kind == 'NODES':
        raise ValueError(f"{obj.name!r}'s modifier {name!r} is made of nodes and could not be put back: apply it in Blender")
    work.journal.ways.append(back)
    obj.modifiers.remove(modifier)


def merge(work: Work, *, op: str, on: str, with_: object, cell: float | None = None, smooth: int = 0, keep: bool = False) -> dict[str, Any]:
    """Put forms together: JOIN (one object), FUSE (one skin, by remeshing), CUT (take the others out), INTERSECT."""
    kind = _one_of(op, "op", MERGE_OPS)
    obj = work.named(on)
    others = [other for other in things(with_, "with") if other != obj]
    names = [other.name for other in others]
    if not others:
        raise ValueError("with: name the other objects, not the one itself")
    mesh = work.editable(obj)
    for other in others:
        if other.type != 'MESH':
            raise TypeError(f"with: {other.name!r} is a {other.type.lower()}, not a mesh")
    if mesh.shape_keys is not None:
        raise ValueError(f"{obj.name!r} has shape keys, which a new mesh would lose")
    depsgraph = bpy.context.evaluated_depsgraph_get()
    if kind in {"JOIN", "FUSE"}:
        parts: list[bpy.types.Mesh] = []
        own = len(mesh.polygons)
        graph = bmesh.new()
        try:
            for other in others:
                part = bpy.data.meshes.new_from_object(other.evaluated_get(depsgraph), depsgraph=depsgraph)
                parts.append(part)
                part.transform(obj.matrix_world.inverted() @ other.matrix_world)
                if (obj.matrix_world.inverted() @ other.matrix_world).determinant() < 0.0:
                    part.flip_normals()
            # One skin is laid out anew, so what is plainly of one colour can share a material, and later one picture, in any case.
            apart = _laid_apart(obj, parts) if kind == "JOIN" else {entry.as_pointer() for entry in (mesh, *parts)}
            graph.from_mesh(mesh)
            looks = [_plain_look(entry) if mesh.as_pointer() in apart else None for entry in mesh.materials]
            for part in parts:
                slots = np.zeros(len(part.polygons), dtype=np.int32)
                part.polygons.foreach_get("material_index", slots)
                table: list[int] = []
                for material in part.materials:
                    look = _plain_look(material) if part.as_pointer() in apart else None
                    found = next((k for k, entry in enumerate(mesh.materials) if entry == material or (look is not None and look == looks[k])), None)
                    if found is None:
                        mesh.materials.append(material)
                        looks.append(look)
                        found = len(looks) - 1
                    table.append(found)
                if table:
                    part.polygons.foreach_set("material_index", np.array(table, dtype=np.int32)[np.clip(slots, 0, len(table) - 1)])
                _same_uv_name(part, mesh)
                graph.from_mesh(part)
            graph.to_mesh(mesh)
            if LAID_OUT in mesh:  # still laid out by hand's own rules when all that joined it is
                whole_ = all(part.get(LAID_OUT) == len(part.polygons) for part in parts) and mesh[LAID_OUT] == own
                mesh[LAID_OUT] = len(mesh.polygons) if whole_ else -1
                if not all(LAID_OUT in part for part in parts):
                    del mesh[LAID_OUT]
        finally:
            graph.free()
            for part in parts:
                bpy.data.meshes.remove(part)
        mesh.update()
        if kind == "FUSE":
            edge = (5.0 if cell is None else number(cell, "cell", low=0.5, high=1000.0)) * _pixel(work, obj)
            scale = float(np.cbrt(abs(obj.matrix_world.to_3x3().determinant())))
            rounds = whole(smooth, "smooth", low=0, high=200)
            before = cast(bpy.types.Mesh, mesh.copy()) if is_pictured(mesh) else None
            try:
                _sculpt.remesh(obj, edge * scale)
                fused = cast(bpy.types.Mesh, obj.data)
                fused[LAID_OUT] = 0  # each face got the UVs of what was near, which lie all over each other
                if rounds:
                    world = work.world(obj, fused)
                    _ = offset(work, obj, _evened(fused, world, rounds) - world)
                if before is not None:
                    carried(work, obj, before)
            finally:
                if before is not None:
                    bpy.data.meshes.remove(before)
    else:
        _each_material_once(obj, mesh)
        made = _cut_by(obj, mesh, others, 'DIFFERENCE' if kind == "CUT" else 'INTERSECT')
        if not len(made.polygons):
            bpy.data.meshes.remove(made)
            raise ValueError(f"nothing of {obj.name!r} would be left")
        _walls_as_the_rest(mesh, made)
        take_over(work, mesh, made)
    if not keep:
        for other in others:
            taken_out(work, other)
    work.touch(obj)
    return {"on": obj.name, "faces": len(cast(bpy.types.Mesh, obj.data).polygons), "with": [] if keep else names}


def _spots(mesh: bpy.types.Mesh, into: Matrix | None = None) -> Floats:
    """Where the vertices are, in another thing's own space with ``into``."""
    places = np.zeros(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", places)
    turn = np.array(Matrix() if into is None else into)
    return places.reshape(-1, 3).astype(np.float64) @ turn[:3, :3].T + turn[:3, 3]


def _reach(spots: Floats, label: npt.NDArray[np.int32], count: int) -> tuple[Floats, Floats]:
    """The lowest and the highest corner of each piece."""
    lows, highs = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
    np.minimum.at(lows, label, spots)
    np.maximum.at(highs, label, spots)
    return lows, highs


def _pieces(mesh: bpy.types.Mesh) -> tuple[npt.NDArray[np.int32], int]:
    """Which piece each vertex is part of, and how many pieces there are. The inner skin of a hollow body, which faces inwards, goes with the outer one."""
    ends = np.zeros(2 * len(mesh.edges), dtype=np.int32)
    mesh.edges.foreach_get("vertices", ends)
    names, inverse = np.unique(components(len(mesh.vertices), ends.reshape(-1, 2)), return_inverse=True)
    label = inverse.astype(np.int32)
    if len(names) < 2:
        return label, len(names)
    spots = _spots(mesh)
    lows, highs = _reach(spots, label, len(names))
    corners = np.zeros(3 * len(mesh.loop_triangles), dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", corners)
    corners = corners.reshape(-1, 3)
    own = label[corners[:, 0]]
    sides = [spots[corners[:, k]] - lows[own] for k in range(3)]
    room = np.bincount(own, weights=np.einsum("ij,ij->i", sides[0], np.cross(sides[1], sides[2])), minlength=len(names))
    size = np.prod(highs - lows, axis=1)
    home = np.arange(len(names))
    for piece in np.flatnonzero(room < 0.0).tolist():
        around = np.flatnonzero((room > 0.0) & (lows <= lows[piece]).all(axis=1) & (highs >= highs[piece]).all(axis=1))
        if len(around):
            home[piece] = around[np.argmin(size[around])]
    names, home = np.unique(home, return_inverse=True)
    return home[label].astype(np.int32), len(names)


def _only(mesh: bpy.types.Mesh, wanted: Bools) -> bpy.types.Mesh:
    """A copy of a mesh with these vertices alone, and all that is stored on them and their faces."""
    out = cast(bpy.types.Mesh, mesh.copy())
    graph = bmesh.new()
    try:
        graph.from_mesh(out)
        graph.verts.ensure_lookup_table()
        bmesh.ops.delete(graph, geom=[graph.verts[k] for k in np.flatnonzero(~wanted).tolist()], context='VERTS')
        graph.to_mesh(out)
    finally:
        graph.free()
    return out


def _piece_by_piece(other: bpy.types.Object, depsgraph: bpy.types.Depsgraph) -> list[bpy.types.Object]:
    """An object as it is seen, as one object for each of its pieces: itself, when it is of one piece."""
    seen = bpy.data.meshes.new_from_object(other.evaluated_get(depsgraph), depsgraph=depsgraph)
    try:
        label, count = _pieces(seen)
        if count < 2:
            return [other]
        out: list[bpy.types.Object] = []
        for piece in range(count):
            out.append(bpy.data.objects.new(".hand_part", _only(seen, label == piece)))
            out[-1].matrix_world = other.matrix_world.copy()
        return out
    finally:
        bpy.data.meshes.remove(seen)


def _cut_by(obj: bpy.types.Object, mesh: bpy.types.Mesh, others: Sequence[bpy.types.Object], operation: Any) -> bpy.types.Mesh:
    """What is left of a mesh once others are cut out of it, or of what it shares with them, as a mesh of its own.

    Blender's exact cut takes a thing for one solid. One of many pieces pushed into each other, as a wall of stones is, it leaves whole or empties: so
    each piece that the others reach is cut by itself, by each of theirs, and the rest stays as it is.
    """
    depsgraph = bpy.context.evaluated_depsgraph_get()
    label, count = _pieces(mesh)
    lows, highs = _reach(_spots(mesh), label, count)
    tools = [_piece_by_piece(other, depsgraph) for other in others]
    if count == 1 and all(len(entry) == 1 for entry in tools):
        return _cut_whole(obj, others, operation)
    kept: list[bpy.types.Mesh] = []
    try:
        near: dict[bpy.types.Object, Bools] = {}
        for other, entry in zip(others, tools, strict=True):
            for tool in entry:
                seen = bpy.data.meshes.new_from_object((other if tool == other else tool).evaluated_get(depsgraph), depsgraph=depsgraph)
                at = _reach(_spots(seen, obj.matrix_world.inverted() @ other.matrix_world), np.zeros(len(seen.vertices), dtype=np.int32), 1)
                bpy.data.meshes.remove(seen)
                near[tool] = (lows <= at[1]).all(axis=1) & (highs >= at[0]).all(axis=1)
        cuts = [tuple(tool for entry in tools for tool in entry)] if operation == 'DIFFERENCE' else list(product(*tools))
        met = np.logical_or.reduce([near[tool] for cut in cuts for tool in cut])
        if operation == 'DIFFERENCE' and not met.all():
            kept.append(_only(mesh, ~met[label]))
        reached = _only(mesh, met[label])
        kept.append(reached)
        inner = label[met[label]]
        for piece in np.flatnonzero(met).tolist():
            part = _only(reached, inner == piece)
            try:
                obj.data = part
                for cut in cuts:
                    using = [tool for tool in cut if near[tool][piece]]
                    if operation == 'DIFFERENCE' or len(using) == len(cut):
                        kept.append(_cut_whole(obj, using, operation))
            finally:
                obj.data = mesh
                bpy.data.meshes.remove(part)
        made = _only(mesh, np.zeros(len(mesh.vertices), dtype=bool))
        for key in list(made.keys()):
            del made[key]
        _with_slots(made, *_one_after_another(made, [part for part in kept if part != reached]))
        return made
    finally:
        for part in kept:
            bpy.data.meshes.remove(part)
        for tool in [tool for other, entry in zip(others, tools, strict=True) for tool in entry if tool != other]:
            bpy.data.meshes.remove(cast(bpy.types.Mesh, tool.data))


def _one_after_another(made: bpy.types.Mesh, parts: Sequence[bpy.types.Mesh]) -> tuple[list[bpy.types.Material | None], npt.NDArray[np.int32]]:
    """Fill a mesh with others; the materials it then needs, each once, and the slot of each face."""
    materials: list[bpy.types.Material | None] = []
    slots: list[npt.NDArray[np.int32]] = []
    graph = bmesh.new()
    try:
        for part in parts:
            table: list[int] = []
            for material in list(part.materials) or [None]:
                if material not in materials:
                    materials.append(material)
                table.append(materials.index(material))
            slots.append(np.array(table, dtype=np.int32)[_slots_of(part)])
            graph.from_mesh(part)
        graph.to_mesh(made)
    finally:
        graph.free()
    return materials, np.concatenate(slots) if slots else np.zeros(0, dtype=np.int32)


def _cut_whole(obj: bpy.types.Object, others: Sequence[bpy.types.Object], operation: Any) -> bpy.types.Mesh:
    for other in others:
        added = cast(bpy.types.BooleanModifier, obj.modifiers.new("Hand Cut", 'BOOLEAN'))
        added.operation = operation
        added.object = other
        added.solver = 'EXACT'
    live = [modifier for modifier in obj.modifiers if not modifier.name.startswith("Hand Cut")]
    shown_ = [modifier.show_viewport for modifier in live]
    try:
        for modifier in live:
            modifier.show_viewport = False
        depsgraph = bpy.context.evaluated_depsgraph_get()
        return bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph), preserve_all_data_layers=True, depsgraph=depsgraph)
    finally:
        for modifier, was in zip(live, shown_, strict=True):
            modifier.show_viewport = was
        for modifier in [entry for entry in obj.modifiers if entry.name.startswith("Hand Cut")]:
            obj.modifiers.remove(modifier)


def _slots_of(mesh: bpy.types.Mesh) -> npt.NDArray[np.int32]:
    slots = np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("material_index", slots)
    return np.clip(slots, 0, max(len(mesh.materials) - 1, 0))


def _with_slots(mesh: bpy.types.Mesh, materials: Sequence[bpy.types.Material | None], slots: npt.NDArray[np.int32]) -> None:
    mesh.materials.clear()
    for material in materials:
        mesh.materials.append(material)
    mesh.polygons.foreach_set("material_index", slots.astype(np.int32))
    mesh.update()


def _each_material_once(obj: bpy.types.Object, mesh: bpy.types.Mesh) -> None:
    """Before a cut: Blender's keeps one slot for each material and leaves the faces where they were, so that those of a second slot with the same one
    would get whatever comes after it."""
    materials = list(mesh.materials)
    known = [materials.index(material) for material in materials]
    if known == list(range(len(materials))) or any(slot.link == 'OBJECT' for slot in obj.material_slots):
        return
    kept = sorted(set(known))
    slots = np.array([kept.index(first) for first in known], dtype=np.int32)[_slots_of(mesh)]
    _with_slots(mesh, [materials[k] for k in kept], slots)


def _walls_as_the_rest(mesh: bpy.types.Mesh, made: bpy.types.Mesh) -> None:
    """After a cut with a thing that has no material: the new walls get the one that most of the thing has."""
    materials, slots = list(made.materials), _slots_of(made)
    if not len(mesh.materials) or None in list(mesh.materials) or None not in materials:
        return
    most = mesh.materials[int(np.bincount(_slots_of(mesh)).argmax())]
    if most is None:
        return
    kept = [material for material in materials if material is not None]
    _with_slots(made, kept, np.array([kept.index(most if material is None else material) for material in materials], dtype=np.int32)[slots])


def _plain_look(material: bpy.types.Material | None) -> tuple[object, ...] | None:
    """What a material of one colour looks like, to know another like it; None for any other material."""
    tree = None if material is None else material.node_tree
    if tree is None or sorted(node.type for node in tree.nodes) != ['BSDF_PRINCIPLED', 'OUTPUT_MATERIAL']:
        return None
    shader = next(node for node in tree.nodes if node.type == 'BSDF_PRINCIPLED')
    out: list[object] = []
    for socket in shader.inputs:
        value: Any = getattr(socket, "default_value", None)
        if isinstance(value, float):
            value = round(value, 5)
        elif value is not None and hasattr(value, "__len__") and not isinstance(value, str):
            value = tuple(round(float(v), 5) for v in value)
        out.append(value)
    return tuple(out)


def _laid_apart(obj: bpy.types.Object, parts: Sequence[bpy.types.Mesh]) -> set[int]:
    """Before parts become one object: give the UVs of those that no texture is painted for places of their own, so that
    one texture can serve them all. Which meshes these are, by address."""
    own = cast(bpy.types.Mesh, obj.data)
    plain = [mesh for mesh in (own, *parts) if len(mesh.uv_layers) and len(mesh.polygons)
             and all(_plain_look(material) is not None for material in mesh.materials)]
    if len(plain) < 2:
        return set()
    holders: list[bpy.types.Object] = []
    try:
        for mesh in plain:
            if mesh != own:
                holders.append(bpy.data.objects.new(".hand_part", mesh))
                holders[-1].matrix_world = obj.matrix_world.copy()
        _ = uv.pack([*([obj] if own in plain else []), *holders], texture_size=2048, margin_px=6, keep_density=False)
    except ValueError:  # too many islands for one texture: each keeps its own
        return set()
    finally:
        for holder in holders:
            bpy.data.objects.remove(holder)
    return {mesh.as_pointer() for mesh in plain}


def _same_uv_name(part: bpy.types.Mesh, mesh: bpy.types.Mesh) -> None:
    if len(part.uv_layers) and len(mesh.uv_layers):
        active, own = part.uv_layers.active, mesh.uv_layers.active
        if active is not None and own is not None and active.name != own.name and part.uv_layers.get(own.name) is None:
            active.name = own.name


def _evened(mesh: bpy.types.Mesh, places: Floats, rounds: int) -> Floats:
    """Where a mesh's vertices go when it is smoothed without shrinking (Taubin); its open edges stay."""
    count = len(places)
    ends = np.empty(2 * len(mesh.edges), dtype=np.int32)
    mesh.edges.foreach_get("vertices", ends)
    corners = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("edge_index", corners)
    many = np.maximum(np.bincount(ends, minlength=count), 1)[:, None]
    a, b = ends.reshape(-1, 2).T
    free = np.ones((count, 1))
    free[ends.reshape(-1, 2)[np.bincount(corners, minlength=len(mesh.edges)) < 2]] = 0.0
    places = places.copy()
    for _round in range(rounds):
        for step in (0.5, -0.53):
            near = np.column_stack([np.bincount(a, places[b, k], count) + np.bincount(b, places[a, k], count) for k in range(3)]) / many
            places += step * free * (near - places)
    return places
