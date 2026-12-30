# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The step of ``agent.hand.do`` that lays many copies of a small thing over a form: leaves on a crown, feathers, fur, scales, shingles.

The copies are one mesh. They are shaded as the form under them is, so that a crown of flat leaves takes the light as one soft
mass, and they have the colour the form is painted with where they grow.
"""

from __future__ import annotations

__all__ = ("Thing", "coat", "filled", "thing_of", "wound")

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import _agent
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from .._eye import see
from .._numbers import number, shown, whole
from .._strokes import inside
from .._surface import world_matrix
from ._eyes import own_faces, things
from ._paint import noise_at, shows_at, with_vertices
from ._picture import Paints, colours_on, paints_of
from ._picture import skin as paint_skin
from ._place import apart_from, size_range
from ._work import GROWN, LAID_OUT, SHEER, Work, check_colour, path_arg, resampled

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]

WHERE = ("UP", "FLAT", "DOWN", "SIDE", "LIP", "CAVITY")
TOWARD = ("UP", "DOWN")

_MOST = 20_000  # copies
_MOST_CORNERS = 1_000_000
_TRIED = 14  # places tried for each copy
_RARE = 5  # so many times more where there is little of what is looked for: a brink, a crack
_ROWS = 12  # heights at which what hangs is held off its wall
_ROUND = 12  # ways looked in for a drop
_LEVEL = 0.6  # how far up what counts as the top of a ledge is turned
_HOLLOW = 0.8  # how much nearer the form is over a crack than over a plain
_DOWN = Vector((0.0, 0.0, -1.0))


@dataclass(eq=False)
class _Skin:
    """The form that is covered, as it shows, in world space."""

    world: Floats
    tris: npt.NDArray[np.int32]
    loops: npt.NDArray[np.int32]
    normals: Floats  # each corner
    slots: npt.NDArray[np.int32]  # each triangle's material
    uvs: npt.NDArray[np.float32] | None
    tints: npt.NDArray[np.float32] | None  # each corner's painted colour
    tree: BVHTree

    def normals_at(self, triangles: Ints, places: Floats) -> Floats:
        """The normals at places on triangles."""
        weights = _shares(self.world[self.tris[triangles]], places)
        found = np.einsum("nk,nkj->nj", weights, self.normals[self.loops[triangles]])
        return found / np.maximum(np.linalg.norm(found, axis=1, keepdims=True), 1e-12)

    def nearest(self, places: Floats, otherwise: Floats) -> Floats:
        """The normals where the form is nearest to places."""
        found = [self.tree.find_nearest(Vector(place)) for place in places.tolist()]
        triangles = np.array([-1 if entry[2] is None else entry[2] for entry in found], dtype=np.int64)
        good = triangles >= 0
        out = otherwise.copy()
        spots = np.array([(0.0, 0.0, 0.0) if entry[0] is None else entry[0][:] for entry in found], dtype=np.float64).reshape(-1, 3)
        out[good] = self.normals_at(triangles[good], spots[good])
        return out

    def is_outside(self, places: Floats, ways: Floats, step: float) -> Bools:
        """Whether nothing of the form itself is over places of it: those inside another part of it are not outside."""
        out = np.ones(len(places), dtype=np.bool_)
        for k, (place, way) in enumerate(zip((places + ways * step).tolist(), ways.tolist(), strict=True)):
            hit = self.tree.ray_cast(Vector(place), Vector(way))
            out[k] = hit[1] is None or float(hit[1].dot(Vector(way))) <= 0.0
        return out

    def is_hollow(self, places: Floats, normals: Floats, wide: float) -> Bools:
        """Whether places lie in a crack or a joint, or at the foot of a wall: so far off them, more of the form is near."""
        out = np.zeros(len(places), dtype=np.bool_)
        for k, over in enumerate((places + normals * (0.5 * wide)).tolist()):
            far = self.tree.find_nearest(Vector(over))[3]
            out[k] = far is not None and far < 0.5 * _HOLLOW * wide
        return out

    def _drop(self, place: tuple[float, float, float], way: tuple[float, float], far: float, room: float, least: float = 0.0) -> float:
        """How many metres the form lies lower, so ``far`` off a place on it one way: inf where there is nothing, less than nothing where a wall is in between."""
        over, level = Vector((place[0], place[1], place[2] + room)), Vector((*way, 0.0))
        hit = self.tree.ray_cast(over + level * far, _DOWN)[0]
        drop = math.inf if hit is None else place[2] - hit.z
        # Beyond a wall that ray began inside the rock, and fell through it.
        return -math.inf if drop > least and self.tree.ray_cast(over, level, far)[0] is not None else drop

    def brinks(self, places: Floats, long: float) -> tuple[Ints, Floats, Floats]:
        """Which places have a drop beside them that what is ``long`` can hang down, where its brink is, and the level way out over it."""
        ways = [(math.cos(turn), math.sin(turn)) for turn in (np.arange(_ROUND) * (2.0 * math.pi / _ROUND)).tolist()]
        which: list[int] = []
        found: list[tuple[float, ...]] = []
        reach, deep, step, room = 0.5 * long, 0.8 * long, 0.25 * long, 0.3 * long
        for k, (x, y, z) in enumerate(places.tolist()):
            place = (x, y, z)
            over = [way for way in ways if self._drop(place, way, reach, room, deep) > deep]
            if not over or len(over) == _ROUND:  # a needle's top has no side to hang down
                continue
            east, north = sum(way[0] for way in over), sum(way[1] for way in over)
            off = math.hypot(east, north)
            out = (east / off, north / off) if off >= 0.5 else over[0]
            if self._drop(place, out, reach, room, deep) <= deep:
                out = over[0]
            near, far = 0.0, reach
            for _halved in range(6):
                middle = 0.5 * (near + far)
                near, far = (near, middle) if self._drop(place, out, middle, room, step) > step else (middle, far)
            down = self._drop(place, out, near, room, step) if near > 0.0 else 0.0
            which.append(k)
            found.append((x + out[0] * near, y + out[1] * near, z - down, *out, 0.0))
        table = np.array(found, dtype=np.float64).reshape(-1, 6)
        return np.array(which, dtype=np.int64), table[:, :3], table[:, 3:]

    def over_it(self, spots: Floats, ways: Floats, longs: Floats, down: Floats) -> Floats:
        """What hangs from a brink (each copy's corners, the way out from the wall, how long it is, and how far down it each corner is, 0 to 1), out where the
        wall bulges: below a bulge it hangs plumb. All of one height goes out alike, or a leaf that lies over a step would be torn long."""
        out = spots.copy()
        rows = np.minimum((down * _ROWS).astype(np.int64), _ROWS - 1)
        marks = np.append(0.0, (np.arange(_ROWS) + 0.2) / _ROWS)
        for k, (way, long) in enumerate(zip(ways.tolist(), longs.tolist(), strict=True)):
            outward, reach = Vector(way), 0.5 * long
            needed = np.zeros(_ROWS)
            for row, spot in zip(rows.tolist(), spots[k].tolist(), strict=True):
                near = self.tree.ray_cast(Vector(spot) + outward * reach, -outward, reach)[3]
                if near is not None:
                    needed[row] = max(needed[row], reach - near + 0.01 * long)
            out[k] += np.interp(down, marks, np.append(0.0, np.maximum.accumulate(needed)))[:, None] * ways[k]
        return out


def _shares(corners: Floats, places: Floats) -> Floats:
    """How much of each corner of a triangle is at a place on it."""
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    across = np.cross(b - a, c - a)
    size = np.maximum(np.einsum("nk,nk->n", across, across), 1e-30)
    second = np.einsum("nk,nk->n", np.cross(places - a, c - a), across) / size
    third = np.einsum("nk,nk->n", np.cross(b - a, places - a), across) / size
    weights = np.clip(np.column_stack([1.0 - second - third, second, third]), 0.0, None)
    return weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)


def _read(items: Any, prop: str, kind: Any, width: int = 1) -> Any:
    out = np.empty(len(items) * width, dtype=kind)
    items.foreach_get(prop, out)
    return out.reshape(-1, width) if width > 1 else out


def _skin(obj: bpy.types.Object, uv_map: str | None, attribute: str | None) -> _Skin:
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = cast(bpy.types.Mesh, evaluated.data)
    mesh.calc_loop_triangles()
    matrix = np.array(cast(Any, evaluated.matrix_world), dtype=np.float64)
    world = _read(mesh.vertices, "co", np.float32, 3).astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
    normals = _read(mesh.corner_normals, "vector", np.float32, 3).astype(np.float64) @ np.linalg.pinv(matrix[:3, :3])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    tris, loops = (_read(mesh.loop_triangles, prop, np.int32, 3) for prop in ("vertices", "loops"))
    faces = _read(mesh.loop_triangles, "polygon_index", np.int32)
    own = own_faces(mesh, tris)
    tris, loops, faces = tris[own], loops[own], faces[own]
    slots = _read(mesh.polygons, "material_index", np.int32)[faces]
    uvs = tints = None
    if uv_map is not None and mesh.uv_layers.get(uv_map) is not None:
        uvs = _read(mesh.uv_layers[uv_map].uv, "vector", np.float32, 2)
    found = None if not attribute else mesh.color_attributes.get(attribute)
    if found is not None:
        tints = _read(cast(Any, found).data, "color", np.float32, 4)
        if found.domain == 'POINT':
            tints = tints[_read(mesh.loops, "vertex_index", np.int32)]
    return _Skin(world, tris, loops, normals, slots, uvs, tints, BVHTree.FromPolygons(world.tolist(), tris.tolist()))


@dataclass(eq=False)
class Thing:
    """What is copied: its corners seen from its root, with x across it, y toward its tip and z out of the form."""

    places: Floats
    faces: npt.NDArray[np.int32]  # each corner's vertex
    starts: npt.NDArray[np.int32]
    normals: Floats  # each corner
    smooth: npt.NDArray[np.bool_]
    slots: npt.NDArray[np.int32]
    uvs: npt.NDArray[np.float32] | None
    materials: list[bpy.types.Material | None]
    mirrored: bool


def thing_of(work: Work, obj: bpy.types.Object) -> Thing:
    if not isinstance(obj.data, bpy.types.Mesh):
        raise TypeError(f"what: {obj.name!r} is a {obj.type.lower()}, not a mesh")
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = cast(bpy.types.Mesh, evaluated.data)
    if not len(mesh.polygons):
        raise ValueError(f"what: {obj.name!r} has no faces")
    matrix = np.array(cast(Any, evaluated.matrix_world), dtype=np.float64)[:3, :3]
    places = _read(mesh.vertices, "co", np.float32, 3).astype(np.float64) @ matrix.T
    normals = _read(mesh.corner_normals, "vector", np.float32, 3).astype(np.float64) @ np.linalg.pinv(matrix)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    faces, starts = _read(mesh.loops, "vertex_index", np.int32), _read(mesh.polygons, "loop_start", np.int32)
    mine = own_faces(mesh, faces[starts][:, None])  # without its outline: what is made of the copies has one of its own
    corners = np.repeat(mine, np.diff(np.append(starts, len(faces))))
    if not mine.all():
        used, faces = np.unique(faces[corners], return_inverse=True)
        starts = np.append(0, np.cumsum(np.diff(np.append(starts, len(corners)))[mine])[:-1]).astype(np.int32)
        places, normals, faces = places[used], normals[corners], faces.astype(np.int32)
    middle = places.mean(axis=0)
    _values, ways = np.linalg.eigh(np.cov((places - middle).T))
    out = ways[:, 0]  # its thinnest way
    facing = _read(mesh.polygons, "area", np.float32)[mine] @ (_read(mesh.polygons, "normal", np.float32, 3)[mine] @ np.linalg.pinv(matrix))
    if abs(float(facing @ out)) > 1e-6 * float(np.linalg.norm(facing)) + 1e-12:
        out = out * math.copysign(1.0, float(facing @ out))
    elif float(out @ work.view.direction) > 0.0:
        out = -out
    up = np.array((0.0, 0.0, 1.0)) if abs(out[2]) < 0.8 else np.array((0.0, 1.0, 0.0))
    up = up - out * float(up @ out)
    up /= np.linalg.norm(up)
    frame = np.column_stack([np.cross(up, out), up, out])
    seen = (places - middle) @ frame
    seen -= np.array((0.5 * (seen[:, 0].min() + seen[:, 0].max()), seen[:, 1].min(), 0.0))
    uvs = None if mesh.uv_layers.active is None else _read(mesh.uv_layers.active.uv, "vector", np.float32, 2)[corners]
    return Thing(seen, faces, starts, normals @ frame, _read(mesh.polygons, "use_smooth", np.bool_)[mine], _read(mesh.polygons, "material_index", np.int32)[mine], uvs,
                  [slot.material for slot in obj.material_slots], bool(np.linalg.det(matrix) < 0.0))


def _within(work: Work, skin: _Skin, drawn: Floats, room: float) -> Bools:
    """The triangles of a form that may show in what is drawn."""
    spots, depths = work.view.project(skin.world)
    spots = np.where((depths > 0.0)[:, None], spots, np.nan)[skin.tris]
    known = np.isfinite(spots).all(axis=2).any(axis=1)
    out = np.zeros(len(spots), dtype=np.bool_)
    mine = spots[known]
    out[known] = ((np.nanmax(mine, axis=1) >= drawn.min(axis=0) - room) & (np.nanmin(mine, axis=1) <= drawn.max(axis=0) + room)).all(axis=1)
    return out


def _candidates(skin: _Skin, many: int, rng: np.random.Generator, chosen: Bools | None) -> tuple[Ints, Floats, float]:
    """Places all over a form, or some triangles of it, as many on each part as it is large: their triangles and where they are; and its area."""
    corners = skin.world[skin.tris]
    size = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    if chosen is not None and chosen.any():  # a meadow is a small part of a valley
        size = np.where(chosen, size, 0.0)
    whole_ = float(size.sum())
    if not whole_ > 0.0:
        raise ValueError("the form to cover has no surface")
    triangles = rng.choice(len(size), size=many, p=size / whole_)
    first, second = np.sqrt(rng.random(many)), rng.random(many)
    shares = np.column_stack([1.0 - first, first * (1.0 - second), first * second])
    return triangles, np.einsum("nk,nkj->nj", shares, corners[triangles]), whole_


def _tangent(ways: Floats, normals: Floats, rng: np.random.Generator) -> Floats:
    """Directions laid down onto a surface; at random where they stand straight on it."""
    def laid(entries: Floats) -> Floats:
        return entries - normals * np.einsum("nk,nk->n", entries, normals)[:, None]

    out = laid(ways)
    for _try in range(4):
        long = np.linalg.norm(out, axis=1)
        poor = long < 0.05
        if not poor.any():
            break
        out[poor] = laid(rng.normal(size=ways.shape))[poor]
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def _way(work: Work, toward: object) -> Floats | None:
    """The way the tips go, in the world; None for every way."""
    if toward is None:
        return None
    if isinstance(toward, str):
        if toward.upper() not in TOWARD:
            raise ValueError(f"toward must be UP, DOWN or [dx, dy] in the picture, not {shown(toward)}")
        return np.array((0.0, 0.0, 1.0 if toward.upper() == "UP" else -1.0))
    drawn = path_arg([toward], "toward")[0]
    if not drawn.any():
        raise ValueError("toward: [0, 0] is no direction")
    way = work.step(drawn / float(np.linalg.norm(drawn)), 1.0)[0]
    return way / float(np.linalg.norm(way))


def filled(name: str, places: Floats, faces: npt.NDArray[np.int64], starts: npt.NDArray[np.int64], smooth: Bools, slots: Ints) -> bpy.types.Mesh:
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(places))
    mesh.vertices.foreach_set("co", cast(Any, places.astype(np.float32).ravel()))
    mesh.loops.add(len(faces))
    mesh.loops.foreach_set("vertex_index", cast(Any, faces.astype(np.int32)))
    mesh.polygons.add(len(starts))
    mesh.polygons.foreach_set("loop_start", cast(Any, starts.astype(np.int32)))
    mesh.polygons.foreach_set("use_smooth", cast(Any, smooth))
    mesh.polygons.foreach_set("material_index", cast(Any, slots.astype(np.int32)))
    mesh.update(calc_edges=True)
    return mesh


def coat(work: Work, *, what: object, count: int = 300, size: object = (0.8, 1.2), apart: float | None = None, tilt: float = 0.4,
         toward: object = None, turn: float | None = None, lift: float = 0.0, shade: float = 1.0, colours: str = "FORM",
         vary: float = 0.3, tips: object = None, tipped: float = 0.5, sheer: float = 0.0, under: bool = False, drifts: float = 0.0, area: object = None, path: object = None, width: float = 60, through: bool = False,
         where: str | None = None, spare: object = None, name: str = "Coat", on: str | None = None, seed: int = 0) -> dict[str, Any]:
    """Lay copies of a small thing all over a form, as one mesh that is shaded and coloured as the form is."""
    sources = things(what, "what")
    spared = [] if spare is None else things(spare, "spare")
    outline = None if area is None else path_arg(area, "area", least=3)
    stroke = None if path is None else path_arg(path, "path")
    if outline is not None and stroke is not None:
        raise ValueError("give 'area' (an outline) or 'path' (a stroke), or neither for all of the form")
    drawn = outline if outline is not None else stroke
    if drawn is None and on is None and work.on is None:
        raise ValueError("on: name the form to cover, or draw an 'area' or a 'path' on it")
    form = work.target(np.zeros((1, 2)) if drawn is None else drawn, on, edit=bool(under))
    if form in sources:
        raise ValueError(f"what: {form.name!r} is the form that is covered")
    many = whole(count, "count", low=1, high=_MOST)
    side = None if where is None else str(where).upper()
    if side is not None and side not in WHERE:
        raise ValueError(f"where must be one of {', '.join(WHERE)}, not {shown(where)}")
    colouring = str(colours).upper()
    if colouring not in {"FORM", "OWN"}:
        raise ValueError(f"colours must be FORM (as the form is painted) or OWN (as the thing is), not {shown(colours)}")
    end, turned = None if tips is None else check_colour(tips, "tips"), number(tipped, "tipped", low=0.0, high=1.0)
    if end is not None and colouring == "OWN":
        raise ValueError("tips: only copies with the form's colours turn to another at their tips; leave 'colours' out, or paint the thing itself")
    low, high = size_range(size, "size")
    deep = number(sheer, "sheer", low=0.0, high=100.0)
    if under and deep <= 0.0:
        raise ValueError("under: this lets the sun into what shows between the leaves as deep as into them; say how deep with 'sheer'")
    if side == "LIP" and toward is None:
        toward = "DOWN"
    way, uneven = _way(work, toward), number(drifts, "drifts", low=0.0, high=1.0)
    lean, out = number(tilt, "tilt", low=0.0, high=1.0), number(lift, "lift", low=-1e4, high=1e4)
    like, stray = number(shade, "shade", low=0.0, high=1.0), number(vary, "vary", low=0.0, high=10.0)
    swing = math.radians(number(turn, "turn", low=0.0, high=180.0) if turn is not None else 180.0 if toward is None else 12.0)
    rng = np.random.default_rng(whole(seed, "seed", low=0, high=2**31))
    copied = [thing_of(work, source) for source in sources]
    if many * max(len(thing.faces) for thing in copied) > _MOST_CORNERS:
        raise ValueError(f"that is over {_MOST_CORNERS:,} face corners: give a smaller 'count', or draw 'what' with fewer faces")

    paints = [paints_of(slot.material) for slot in form.material_slots]
    from_form = colouring == "FORM"
    base = cast(bpy.types.Mesh, form.data)
    active = next((layer.name for layer in base.uv_layers if layer.active_render), None)
    uv_map = next((entry.uv_map or active for entry in paints if entry.image is not None), None) if from_form else None
    attribute = next((entry.attribute for entry in paints if entry.attribute is not None), None) if from_form else None
    if attribute == "" and base.color_attributes.active_color is not None:
        attribute = base.color_attributes.active_color.name
    skin = _skin(form, uv_map, attribute)

    # Where they grow.
    chosen = None if drawn is None else _within(work, skin, drawn, 0.0 if outline is not None else number(width, "width", low=1.0, high=4000.0))
    long = 0.5 * (low + high) * float(np.mean([thing.places[:, 1].max() for thing in copied]))
    if side == "LIP":  # only what is about level has a brink
        level = skin.normals[skin.loops].mean(axis=1)[:, 2] > _LEVEL
        chosen = level if chosen is None else chosen & level
    tried = _TRIED * (_RARE if side in {"LIP", "CAVITY"} else 1)
    triangles, places, surface = _candidates(skin, min(tried * many + 200, 60_000 + many), rng, chosen)
    normals = skin.normals_at(triangles, places)
    good = np.ones(len(places), dtype=np.bool_)
    if side is not None:
        height = normals[:, 2]
        good &= (height > 0.35 if side == "UP" else height > 0.8 if side == "FLAT" else height < -0.35 if side == "DOWN" else np.abs(height) < 0.65 if side == "SIDE"
                 else height > _LEVEL if side == "LIP" else height > -0.35)
    if drawn is not None:
        spots, depths = work.view.project(places)
        if outline is not None:
            good &= inside(np.where(np.isfinite(spots), spots, -1e6), cast(Any, outline))
            work.marks.append(np.concatenate([outline, outline[:1]]))
        else:
            line, _along = resampled(drawn, 3.0)
            reach = 0.5 * number(width, "width", low=1.0, high=4000.0)
            on_it = np.zeros(len(spots), dtype=np.bool_)
            for point in line:
                on_it |= np.hypot(*(spots - point).T) <= reach
            good &= on_it
            work.marks.append(line)
        if not through:
            good &= shows_at(work, form, spots, depths, 0.01 * float(np.ptp(skin.world, axis=0).max()))
    kept = np.flatnonzero(good)
    kept = kept[skin.is_outside(places[kept], normals[kept], 1e-4 * float(np.ptp(skin.world, axis=0).max()))]
    inner, over = places.copy(), np.zeros((len(places), 3))  # where on the ledge each was, and the way out over the brink
    if side == "CAVITY" and len(kept):
        kept = kept[skin.is_hollow(places[kept], normals[kept], long)]
    elif side == "LIP" and len(kept):
        some, brinks, outs_ = skin.brinks(places[kept], long)
        kept = kept[some]
        places[kept], over[kept] = brinks, outs_
    if not len(kept):
        lacks = {"LIP": f" with a drop of {long:.3g} m beside it, as long as they are", "CAVITY": f" with a crack about {long:.3g} m wide, as they are long"}
        raise ValueError(f"there is nothing of {form.name!r} there to cover{lacks.get(side or '', '')}")
    if spared:
        kept = kept[~_before(work, form, spared, places[kept], over[kept], long, max(float(np.ptp(thing.places[:, 0])) for thing in copied) * high)]
        if not len(kept):
            raise ValueError(f"spare: all that grew on {form.name!r} there would hide {', '.join(repr(obj.name) for obj in spared)}: give smaller copies or another area")
    room = surface * len(kept) / len(places)
    # As far from each other as so many can be, or bare patches stay between them.
    gap = 0.85 * math.sqrt(room / many) if apart is None else number(apart, "apart", low=0.0, high=1e5)
    taken = apart_from(places[kept], many, gap)
    while apart is None and len(taken) < min(many, len(kept)):
        gap *= min(math.sqrt(len(taken) / many), 0.99)
        taken = apart_from(places[kept], many, gap)
    taken = kept[taken]
    if len(taken) < many:
        work.note(f"there was room for {len(taken)} of {many}, {gap:.3g} m apart; give a smaller 'apart' for more")
    triangles, places, normals = triangles[taken], places[taken], normals[taken]
    count_ = len(taken)

    # How each lies: its tip along the form, then raised off it.
    ways = rng.normal(size=(count_, 3)) if way is None else np.tile(way, (count_, 1))
    grown_on = normals  # what they are shaded as at their roots
    if side == "LIP":  # they hang down the wall under the brink
        normals = over[taken]
    along = _tangent(ways, normals, rng)
    angle = rng.uniform(-swing, swing, count_)[:, None]
    along = along * np.cos(angle) + np.cross(normals, along) * np.sin(angle)
    raised = (np.clip(lean * rng.uniform(0.6, 1.4, count_), 0.0, 1.0) * 0.5 * math.pi)[:, None]
    tips = along * np.cos(raised) + normals * np.sin(raised)
    outs = normals * np.cos(raised) - along * np.sin(raised)
    frames = np.stack([np.cross(tips, outs), tips, outs], axis=2)
    scales = rng.uniform(low, high, count_)
    if uneven > 0.0:  # tall in one patch and short in the next, as grass grows
        patch = noise_at(places / max(0.11 * math.sqrt(room), 4.0 * gap), 31) - 0.5
        scales = scales * np.clip(1.0 + 2.6 * uneven * patch, 0.25, 2.0)
    pixel = work.view.pixel_size(float(np.median(work.view.project(places)[1]))) if out else 0.0
    roots = places + normals * (out * pixel)

    if from_form and stray > 0.0 and count_ > 1:  # the colour of a place near by, so that neighbours differ
        near = inner[taken] + rng.normal(size=(count_, 3)) * stray * max(gap, math.sqrt(room / many))
        hits = [skin.tree.find_nearest(Vector(place)) for place in near.tolist()]
        colour_tris = np.array([was if hit[2] is None else hit[2] for hit, was in zip(hits, triangles.tolist(), strict=True)], dtype=np.int64)
        colour_at = np.array([place if hit[0] is None else hit[0][:] for hit, place in zip(hits, places.tolist(), strict=True)])
    else:
        colour_tris, colour_at = triangles, inner[taken]
    shares = _shares(skin.world[skin.tris[colour_tris]], colour_at)

    # One mesh of them all.
    kinds = rng.integers(len(copied), size=count_)
    verts: list[Floats] = []
    corners: list[Ints] = []
    starts: list[Ints] = []
    smooth: list[Bools] = []
    slots: list[Ints] = []
    shading: list[Floats] = []
    uvs: list[Any] = []
    tints: list[Any] = []
    heights: list[Floats] = []  # of each vertex, from its root 0 to its tip 1
    owners: list[Ints] = []
    materials: list[bpy.types.Material | None] = [slot.material for slot in form.material_slots] if from_form and end is None else []
    first_vert = first_corner = 0
    for kind, thing in enumerate(copied):
        mine = np.flatnonzero(kinds == kind)
        if not len(mine):
            continue
        spots = roots[mine][:, None] + np.einsum("nij,vj->nvi", frames[mine], thing.places) * scales[mine][:, None, None]
        if side == "LIP":
            length = float(thing.places[:, 1].max())
            spots = skin.over_it(spots, normals[mine], scales[mine] * length, np.clip(thing.places[:, 1] / max(length, 1e-12), 0.0, 1.0))
        verts.append(spots.reshape(-1, 3))
        heights.append(np.tile(np.clip(thing.places[:, 1] / max(float(thing.places[:, 1].max()), 1e-12), 0.0, 1.0), len(mine)))
        owners.append(np.repeat(mine, len(thing.places)))
        table, begin, size_of = wound(thing)
        corners.append((np.arange(len(mine))[:, None] * len(thing.places) + table + first_vert).ravel())
        starts.append((np.arange(len(mine))[:, None] * len(table) + begin + first_corner).ravel())
        smooth.append(np.tile(thing.smooth, len(mine)))
        order = size_of
        own = np.einsum("nij,cj->nci", frames[mine], thing.normals[order])
        shading.append(_shaded(skin, thing, roots[mine], grown_on[mine], frames[mine], scales[mine], own, table, like).reshape(-1, 3))
        if end is not None:
            slots.append(np.zeros(len(begin) * len(mine), dtype=np.int64))
        elif from_form:
            slots.append(np.repeat(skin.slots[colour_tris[mine]].astype(np.int64), len(begin)))
        else:
            at = len(materials)
            materials.extend(thing.materials or [None])
            slots.append(np.tile(thing.slots.astype(np.int64) + at, len(mine)))
        if skin.uvs is not None:
            spot = np.einsum("nk,nkj->nj", shares[mine], skin.uvs[skin.loops[colour_tris[mine]]])
            uvs.append(np.repeat(spot, len(table), axis=0))
        else:
            uvs.append(np.tile(np.zeros((len(table), 2)) if thing.uvs is None else thing.uvs[order], (len(mine), 1)))
        if skin.tints is not None:
            tints.append(np.repeat(np.einsum("nk,nkj->nj", shares[mine], skin.tints[skin.loops[colour_tris[mine]]]), len(table), axis=0))
        first_vert += len(mine) * len(thing.places)
        first_corner += len(mine) * len(table)

    points = np.concatenate(verts)
    middle = 0.5 * (points.min(axis=0) + points.max(axis=0))
    mesh = filled(name, points - middle, np.concatenate(corners), np.concatenate(starts), np.concatenate(smooth), np.concatenate(slots))
    cast(Any, mesh.uv_layers.new(name=uv_map or "UVMap")).uv.foreach_set("vector", np.concatenate(uvs).astype(np.float32).ravel())
    if tints and attribute and end is None:
        layer = cast(Any, mesh.color_attributes.new(attribute, 'FLOAT_COLOR', 'CORNER'))
        layer.data.foreach_set("color", np.concatenate(tints).astype(np.float32).ravel())
        mesh.color_attributes.active_color = layer
    for material in materials:
        mesh.materials.append(material)
    mesh.normals_split_custom_set(cast(Any, np.concatenate(shading).astype(np.float32)))
    if deep > 0.0:
        let_through(mesh, deep)
        base[GROWN] = 1
        if under:  # what shows between the leaves is more leaves, or turf: left as it is, it is black flecks in what glows
            let_through(form.data, deep, _beside(form, places, 2.5 * max(gap, math.sqrt(room / many))))
    if skin.uvs is None:
        mesh[LAID_OUT] = 0  # its copies lie over each other in the UV map: painted, it is laid out anew
    obj = bpy.data.objects.new(name, mesh)
    obj.location = middle.tolist()
    collection = bpy.context.collection
    assert collection is not None
    collection.objects.link(obj)
    bpy.context.view_layer.update()
    _ = work.made(obj)
    if end is not None:
        evaluated = cast(bpy.types.Mesh, form.evaluated_get(bpy.context.evaluated_depsgraph_get()).data)
        evaluated.calc_loop_triangles()
        grown = colours_on(paint_skin(evaluated), skin.slots[colour_tris], colour_tris, skin.tris[colour_tris], shares)
        _tip(work, obj, grown[np.concatenate(owners)], np.concatenate(heights)[:, None], end, turned)
    return {"made": obj.name, "copies": count_, "faces": len(mesh.polygons), "metres_apart": round(gap, 4)}


def _before(work: Work, form: bpy.types.Object, spared: list[bpy.types.Object], places: Floats, outs: Floats, long: float, wide: float) -> Bools:
    """Which places are so near to things in the picture that a copy which grows there may hide some of them. ``outs``: the way out over a
    brink, for what hangs down from it; what does not may lie any way round."""
    view = work.view
    sight = see(view, only={obj.session_uid for obj in (form, *spared)})
    theirs = np.array([*(entry.owner in spared for entry in sight.parts), False])[sight.part]
    if not theirs.any():
        work.note(f"spare: nothing of {', '.join(repr(obj.name) for obj in spared)} shows in this view")
        return np.zeros(len(places), dtype=np.bool_)
    tall, across = theirs.shape
    away = np.frombuffer(_agent.distance_transform(np.ascontiguousarray(theirs, dtype=np.uint8), across, tall), dtype=np.float32).reshape(tall, across)
    hangs = np.linalg.norm(outs, axis=1) > 0.0
    hides = np.zeros(len(places), dtype=np.bool_)
    for share in np.linspace(0.0, 1.0, 9) if hangs.any() else (0.0,):  # down along each
        spots, depths = view.project(places - np.where(hangs, share * long, 0.0)[:, None] * (0.0, 0.0, 1.0))
        good = np.flatnonzero(np.isfinite(spots).all(axis=1) & (depths > 0.0))
        spots, metres = spots[good], view.pixel_size(1.0) * (depths[good] if view.perspective else 1.0)
        inner = np.clip(spots, 0.0, (across - 1, tall - 1))
        columns, rows = inner.astype(np.int64).T
        beyond = np.linalg.norm(spots - inner, axis=1)  # for what grows outside the picture and hangs into it
        hides[good] |= away[rows, columns] + beyond < np.where(hangs[good], 0.5 * wide, long) / metres + 1.0
    return hides


def let_through(mesh: Any, deep: float | npt.NDArray[np.float64], only: Bools | None = None) -> None:
    """Note how many metres deep the sun shines into a mesh, or into some vertices of it."""
    kept = mesh.attributes.get(SHEER) or mesh.attributes.new(SHEER, 'FLOAT', 'POINT')
    values = np.zeros(len(mesh.vertices), dtype=np.float32)
    kept.data.foreach_get("value", values)
    values[slice(None) if only is None else only] = deep
    kept.data.foreach_set("value", values)


def _beside(form: bpy.types.Object, places: Floats, reach: float) -> Bools:
    """Which vertices of a form have one of the places within ``reach`` metres."""
    mesh = cast(bpy.types.Mesh, form.data)
    flat = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", flat)
    matrix = world_matrix(form)
    corners = flat.reshape(-1, 3).astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
    tree = KDTree(len(places))
    for k, place in enumerate(places.tolist()):
        tree.insert(place, k)
    tree.balance()
    out = np.zeros(len(corners), dtype=np.bool_)
    low, high = places.min(axis=0) - reach, places.max(axis=0) + reach
    for k in np.flatnonzero(((corners >= low) & (corners <= high)).all(axis=1)).tolist():
        out[k] = bool(tree.find_range(corners[k], reach))
    return out


def _tip(work: Work, obj: bpy.types.Object, colours: Floats, heights: Floats, end: Floats, turned: float) -> None:
    """Colour copies from what they grow on to another colour at their tips, a little darker at the root: so each is seen before the next."""
    name = with_vertices(work, obj, [Paints(colours.mean(axis=0))])
    share = turned * heights ** 1.3
    mixed = colours * (0.86 + 0.14 * np.minimum(2.0 * heights, 1.0)) * (1.0 - share) + end * share
    layer = cast(Any, cast(bpy.types.Mesh, obj.data).color_attributes[name])
    layer.data.foreach_set("color_srgb", np.column_stack([mixed, np.ones(len(mixed))]).clip(0.0, 1.0).astype(np.float32).ravel())


def wound(thing: Thing) -> tuple[Ints, Ints, Ints]:
    """A thing's corners in the order that faces them out: their vertices, where each face starts, which corner each was."""
    order = np.arange(len(thing.faces))
    if thing.mirrored:
        ends = np.append(thing.starts[1:], len(order))
        order = np.concatenate([np.arange(begin, end)[::-1] for begin, end in zip(thing.starts.tolist(), ends.tolist(), strict=True)])
    return thing.faces[order].astype(np.int64), thing.starts.astype(np.int64), order


def _shaded(skin: _Skin, thing: Thing, roots: Floats, normals: Floats, frames: Floats, scales: Floats, own: Floats, table: Ints,
            like: float) -> Floats:
    """The normals of the corners of copies: the form's, bent over each copy as the form bends there, or their own."""
    if like <= 0.0:
        return own
    low, high = thing.places.min(axis=0), thing.places.max(axis=0)
    long, wide = max(float(high[1] - low[1]), 1e-12), max(float(high[0] - low[0]), 1e-12)

    def at(spot: Sequence[float]) -> Floats:
        return skin.nearest(roots + np.einsum("nij,j->ni", frames, np.asarray(spot)) * scales[:, None], normals)

    tip, left, right = at((0.0, long, 0.0)), at((-0.5 * wide, 0.5 * long, 0.0)), at((0.5 * wide, 0.5 * long, 0.0))
    up, across = thing.places[table, 1] / long, thing.places[table, 0] / wide
    form = normals[:, None] * (1.0 - up)[None, :, None] + tip[:, None] * up[None, :, None] + (right - left)[:, None] * across[None, :, None]
    form /= np.maximum(np.linalg.norm(form, axis=2, keepdims=True), 1e-12)
    mixed = like * form + (1.0 - like) * own
    return mixed / np.maximum(np.linalg.norm(mixed, axis=2, keepdims=True), 1e-12)
