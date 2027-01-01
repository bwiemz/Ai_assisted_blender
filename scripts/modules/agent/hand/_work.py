# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
What every step of ``agent.hand.do`` works with: the view its pixels are of, what they land on, and a
journal that puts everything back when a step fails or is undone.

A mesh is kept by copying its data-block: Blender shares the arrays of a copy until one of the two
changes, so keeping a mesh costs only what a step then alters. Of a picture the painted part is kept.
"""

from __future__ import annotations

__all__ = ("AFTER", "CALM", "CAST_ON", "FACET", "FINISHED", "FLOW", "GROWN", "HEWN", "LAID_OUT", "LOCK", "SHEER", "THROUGH", "Journal", "Missed", "Work", "box_of", "check_colour", "flips", "history", "linear", "off_line", "path_arg", "point_arg", "replaced", "resampled",
           "smoothed", "symmetry", "through")

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector

from .._eye import Sight, see
from .._numbers import number, shown
from ..schema import suggest
from ._eyes import Held, beside, place_at
from ._keys import read_instead
from ._pixels import write_part

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]

_KEPT = ".hand_kept"
#: What a later module does when an earlier one is done with something: POSE with the work and the skeleton, WORLD with the scene.
AFTER: dict[str, Callable[..., None]] = {}
#: The object's property that says it is a lock of hair.
LOCK = "agent_hand_lock"
#: How hair runs, at each vertex of a lock: across it and along it, in metres, and how near a border of its tip that is, 0 to 1.
FLOW = "agent_hand_flow"
#: The property of a thing with how much the shadows of others show on it in LIT pictures, 0 to 1.
CAST_ON = "agent_hand_cast_on"
#: The property of a mesh made here: how many faces its own UVs were laid out for; 0 for none yet, -1 for not all of them.
LAID_OUT = "agent_hand_faces"
#: The property of a thing with the kind of finish it has.
FINISHED = "agent_hand_finish"
#: The mesh property with the size of the blocks that a rock was hewn into, in metres.
HEWN = "agent_hand_hewn"
#: The mesh property of a rock with few and great planes, which pictures chip less.
CALM = "agent_hand_calm"
#: The faces' value with the number of the plane each is a part of, in rock whose planes are known: each is laid out and painted by itself.
FACET = "agent_hand_facet"
#: The vertices' value with how many metres deep the sun shines into what grows there, in LIT pictures.
SHEER = "agent_hand_sheer"
#: The property of a thing with how many metres deep the sun shines into it, in LIT pictures: hair, a thin cloth.
THROUGH = "agent_hand_through"
#: The property of a thing that shines with how many metres its light reaches, in LIT pictures.
THROWS = "agent_hand_throws"
#: The property of a ground with how rough its paint is close by, 0 to 1, in LIT pictures: gravel, sand, soil, which no texture of a land has room for.
GRAIN = "agent_hand_grain"
#: The property of a mesh on which such a thing grows.
GROWN = "agent_hand_grown"
_REACH = 14  # pixels: a point this near a thing's edge is meant to be on it


# -- Arguments ------------------------------------------------------------------------------------


def point_arg(value: object, arg: str) -> Floats:
    """A pixel, [x, y]."""
    if isinstance(value, str) or not isinstance(value, (Sequence, np.ndarray)) or len(value) != 2:
        raise TypeError(f"{arg} must be a pixel of the picture, [x, y], not {shown(value)}")
    return np.array([number(v, arg, low=-1e5, high=1e5) for v in value])


def path_arg(value: object, arg: str, least: int = 1) -> Floats:
    """Pixels, [[x, y], ...]; one [x, y] is a path of one."""
    if isinstance(value, (Sequence, np.ndarray)) and not isinstance(value, str) and len(value) == 2 \
            and all(isinstance(v, (int, float)) for v in value):
        value = [value]
    if isinstance(value, str) or not isinstance(value, (Sequence, np.ndarray)) or len(value) < least:
        raise TypeError(f"{arg} must be pixels of the picture, [[x, y], ...]{f', at least {least}' if least > 1 else ''}, "
                        f"not {shown(value)}")
    if len(value) > 4096:
        raise ValueError(f"{arg} has {len(value)} points; 4096 are the most")
    return np.array([point_arg(point, f"{arg}[{k}]") for k, point in enumerate(value)])


def check_colour(value: object, arg: str = "colour") -> Floats:
    """A colour as displayed (sRGB, 0..1): "#rrggbb" or [r, g, b]."""
    if isinstance(value, str):
        text = value.strip().lstrip("#")
        if len(text) == 3:
            text = "".join(2 * letter for letter in text)
        try:
            if len(text) != 6:
                raise ValueError
            return np.array([int(text[k:k + 2], 16) / 255.0 for k in (0, 2, 4)])
        except ValueError:
            raise ValueError(f"{arg} must be '#rrggbb' or [r, g, b] from 0 to 1, not {value!r}") from None
    if not isinstance(value, (Sequence, np.ndarray)) or len(value) not in (3, 4):
        raise TypeError(f"{arg} must be '#rrggbb' or [r, g, b] from 0 to 1, not {shown(value)}")
    return np.array([number(v, arg, low=0.0, high=1.0) for v in value[:3]])


def linear(colour: Floats) -> Floats:
    """A displayed colour as the linear one a material takes."""
    return np.where(colour <= 0.04045, colour / 12.92, ((colour + 0.055) / 1.055) ** 2.4)


def resampled(points: Floats, step: float, *, most: int = 2000) -> tuple[Floats, Floats]:
    """Points evenly along a path, about ``step`` apart, and how far along each is (0..1)."""
    if len(points) == 1:
        return points.copy(), np.zeros(1)
    along = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
    if along[-1] <= 0.0:
        return points[:1].copy(), np.zeros(1)
    count = min(max(2, math.ceil(along[-1] / step) + 1), most)
    at = np.linspace(0.0, along[-1], count)
    return np.column_stack([np.interp(at, along, points[:, k]) for k in range(points.shape[1])]), at / along[-1]


def off_line(spots: Floats, line: Floats) -> tuple[Floats, Floats]:
    """How far places are off a line, and where along it (in its points) they are nearest."""
    best, at = np.full(len(spots), np.inf), np.zeros(len(spots))
    for k in range(len(line) - 1):
        a, way = line[k], line[k + 1] - line[k]
        t = np.clip((spots - a) @ way / max(float(way @ way), 1e-12), 0.0, 1.0)
        away = np.linalg.norm(spots - a - t[:, None] * way, axis=1)
        closer = away < best
        best[closer], at[closer] = away[closer], k + t[closer]
    return best, at


def through(at: Floats, known: Floats, values: Floats) -> Floats:
    """Numbers known at a few places, a row each, along the soft curve through them that goes over none of them (Fritsch and
    Carlson's): a width that grows and falls has no corners then, and what lies between two equal ones stays as it is."""
    if len(known) < 3:
        return np.column_stack([np.interp(at, known, column) for column in values.T])
    gaps = np.maximum(np.diff(known), 1e-9)[:, None]
    slopes = np.diff(values, axis=0) / gaps
    before, after = slopes[:-1], slopes[1:]
    first, second = 2.0 * gaps[1:] + gaps[:-1], gaps[1:] + 2.0 * gaps[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        middle = np.where(before * after > 0.0, (first + second) / (first / before + second / after), 0.0)
    ends = [slopes[:1], slopes[-1:]]  # at its ends it goes on as straight as it came
    tangents = np.concatenate([ends[0], middle, ends[1]])
    k = np.clip(np.searchsorted(known, at, side="right") - 1, 0, len(known) - 2)
    share = np.clip((at - known[k])[:, None] / gaps[k], 0.0, 1.0)
    left = 1.0 - share
    return ((1.0 + 2.0 * share) * left**2 * values[k] + share * left**2 * gaps[k] * tangents[k]
            + share**2 * (3.0 - 2.0 * share) * values[k + 1] - share**2 * left * gaps[k] * tangents[k + 1])


def smoothed(points: Floats, *, closed: bool = False, each: int = 8) -> Floats:
    """A soft curve through points (centripetal Catmull-Rom), as a hand would draw it."""
    count = len(points)
    if count < 3:
        return points
    if closed:
        around = np.concatenate([points[-1:], points, points[:2]])
    else:
        around = np.concatenate([2.0 * points[:1] - points[1:2], points, 2.0 * points[-1:] - points[-2:-1]])
    pieces: list[Floats] = []
    for k in range(count if closed else count - 1):
        p = around[k:k + 4]
        gaps = np.sqrt(np.maximum(np.linalg.norm(np.diff(p, axis=0), axis=1), 1e-9))
        t = np.concatenate(([0.0], np.cumsum(gaps)))
        s = np.linspace(t[1], t[2], each, endpoint=False)[:, None]
        a1 = ((t[1] - s) * p[0] + (s - t[0]) * p[1]) / (t[1] - t[0])
        a2 = ((t[2] - s) * p[1] + (s - t[1]) * p[2]) / (t[2] - t[1])
        a3 = ((t[3] - s) * p[2] + (s - t[2]) * p[3]) / (t[3] - t[2])
        b1 = ((t[2] - s) * a1 + (s - t[0]) * a2) / (t[2] - t[0])
        b2 = ((t[3] - s) * a2 + (s - t[1]) * a3) / (t[3] - t[1])
        pieces.append(((t[2] - s) * b1 + (s - t[1]) * b2) / (t[2] - t[1]))
    if not closed:
        pieces.append(points[-1:])
    return np.concatenate(pieces)


class Missed(ValueError):
    """A step found nothing of a thing where it was to work."""


# -- Putting things back --------------------------------------------------------------------------


@dataclass(eq=False)
class Journal:
    """What a call of ``do`` changed, so that it can be put back."""

    view: str
    steps: list[str] = field(default_factory=list[str])
    #: The mesh as it is now, how it was, and its name.
    meshes: list[tuple[bpy.types.Mesh, bpy.types.Mesh, str]] = field(default_factory=list[Any])
    #: An image, the corner of a part of it, and the pixels that were there.
    pictures: list[tuple[bpy.types.Image, int, int, npt.NDArray[Any]]] = field(default_factory=list[Any])
    made: list[bpy.types.ID] = field(default_factory=list[Any])
    #: How to undo what is neither: called in turn, the last first.
    ways: list[Any] = field(default_factory=list[Any])
    #: Objects taken out of the scene, deleted for good when this is forgotten.
    gone: list[bpy.types.Object] = field(default_factory=list[Any])
    #: What each changed mesh was left as: its attributes' hashes, by its name.
    left: dict[str, Any] = field(default_factory=dict[str, Any])

    def keep(self, mesh: bpy.types.Mesh) -> None:
        """Remember a mesh before it is changed."""
        if any(now == mesh for now, _was, _name in self.meshes) or mesh in self.made:
            return
        was = cast(bpy.types.Mesh, mesh.copy())
        was.name = _KEPT
        self.meshes.append((mesh, was, mesh.name))

    def put_back(self) -> list[str]:
        """Undo all of it; what could not be, in words."""
        lost: list[str] = []
        for way in reversed(self.ways):
            try:
                way()
            except ReferenceError:
                lost.append("something that is no longer in the file")
        for picture, x, y, pixels in reversed(self.pictures):
            try:
                write_part(picture, x, y, pixels)
            except ReferenceError:
                lost.append("a painted image that is no longer in the file")
        for now, was, name in reversed(self.meshes):
            try:
                now.user_remap(was)
                replaced(now, was)
                bpy.data.meshes.remove(now)
                was.name = name
            except ReferenceError:
                lost.append(f"mesh {name!r}, which is no longer in the file")
        for block in reversed(self.made):
            try:
                home = {'OBJECT': bpy.data.objects, 'MESH': bpy.data.meshes, 'MATERIAL': bpy.data.materials,
                        'IMAGE': bpy.data.images, 'COLLECTION': bpy.data.collections, 'CURVE': bpy.data.curves,
                        'NODETREE': bpy.data.node_groups, 'WORLD': bpy.data.worlds, 'ARMATURE': bpy.data.armatures,
                        'CAMERA': bpy.data.cameras}[block.id_type]
                cast(Any, home).remove(block)
            except ReferenceError:
                pass
        self.meshes.clear()
        self.pictures.clear()
        self.made.clear()
        self.ways.clear()
        self.gone.clear()
        return lost

    def let_go(self) -> None:
        """Forget how things were."""
        for _now, was, _name in self.meshes:
            try:
                bpy.data.meshes.remove(was)
            except ReferenceError:
                pass
        for obj in self.gone:
            try:
                data = obj.data
                if not obj.users_collection:
                    bpy.data.objects.remove(obj)
                    if isinstance(data, bpy.types.Mesh) and data.users == 0:
                        bpy.data.meshes.remove(data)
            except ReferenceError:
                pass
        self.gone.clear()
        self.meshes.clear()
        self.pictures.clear()
        self.ways.clear()


#: The calls of ``do`` that can be undone, the last at the end.
history: list[Journal] = []


def replaced(old: bpy.types.Mesh, new: bpy.types.Mesh) -> None:
    """Another mesh takes the place of one that is about to be removed: let every journal know, and what reads its shape keys."""
    read_instead(old, new)
    for journal in history:
        journal.meshes = [(new if mesh == old else mesh, kept, label) for mesh, kept, label in journal.meshes]
        journal.made = [new if block == old else block for block in journal.made]


# -- The work -------------------------------------------------------------------------------------


def _of_a_landscape(obj: bpy.types.Object) -> bool:
    """Whether ``agent.landscape`` made an object and will replace it."""
    homes = [collection for collection in bpy.data.collections if "agent_landscape" in collection]
    if not homes:
        return False
    from ..landscape._own import owned
    return any(obj in owned(home)[0] for home in homes)


@dataclass(eq=False)
class Work:
    """One call of ``do``."""

    held: Held
    journal: Journal
    on: Any = None  # a name, or names for the steps that take several
    mirror: str = ""
    notes: list[str] = field(default_factory=list[str])
    changed: list[str] = field(default_factory=list[str])
    #: Marks for the picture: where each step worked.
    marks: list[Floats] = field(default_factory=list[Any])
    #: The thing a step names: others in front of it do not hide it while that step runs.
    alone: bpy.types.Object | None = None
    #: What the view shows now: of everything (None) and of just one thing (its ``session_uid``).
    _sights: dict[int | None, Sight] = field(default_factory=dict[Any, Any])
    #: The last answer of ``_paint``'s ``_reaches``: the sight, the thing and the pixels it is of, and how near and far that may be.
    reaches: tuple[Sight, int, Bools | None, Floats | None, Floats] | None = None

    @property
    def view(self) -> Any:
        return self.held.view

    @property
    def sight(self) -> Sight:
        """What the view shows now."""
        key = None if self.alone is None else self.alone.session_uid
        if key not in self._sights:
            self._sights[key] = see(self.held.view, only=self._shown() if key is None else (key,))
        return self._sights[key]

    def bare(self) -> Sight:
        """What the view shows but for locks of hair, which lie over each other."""
        if -1 not in self._sights:
            shown_ = self._shown()
            kept = [obj.session_uid for obj in bpy.context.view_layer.objects if LOCK not in obj and (shown_ is None or obj.session_uid in shown_)]
            self._sights[-1] = see(self.held.view, only=frozenset(kept))
        return self._sights[-1]

    def _shown(self) -> frozenset[int] | None:
        """The objects of the view, and those made since."""
        if self.held.only is None:
            return None
        return self.held.only | {block.session_uid for block in self.journal.made if isinstance(block, bpy.types.Object)}

    def moved(self) -> None:
        """The scene changed: look again before the next step."""
        self._sights.clear()

    def note(self, text: str) -> None:
        if text not in self.notes:
            self.notes.append(text)

    def touch(self, obj: bpy.types.Object, *, moved: bool = True) -> None:
        """Take note of a change; ``moved`` false when only its colours are others."""
        if obj.name not in self.changed:
            self.changed.append(obj.name)
        obj.update_tag(refresh={'DATA'})
        if moved:
            self.moved()

    def write(self, block: Any, key: str, value: str | float | None) -> None:
        """Set a property of something, or take it away for None, so that it can be undone."""
        before = block.get(key)

        def back() -> None:
            if before is not None:
                block[key] = before
            elif key in block:
                del block[key]

        self.journal.ways.append(back)
        if value is not None:
            block[key] = value
        elif key in block:
            del block[key]

    def made(self, obj: bpy.types.Object, *, select: bool = True) -> bpy.types.Object:
        """Take note of a new object."""
        self.journal.made.append(obj)
        if obj.data is not None:
            self.journal.made.append(obj.data)
        if self.held.only is not None:
            self.held.only = self.held.only | {obj.session_uid}
        self.touch(obj)
        if select and bpy.context.mode == 'OBJECT':
            for other in bpy.context.view_layer.objects.selected:
                other.select_set(False)
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
        return obj

    # What a pixel is on.

    def named(self, name: object) -> bpy.types.Object:
        if not isinstance(name, str):
            raise TypeError(f"on must be an object's name, not {shown(name)}")
        found = bpy.data.objects.get(name)
        if found is None:
            raise ValueError(f"on: there is no object {name!r}{suggest(name, bpy.data.objects.keys())}")
        return found

    def shows(self, point: Floats) -> bool:
        """Whether a pixel is on a thing."""
        row, column = self._pixels(point[None])
        return bool(self.sight.part[row[0], column[0]] >= 0)

    def target(self, points: Floats, on: object = None, *, edit: bool = True, reach: float = _REACH) -> bpy.types.Object:
        """The mesh object that pixels are on (or within ``reach`` pixels of): the one named, else that under the
        first of them to be on anything."""
        name = on if on is not None else self.on
        if name is not None:
            self.alone = obj = self.named(name)
        else:
            rows, columns = self._pixels(points)
            seen = self.sight.part[rows, columns]
            if not (seen >= 0).any():
                near = self._near(points, None, math.ceil(reach))
                seen = near[near >= 0]
                if not len(seen):
                    raise ValueError(f"there is nothing at {_spot(points[0])}: give pixels on a thing, or name it with 'on'")
            index = int(seen[seen >= 0][0])
            source = self.sight.parts[index].source
            obj = self.sight.parts[index].owner if source is None else source
        if edit:
            self.editable(obj)
        return obj

    def editable(self, obj: bpy.types.Object) -> bpy.types.Mesh:
        """The mesh of an object that may be changed, kept for undoing."""
        if not isinstance(obj.data, bpy.types.Mesh):
            raise TypeError(f"{obj.name!r} is a {obj.type.lower()}, not a mesh")
        if obj.mode not in {'OBJECT', 'SCULPT'}:
            raise ValueError(f"{obj.name!r} is in {obj.mode.replace('_', ' ').title()} Mode; switch to Object Mode first")
        if not obj.data.is_editable:
            raise ValueError(f"{obj.name!r}'s mesh is linked from another file and cannot be changed")
        if _of_a_landscape(obj):
            raise ValueError(f"{obj.name!r} is part of a landscape made by agent.landscape, which makes it anew at the next change: "
                             "work there (agent.landscape.change), or on a copy")
        if obj.data.users > 1:
            self.note(f"{obj.data.users} objects share {obj.name!r}'s mesh: all of them change")
        self.journal.keep(obj.data)
        return obj.data

    def _pixels(self, points: Floats) -> tuple[Ints, Ints]:
        view = self.view
        whole = np.floor(points).astype(np.int64)
        return np.clip(whole[:, 1], 0, view.height - 1), np.clip(whole[:, 0], 0, view.width - 1)

    def parts_of(self, obj: bpy.types.Object | None) -> Bools:
        """Which pixels show an object."""
        if obj is None:
            return self.sight.part >= 0
        own = [k for k, part in enumerate(self.sight.parts) if part.source == obj or part.owner == obj]
        return np.isin(self.sight.part, own)

    def _near(self, points: Floats, obj: bpy.types.Object | None, reach: int) -> npt.NDArray[np.int32]:
        """The part shown nearest each pixel, -1 for none within reach."""
        spots = self.snapped(points, obj, reach)
        out = np.full(len(points), -1, dtype=np.int32)
        good = np.isfinite(spots).all(axis=1)
        rows, columns = self._pixels(np.where(good[:, None], spots, 0.0))
        out[good] = self.sight.part[rows, columns][good]
        return out

    def snapped(self, points: Floats, obj: bpy.types.Object | None, reach: int = _REACH) -> Floats:
        """Pixels, those just beside a thing moved onto it; NaN for those further off."""
        mask = self.parts_of(obj)
        out = np.full(points.shape, np.nan)
        view = self.view
        for k, (x, y) in enumerate(points):
            column, row = math.floor(x), math.floor(y)
            if 0 <= column < view.width and 0 <= row < view.height and mask[row, column]:
                out[k] = (x, y)
                continue
            r0, c0 = max(row - reach, 0), max(column - reach, 0)
            rows, columns = np.nonzero(mask[r0:max(row + reach + 1, 0), c0:max(column + reach + 1, 0)])
            if len(rows):
                away = (rows + r0 - y) ** 2 + (columns + c0 - x) ** 2
                nearest = int(away.argmin())
                if away[nearest] <= (reach + 1) ** 2:
                    out[k] = (columns[nearest] + c0 + 0.5, rows[nearest] + r0 + 0.5)
        return out

    def places(self, points: Floats, obj: bpy.types.Object | None, *, snap: bool = True) -> tuple[Floats, Floats]:
        """The places and normals on a thing (None: anything) that show at pixels; NaN where it is not."""
        spots = self.snapped(points, obj) if snap else points
        good = np.isfinite(spots).all(axis=1)
        places, normals = np.full((len(points), 3), np.nan), np.full((len(points), 3), np.nan)
        rows, columns = self._pixels(np.where(good[:, None], spots, 0.0))
        good &= self.parts_of(obj)[rows, columns]
        if good.any():
            _part, _face, there, ways = self.sight.at(rows[good], columns[good])
            places[good], normals[good] = self._within(spots[good], there, ways), ways
        return places, normals

    def beyond(self, points: Floats, obj: bpy.types.Object | None) -> Floats:
        """The places on a thing (None: anything) at pixels outside the picture, as if it went on there; NaN where nothing is."""
        view, out = self.view, np.full((len(points), 3), np.nan)
        outside = (points < 0.0).any(axis=1) | (points >= (view.width, view.height)).any(axis=1)
        scene, graph = bpy.context.scene, bpy.context.evaluated_depsgraph_get()
        assert scene is not None
        for k in np.flatnonzero(outside):
            near, far = place_at(view, points[k][None], 0.0)[0], place_at(view, points[k][None], 1.0)[0]
            start, way = Vector(near.tolist()), Vector((far - near).tolist()).normalized()
            if obj is None:
                hit, place = scene.ray_cast(graph, start, way)[:2]
            else:
                back = obj.matrix_world.inverted()
                hit, place = obj.evaluated_get(graph).ray_cast(back @ start, back.to_3x3() @ way)[:2]
                place = obj.matrix_world @ place
            if hit:
                out[k] = place[:]
        return out

    def _within(self, spots: Floats, places: Floats, normals: Floats) -> Floats:
        """What shows at the middles of pixels, moved along its surface to where in them the spots are: a line that is laid on a thing
        would have steps as large as a pixel otherwise."""
        depths = self.view.project(places)[1]
        near = place_at(self.view, spots, depths)
        ahead = place_at(self.view, spots, depths + 0.01 * np.maximum(np.abs(depths), 1e-3)) - near
        ahead /= np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-12)
        falls = np.einsum("nk,nk->n", normals, ahead)
        steep = np.abs(falls) < 0.25  # there a surface runs away from the eye: its depth is only known where it was looked at
        far = np.einsum("nk,nk->n", normals, places - near) / np.where(steep, 1.0, falls)
        return near + np.where(steep, 0.0, far)[:, None] * ahead

    def depth_near(self, points: Floats, obj: bpy.types.Object | None = None) -> float:
        """How far off what shows at pixels is; the view's own depth when they are on nothing."""
        places, _normals = self.places(points, obj)
        good = np.isfinite(places).all(axis=1)
        if good.any():
            return float(np.median(self.view.project(places[good])[1]))
        return self.held.focus_depth

    def middle_of(self, obj: bpy.types.Object, point: Floats) -> Floats | None:
        """The place inside a thing halfway from where it shows at a pixel to its back there; None where it does not show."""
        spot = self.snapped(point[None], obj)[0]
        if not np.isfinite(spot).all():
            return None
        rows, columns = self._pixels(spot[None])
        index = int(self.sight.part[rows[0], columns[0]])
        own = [k for k, part in enumerate(self.sight.parts) if part.source == obj or part.owner == obj]
        if index not in own:
            return None
        table, matrix = self.sight.table(index), self.sight.parts[index].matrix
        pixels, depths = self.view.project(table.positions.astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3])
        # A little beside the pixel: on an edge, it would go in through both the faces that meet there.
        near = np.nan_to_num(pixels, nan=1e9)[table.verts] - (spot + (0.0137, 0.0071))
        a, b, c = near[:, 0], near[:, 1], near[:, 2]
        # The corners' shares of the pixel, and which way round the triangle is seen: into the form, or out of it.
        one, two, three = (p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0] for p, q in ((b, c), (c, a), (a, b)))
        whole = one + two + three
        hit = (np.abs(whole) > 1e-12) & ((np.minimum(np.minimum(one, two), three) >= 0.0) | (np.maximum(np.maximum(one, two), three) <= 0.0))
        front = float(self.sight.depth[rows[0], columns[0]])
        back = front
        if hit.any():
            corners = depths[table.verts[hit]]
            away = (one[hit] * corners[:, 0] + two[hit] * corners[:, 1] + three[hit] * corners[:, 2]) / whole[hit]
            order = np.argsort(away)
            deep = 0
            first = np.sign(whole[hit][order[0]])
            for far, way in zip(away[order].tolist(), np.sign(whole[hit][order]).tolist(), strict=True):
                deep += 1 if way == first else -1
                if deep <= 0:
                    back = max(back, far)
                    break
        return self.on_plane(spot[None], 0.5 * (front + back))[0]

    def parts_at(self, points: Floats) -> list[int]:
        """The parts of the view's sight that show at pixels."""
        return [part for part in self._near(points, None, 2).tolist() if part >= 0]

    def on_plane(self, points: Floats, depth: float) -> Floats:
        return place_at(self.view, points, depth)

    def step(self, pixels: Floats, depth: float | Floats) -> Floats:
        return beside(self.view, pixels, depth)

    # The mesh, in pixels.

    def world(self, obj: bpy.types.Object, mesh: bpy.types.Mesh) -> Floats:
        """Where an object's own vertices are (its active shape key's), in world space."""
        co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
        key = obj.active_shape_key if mesh.shape_keys is not None else None
        (mesh.vertices if key is None else key.data).foreach_get("co", cast(Any, co))
        matrix = np.array(cast(Any, obj.matrix_world), dtype=np.float64)
        return co.reshape(-1, 3).astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3]


def _spot(point: Floats) -> str:
    return f"[{point[0]:g}, {point[1]:g}]"


def box_of(obj: bpy.types.Object) -> tuple[Floats, Floats]:
    """The lowest and highest corner of what holds a thing, in the world."""
    matrix = np.array(cast(Any, obj.matrix_world), dtype=np.float64)
    corners = np.array([corner[:] for corner in obj.bound_box]) @ matrix[:3, :3].T + matrix[:3, 3]
    return corners.min(axis=0), corners.max(axis=0)


def symmetry(value: object, arg: str = "mirror") -> str:
    """The axes work is mirrored over: "", "X", "XY"..."""
    if value is None or value is False:
        return ""
    if not isinstance(value, str) or any(axis not in "XYZ" for axis in value.upper()) or len(set(value)) != len(value):
        raise ValueError(f"{arg} must be the object's own axes to mirror across, such as 'X', not {shown(value)}")
    return value.upper()


def flips(axes: str) -> list[Floats]:
    """Every way axes can be mirrored, as signs: the plain one first."""
    out = [np.ones(3)]
    for axis in axes:
        sign = np.ones(3)
        sign["XYZ".index(axis)] = -1.0
        out += [before * sign for before in out]
    return out
