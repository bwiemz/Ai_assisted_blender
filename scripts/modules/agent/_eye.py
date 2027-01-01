# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
What the person at Blender is looking at (``agent.pointing``): the 3D view's own viewpoint, and
what it shows at every pixel, down to the face. Drawn on the CPU, so it is the same with or without
a window. Rows count from the top and pixels are (column, row), as in a picture.
"""

from __future__ import annotations

__all__ = ("Kept", "Moved", "Part", "Sight", "View", "by_part", "find_view", "flat_view", "keeping", "kept", "metres", "past_view", "pixels_of",
           "see", "steady", "through")

import contextlib
import dataclasses
import math
from collections import OrderedDict
from collections.abc import Callable, Collection, Generator, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import _agent
import bpy
import numpy as np
import numpy.typing as npt

from ._drawn_from import Seen, now
from ._nearest import Surface
from .snapshot import SKIP_ATTRIBUTE

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int32]
Bools = npt.NDArray[np.bool_]

_SURFACES = frozenset({"MESH", "CURVE", "SURFACE", "META", "FONT"})
_SENSOR = 36.0  # millimetres: what a 3D view's lens is measured against
_MOST_TRIANGLES = 30_000_000  # drawn in about two seconds
_KEPT_MAPS = 256_000_000  # bytes of pictures from the sun that a film keeps: with fewer than one moment needs, each is drawn anew for the next
_ORIGIN = "agent_pointing_face"  # the face a face of the evaluated mesh comes from


@dataclass(frozen=True, eq=False)
class View:
    """A viewpoint with the size of its picture."""

    #: VIEWPORT (a 3D view), CAMERA (one looking through the camera, or no 3D view) or OVERVIEW.
    origin: str
    world_to_view: Floats
    to_clip: Floats
    width: int
    height: int
    perspective: bool
    lens: float | None = None
    space: bpy.types.SpaceView3D | None = None
    #: The corners of the camera's frame, as ``Seen.frame``; None for all of the view.
    frame: Floats | None = None

    @property
    def seen(self) -> Seen:
        return Seen(self.world_to_view, self.to_clip, self.width, self.height, self.perspective, self.frame)

    @property
    def view_to_world(self) -> Floats:
        return np.linalg.inv(self.world_to_view)

    @property
    def eye(self) -> Floats:
        return self.view_to_world[:3, 3]

    @property
    def direction(self) -> Floats:
        return -self.view_to_world[:3, 2]

    def project(self, points: Floats) -> tuple[Floats, Floats]:
        """World points' pixels, n x 2 (NaN behind the eye), and how far in front of the eye they are."""
        # Across, up, the divisor of both, and the depth, in one product.
        rows = np.vstack([(self.to_clip @ self.world_to_view)[[0, 1, 3]], -self.world_to_view[2]])
        found = points @ rows[:, :3].T
        found += rows[:, 3]
        w = found[:, 2]
        w[w <= 1e-6] = np.nan
        spots = found[:, :2]
        spots /= w[:, None]
        spots *= (0.5 * self.width, -0.5 * self.height)
        spots += (0.5 * self.width, 0.5 * self.height)
        return spots.copy(), found[:, 3].copy()

    def depths(self, points: Floats) -> Floats:
        """How far in front of the eye world points are."""
        return -(points @ self.world_to_view[2, :3] + self.world_to_view[2, 3])

    def pixel_size(self, depth: float) -> float:
        """How many metres a pixel spans, ``depth`` metres away."""
        return 2.0 * (depth if self.perspective else 1.0) / (abs(float(self.to_clip[0, 0])) * self.width)


def _space() -> tuple[bpy.types.SpaceView3D, bpy.types.Region] | None:
    """The largest 3D view that is open."""
    found: list[tuple[int, bpy.types.SpaceView3D, bpy.types.Region]] = []
    manager = bpy.context.window_manager
    for window in () if manager is None else manager.windows:
        for area in window.screen.areas:
            space = area.spaces.active
            region = next((region for region in area.regions if region.type == 'WINDOW'), None)
            if area.type == 'VIEW_3D' and region is not None and isinstance(space, bpy.types.SpaceView3D):
                found.append((area.width * area.height, space, region))
    if not found:
        return None
    _size, space, region = max(found, key=lambda entry: entry[0])
    return space, region


def _fitted(width: float, height: float, size: int) -> tuple[int, int]:
    scale = size / max(width, height)
    return max(16, round(width * scale)), max(16, round(height * scale))


def _camera_view(camera: bpy.types.Object, size: int, space: bpy.types.SpaceView3D | None) -> View:
    scene = bpy.context.scene
    assert scene is not None
    render = scene.render
    wide = render.resolution_x * render.pixel_aspect_x
    width, height = _fitted(wide, render.resolution_y * render.pixel_aspect_y, size)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    data = cast(bpy.types.Camera, camera.data)
    clip = camera.calc_matrix_camera(depsgraph, x=width, y=height)
    placed = np.array(cast(Any, camera.matrix_world.normalized()), dtype=np.float64)
    return View("CAMERA", np.linalg.inv(placed), np.array(cast(Any, clip), dtype=np.float64), width, height,
                data.type != 'ORTHO', data.lens if data.type == 'PERSP' else None, space)


def through(camera: bpy.types.Object, size: int) -> View:
    """What a camera shows, whatever the 3D view looks at; the longer side has ``size`` pixels."""
    return _camera_view(camera, size, None)


def _lens_clip(half: float, width: int, height: int, near: float, far: float, *, perspective: bool) -> Floats:
    """The matrix to clip space of a view that reaches ``half`` to each side of its longer side (at a
    distance of 1 with ``perspective``)."""
    longer = max(width, height)
    x, y = half * width / longer, half * height / longer
    clip = np.zeros((4, 4))
    clip[0, 0], clip[1, 1] = 1.0 / x, 1.0 / y
    if perspective:
        clip[2, 2], clip[2, 3], clip[3, 2] = -(far + near) / (far - near), -2.0 * far * near / (far - near), -1.0
    else:
        clip[2, 2], clip[2, 3], clip[3, 3] = -2.0 / (far - near), -(far + near) / (far - near), 1.0
    return clip


def find_view(size: int) -> View:
    """The viewpoint of the largest open 3D view, else of the scene's camera, else one over everything; its
    picture ``size`` pixels on the longer side."""
    scene = bpy.context.scene
    assert scene is not None
    found = _space()
    if found is None:
        if scene.camera is not None:
            return _camera_view(scene.camera, size, None)
        return _overview(size)
    space, region = found
    sight = cast(bpy.types.RegionView3D, space.region_3d)
    through = space.camera if sight.view_perspective == 'CAMERA' else None
    if bpy.app.background:  # its matrices are only kept up to date in a window
        if through is not None:
            return _camera_view(through, size, space)
        width, height = _fitted(max(region.width, 16), max(region.height, 16), size)
        turn = np.array(cast(Any, sight.view_rotation.to_matrix()), dtype=np.float64)
        placed = np.eye(4)
        placed[:3, :3] = turn
        placed[:3, 3] = np.array(sight.view_location[:]) + turn[:, 2] * sight.view_distance
        perspective = sight.view_perspective != 'ORTHO'
        half = _SENSOR / space.lens * (1.0 if perspective else sight.view_distance)
        near = space.clip_start if perspective else -0.5 * space.clip_end
        clip = _lens_clip(half, width, height, near, space.clip_end if perspective else -near, perspective=perspective)
        return View("VIEWPORT", np.linalg.inv(placed), clip, width, height, perspective, space.lens, space)
    sight.update()
    lens = space.lens if through is None else cast(bpy.types.Camera, through.data).lens
    return past_view(now(region, sight, space), size, "VIEWPORT" if through is None else "CAMERA", lens, space)


def past_view(seen: Seen, size: int, origin: str = "PAST", lens: float | None = None,
              space: bpy.types.SpaceView3D | None = None) -> View:
    """The viewpoint a 3D view had, ``size`` pixels on the longer side."""
    width, height = _fitted(seen.width, seen.height, size)
    return View(origin, seen.world_to_view, seen.to_clip, width, height, seen.perspective, lens, space, seen.frame)


def flat_view(centre: Floats, towards: Floats, radius: float, size: int, *, near: float) -> View:
    """A view without perspective of a sphere, from the side ``towards`` points to, of what is up to ``near``
    in front of its centre and behind that."""
    back = towards / np.linalg.norm(towards)
    up = np.array((0.0, 0.0, 1.0)) if abs(back[2]) < 0.95 else np.array((0.0, 1.0, 0.0))
    right = np.cross(up, back)
    right /= np.linalg.norm(right)
    placed = np.eye(4)
    placed[:3, 0], placed[:3, 1], placed[:3, 2] = right, np.cross(back, right), back
    placed[:3, 3] = centre + back * near
    return View("OWN", np.linalg.inv(placed),
                _lens_clip(radius, size, size, 0.0, near + 3.0 * radius, perspective=False), size, size, perspective=False)


def _overview(size: int) -> View:
    """Everything there is to see, from the front, a little to the side and above."""
    found = cast("Iterable[bpy.types.Object | None]", bpy.context.view_layer.objects)  # None: one just removed
    objects = [obj for obj in found if obj is not None and obj.type in _SURFACES and obj.visible_get()]
    corners = np.concatenate([_corners(obj) for obj in objects]) if objects else np.array([(-1.0,) * 3, (1.0,) * 3])
    centre = 0.5 * (corners.min(axis=0) + corners.max(axis=0))
    radius = max(0.55 * float(np.linalg.norm(np.ptp(corners, axis=0))), 0.01)
    view = flat_view(centre, np.array((0.55, -0.75, 0.45)), radius, size, near=2.0 * radius)
    return View("OVERVIEW", view.world_to_view, view.to_clip, size, size, perspective=False)


def _corners(obj: bpy.types.Object) -> Floats:
    matrix = np.array(cast(Any, obj.matrix_world), dtype=np.float64)
    return np.array([corner[:] for corner in obj.bound_box], dtype=np.float64) @ matrix[:3, :3].T + matrix[:3, 3]


@dataclass(eq=False)
class Moved:
    """Where a part is at a moment of a film, while the scene itself stays as it is."""

    #: From its own space to the world's; None: as it stands.
    matrix: Floats | None = None
    #: Its vertices as it is drawn, in its own space, or what works them out; None: its own.
    positions: npt.NDArray[np.float32] | Callable[[], npt.NDArray[np.float32]] | None = None
    #: Its triangles' normals there, given its vertices and its table; None: its own.
    corners: Callable[[npt.NDArray[np.float32], _Table], npt.NDArray[np.float32]] | None = None
    #: Paint, light and shadow keep to the place it has at rest, as on a blade of grass in the wind, whose shadow would flicker else.
    rides: bool = False

    def points(self) -> npt.NDArray[np.float32] | None:
        if callable(self.positions):
            self.positions = self.positions()
        return self.positions


@dataclass(eq=False)
class Part:
    """One mesh in the view: an object, or a copy of one that another puts there."""

    #: The object in the scene it belongs to.
    owner: bpy.types.Object
    #: The object whose own faces are seen: ``owner``, or what is copied; None for made-up geometry.
    source: bpy.types.Object | None
    matrix: Floats
    triangles: int
    distance: float
    #: The middle of what holds it, and how far that reaches.
    middle: Floats
    radius: float
    #: As drawn; None for what is made for the drawing (Edit Mode, curves, text).
    mesh: bpy.types.Mesh | None = None
    #: What a film does to it at its moment.
    moved: Moved | None = None
    #: How high what holds it is, the half of it below its middle.
    tall: float = 0.0

    def drawn(self) -> tuple[Floats, npt.NDArray[np.float32] | None]:
        """Its matrix and its vertices as they are drawn (None for those of its mesh)."""
        moved = self.moved
        if moved is None:
            return self.matrix, None
        return self.matrix if moved.matrix is None else moved.matrix, moved.points()


@dataclass(frozen=True, eq=False)
class _Table:
    """A drawn mesh's arrays."""

    positions: npt.NDArray[np.float32]
    corners: npt.NDArray[np.float32]  # each triangle corner's normal, T x 3 x 3
    verts: Ints  # T x 3
    faces: Ints  # T
    materials: Ints  # F
    slots: tuple[bpy.types.Material | None, ...]
    #: What ``see``'s ``extra`` read from the mesh.
    extra: Any = None


def _table(mesh: bpy.types.Mesh, extra: Callable[[bpy.types.Mesh], Any] | None = None) -> _Table:
    def read(count: int, items: Any, prop: str, kind: Any, width: int = 1) -> Any:
        out = np.empty(count * width, dtype=kind)
        if count:
            items.foreach_get(prop, out)
        return out.reshape(-1, width) if width > 1 else out

    mesh.calc_loop_triangles()
    count = len(mesh.loop_triangles)
    normals = read(len(mesh.corner_normals), mesh.corner_normals, "vector", np.float32, 3)
    return _Table(read(len(mesh.vertices), mesh.vertices, "co", np.float32, 3),
                  normals[read(count, mesh.loop_triangles, "loops", np.int32, 3)] if count else np.zeros((0, 3, 3), np.float32),
                  read(count, mesh.loop_triangles, "vertices", np.int32, 3),
                  read(count, mesh.loop_triangles, "polygon_index", np.int32),
                  read(len(mesh.polygons), mesh.polygons, "material_index", np.int32), tuple(mesh.materials),
                  None if extra is None else extra(mesh))


def by_part(part: Ints) -> list[tuple[int, npt.NDArray[np.int64]]]:
    """Which entries each part (0 or more) has, in order."""
    order = np.argsort(part, kind="stable")
    order = order[np.searchsorted(part[order], 0):]
    if not len(order):
        return []
    sorted_parts = part[order]
    starts = np.concatenate(([0], np.flatnonzero(np.diff(sorted_parts)) + 1))
    return list(zip(sorted_parts[starts].tolist(), np.split(order, starts[1:]), strict=True))


@dataclass(eq=False)
class Sight:
    """What a view shows: the part and the triangle at every pixel."""

    view: View
    parts: list[Part]
    #: The index into ``parts`` at each pixel, -1 for nothing, H x W.
    part: Ints
    triangle: Ints
    weights: npt.NDArray[np.float32]
    #: How many parts were too much to draw.
    left_out: int = 0
    #: Each mesh's arrays, by its address: for other views of the same moment.
    cache: dict[int, _Table] = field(default_factory=dict[int, _Table])
    _tables: dict[int, _Table] = field(default_factory=dict[int, _Table])
    _origins: dict[int, Ints | None] = field(default_factory=dict[int, "Ints | None"])
    _depth: Floats | None = None

    def table(self, part: int) -> _Table:
        """The arrays of a part that shows."""
        return self._tables[part]

    def with_tables(self, change: Callable[[_Table], _Table]) -> Sight:
        """The same sight, with other arrays of what shows."""
        return dataclasses.replace(self, _tables={k: change(table) for k, table in self._tables.items()})

    def at(self, rows: npt.NDArray[Any], columns: npt.NDArray[Any]) -> tuple[Ints, Ints, Floats, Floats]:
        """At pixels: the part, the face of its mesh as drawn, the place and the normal, in world space; -1 and
        NaN where there is nothing (or outside the picture)."""
        rows, columns = np.asarray(rows), np.asarray(columns)
        within = (rows >= 0) & (rows < self.view.height) & (columns >= 0) & (columns < self.view.width)
        r, c = np.where(within, rows, 0).astype(np.int64), np.where(within, columns, 0).astype(np.int64)
        part = np.where(within, self.part[r, c], -1).astype(np.int32)
        face = np.full(len(part), -1, dtype=np.int32)
        places, normals = np.full((len(part), 3), np.nan), np.full((len(part), 3), np.nan)
        for k, here in by_part(part):
            table, matrix = self.table(k), self.parts[k].matrix
            triangle = self.triangle[r[here], c[here]]
            b = self.weights[r[here], c[here]].astype(np.float64)
            weights = np.column_stack([1.0 - b[:, 0] - b[:, 1], b])
            face[here] = table.faces[triangle]
            local = np.einsum("nk,nkj->nj", weights, table.positions[table.verts[triangle]].astype(np.float64))
            places[here] = local @ matrix[:3, :3].T + matrix[:3, 3]
            normal = np.einsum("nk,nkj->nj", weights, table.corners[triangle].astype(np.float64))
            normal = normal @ np.linalg.pinv(matrix[:3, :3])
            normals[here] = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        return part, face, places, normals

    @property
    def depth(self) -> Floats:
        """How far in front of the eye the surface at each pixel is, infinite for none, H x W."""
        if self._depth is None:
            depth = np.full(self.part.shape, np.inf)
            flat = depth.ravel()
            triangles, weights = self.triangle.reshape(-1), self.weights.reshape(-1, 2)
            for k, here in by_part(self.part.reshape(-1)):
                table = self.table(k)
                matrix, points = self.parts[k].drawn()
                points = table.positions if points is None else points
                verts = table.verts[triangles[here]]
                if verts.size < len(points):  # of a wood far off few leaves show
                    corners = self.view.depths(points[verts.reshape(-1)].astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3]).reshape(-1, 3)
                else:
                    corners = self.view.depths(points.astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3])[verts]
                b, c = weights[here, 0].astype(np.float64), weights[here, 1].astype(np.float64)
                flat[here] = corners[:, 0] * (1.0 - b - c) + corners[:, 1] * b + corners[:, 2] * c
            self._depth = depth
        return self._depth

    def own_faces(self, part: int, faces: npt.NDArray[Any], places: Floats) -> Ints:
        """The faces of the part's object's own mesh (before modifiers) that faces of it as drawn, seen at
        ``places``, come from; -1 where there is none."""
        source = self.parts[part].source
        if source is None or source.type != 'MESH':
            return np.full(len(faces), -1, dtype=np.int32)
        mesh = cast(bpy.types.Mesh, source.data)
        drawn = len(self.table(part).materials)
        if drawn == len(mesh.polygons):
            return np.asarray(faces, dtype=np.int32)
        key = source.session_uid
        if key not in self._origins:
            self._origins[key] = _origins(source, drawn)
        origins = self._origins[key]
        if origins is not None:
            return origins[faces]
        inverse = np.linalg.pinv(self.parts[part].matrix)
        surface = Surface.of(mesh)
        hits = surface.nearest(places @ inverse[:3, :3].T + inverse[:3, 3])
        return np.where(hits.triangle >= 0, surface.faces[hits.triangle], -1).astype(np.int32)


def _origins(source: bpy.types.Object, drawn: int) -> Ints | None:
    """Which of its own faces each of the ``drawn`` faces an object has with its modifiers comes from: read from
    a copy with its faces numbered. None when its modifiers do not keep the numbers."""
    scene = bpy.context.scene
    assert scene is not None
    copy = cast(bpy.types.Object, source.copy())
    data = cast(bpy.types.Mesh, cast(bpy.types.Mesh, source.data).copy())
    try:
        copy.data = data
        numbers = cast(Any, data.attributes.new(_ORIGIN, 'INT', 'FACE'))
        if numbers.name != _ORIGIN:
            return None
        numbers.data.foreach_set("value", np.arange(len(data.polygons), dtype=np.int32))
        scene.collection.objects.link(copy)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        evaluated = copy.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            found = None if mesh is None else cast(Any, mesh.attributes.get(_ORIGIN))
            if found is None or found.domain != 'FACE' or len(found.data) != drawn:
                return None
            origins = np.empty(drawn, dtype=np.int32)
            found.data.foreach_get("value", origins)
            return np.clip(origins, 0, len(data.polygons) - 1)
        finally:
            evaluated.to_mesh_clear()
    finally:
        bpy.data.objects.remove(copy)
        bpy.data.meshes.remove(data)


@dataclass(eq=False)
class Kept:
    """What one picture leaves for the next, for as long as nothing in the scene is changed: a film is hundreds of pictures of one scene."""

    #: What each part does at the moment that is drawn; None: it stands still.
    move: Callable[[Part], Moved | None]
    #: What moves as a whole, as a bird or a person does (``session_uid``): its shadow is drawn anew each time. All else casts the one it has at rest.
    lively: frozenset[int] = frozenset()
    parts: list[Part] = field(default_factory=list[Part])
    #: The corners of what holds each part, in the world, N x 8 x 3.
    boxes: Floats = field(default_factory=lambda: np.zeros((0, 8, 3)))
    tables: dict[str, dict[int, _Table]] = field(default_factory=dict[str, "dict[int, _Table]"])
    maps: OrderedDict[Any, npt.NDArray[np.float32]] = field(default_factory=OrderedDict[Any, "npt.NDArray[np.float32]"])

    def within(self, view: View, only: Collection[int] | None) -> list[Part]:
        """The parts in a view, the nearest first, where they are at this moment."""
        to_clip = view.to_clip @ view.world_to_view
        clip = self.boxes @ to_clip[:, :3].T + to_clip[:, 3]
        past = np.zeros(len(self.parts), dtype=np.bool_)
        for axis in (0, 1, 2):
            past |= (clip[..., axis] > clip[..., 3]).all(axis=1) | (-clip[..., axis] > clip[..., 3]).all(axis=1)
        out: list[Part] = []
        for part, gone in zip(self.parts, past.tolist(), strict=True):
            uid = part.owner.session_uid
            if (gone and uid not in self.lively) or (only is not None and uid not in only):
                continue
            moved = self.move(part)
            middle = part.middle
            if moved is not None and moved.matrix is not None and uid in self.lively:
                middle = (moved.matrix @ np.linalg.inv(part.matrix) @ np.append(middle, 1.0))[:3]
            if gone or uid in self.lively:
                at = to_clip @ np.append(middle, 1.0)
                reach = 1.5 * part.radius * np.linalg.norm(to_clip[:3, :3], axis=1) + 1.5 * part.radius * float(np.linalg.norm(to_clip[3, :3]))
                if (np.abs(at[:3]) > at[3] + reach).any():
                    continue
            out.append(dataclasses.replace(part, moved=moved, middle=middle, distance=float(np.linalg.norm(middle - view.eye))))
        return sorted(out, key=lambda part: part.distance)


_kept: Kept | None = None


def kept() -> Kept | None:
    """What pictures leave for one another now; None but in a film."""
    return _kept


@contextlib.contextmanager
def keeping(move: Callable[[Part], Moved | None], lively: Collection[int] = ()) -> Generator[Kept]:
    """Draw pictures of the scene as it is now, one after another: until this ends nothing in it may be changed, and what moves is told by ``move``."""
    global _kept
    before = _kept
    everywhere = View("OWN", np.eye(4), np.diag((0.0, 0.0, 0.0, 1.0)), 16, 16, perspective=False)
    _kept = None
    parts = _gather(everywhere, bpy.context.evaluated_depsgraph_get())
    boxes = np.stack([_box(part) for part in parts]) if parts else np.zeros((0, 8, 3))
    _kept = found = Kept(move, frozenset(lively), parts, boxes)
    try:
        yield found
    finally:
        _kept = before


def _box(part: Part) -> Floats:
    """The corners of what holds a part, in the world: a cube round it where the scene has no more to say."""
    if part.mesh is None or not len(part.mesh.vertices):
        return part.middle + part.radius * np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)
    points = np.empty(3 * len(part.mesh.vertices), dtype=np.float32)
    part.mesh.vertices.foreach_get("co", points)
    low, high = points.reshape(-1, 3).min(axis=0), points.reshape(-1, 3).max(axis=0)
    corners = np.array([(x, y, z) for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])], dtype=np.float64)
    return corners @ part.matrix[:3, :3].T + part.matrix[:3, 3]


def steady(centre: Floats, half: float) -> tuple[Floats, float]:
    """The middle of a square and half its width, for a picture from the sun (``shadow_maps``). In a film it is put on a grid that stays where it is
    in the world, so that its shadows do not crawl as the camera moves, and one picture does for many moments."""
    if _kept is None:
        return centre, half
    half = 2.0 ** (math.ceil(2.0 * math.log2(1.07 * half)) / 2.0)
    out = centre.copy()
    out[:2] = np.round(centre[:2] / (half / 8.0)) * (half / 8.0)
    return out, half


def _gather(view: View, depsgraph: bpy.types.Depsgraph, only: Collection[int] | None = None) -> list[Part]:
    """What there is in the view, the nearest first; ``only``: of these objects (``session_uid``)."""
    if _kept is not None:
        return _kept.within(view, only)
    shown: dict[int, bool] = {}
    parts: list[Part] = []
    to_clip = view.to_clip @ view.world_to_view
    for instance in depsgraph.object_instances:
        obj = instance.object
        if obj is None or obj.type not in _SURFACES:
            continue
        copied = bool(instance.is_instance)
        original = cast(bpy.types.Object, obj.original)
        owner = cast(bpy.types.Object, instance.parent.original) if copied and instance.parent is not None else original
        key = owner.session_uid
        if only is not None and key not in only:
            continue
        if key not in shown:
            shown[key] = owner.visible_get() if view.space is None else bool(owner.visible_in_viewport_get(view.space))
        if not copied and (not instance.show_self or not shown[key] or owner.display_type in {'WIRE', 'BOUNDS'}):
            continue
        matrix = np.array(cast(Any, instance.matrix_world), dtype=np.float64)
        box = np.array([corner[:] for corner in obj.bound_box], dtype=np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
        clip = np.column_stack([box, np.ones(8)]) @ to_clip.T
        if any(bool(np.all(side * clip[:, axis] > clip[:, 3])) for axis in (0, 1, 2) for side in (-1.0, 1.0)):
            continue
        mesh = obj.data if isinstance(obj.data, bpy.types.Mesh) and original.mode != 'EDIT' else None
        if mesh is None and copied and original == owner:
            continue  # curves and the like made by nodes
        source = original if not copied or original != owner else None
        middle = box.mean(axis=0)
        parts.append(Part(owner, source, matrix, 0 if mesh is None else len(mesh.loops) - 2 * len(mesh.polygons),
                          float(np.linalg.norm(middle - view.eye)), middle, float(np.linalg.norm(box[0] - middle)), mesh, tall=float(np.ptp(box[:, 2]))))
    return sorted(parts, key=lambda part: part.distance)


def anywhere(only: Collection[int], space: bpy.types.SpaceView3D | None = None) -> list[Part]:
    """What there is of these objects (``session_uid``), in the picture or not; ``space``: as its 3D view shows them."""
    everywhere = View("OWN", np.eye(4), np.diag((0.0, 0.0, 0.0, 1.0)), 16, 16, perspective=False, space=space)
    found = _gather(everywhere, bpy.context.evaluated_depsgraph_get(), only)
    for part in found:
        part.mesh = None
    return found


def _that_fit(parts: list[Part], eye: Floats | None) -> list[Part]:
    """As many of the parts as can be drawn, in their order. What is smallest as seen from ``eye`` is left out first (from nowhere, as the
    sun: what is smallest), and not what is farthest: the middle of the ground under everything is far off, too."""
    if _kept is not None or sum(part.triangles for part in parts) <= _MOST_TRIANGLES:
        return parts  # in a film all of it, or things would come and go
    seen = [part.radius if eye is None else part.radius / max(float(np.linalg.norm(part.middle - eye)) - part.radius, 1e-3 * part.radius, 1e-9) for part in parts]
    kept: set[int] = set()
    total = 0
    for k in sorted(range(len(parts)), key=lambda k: -seen[k]):
        if total + parts[k].triangles <= _MOST_TRIANGLES:
            total += parts[k].triangles
            kept.add(k)
    return [part for k, part in enumerate(parts) if k in kept]


def _as_moved(part: Part, moved: Moved, table: _Table) -> _Table:
    """A mesh's arrays as a film moves it; and the part stands there."""
    part.matrix, points = part.drawn()
    part.moved = None
    if points is None:
        return table
    return dataclasses.replace(table, positions=points, corners=table.corners if moved.corners is None else moved.corners(points, table))


def see(view: View, cache: dict[int, _Table] | None = None, *, only: Collection[int] | None = None,
        extra: Callable[[bpy.types.Mesh], Any] | None = None) -> Sight:
    """What a view shows of the scene as it is now; ``cache``: an earlier ``Sight``'s, if nothing changed since.
    ``only``: just these objects (``session_uid``); ``extra``: read more from each mesh that shows (its table's
    ``extra``), as it is freed after."""
    if cache is None:
        cache = {} if _kept is None else _kept.tables.setdefault("" if extra is None else cast(Any, extra).__qualname__, {})
    depsgraph = bpy.context.evaluated_depsgraph_get()
    waiting = _gather(view, depsgraph, only)
    pixels = view.width * view.height
    triangle, part = np.full(pixels, -1, dtype=np.int32), np.full(pixels, -1, dtype=np.int32)
    weights = np.zeros(2 * pixels, dtype=np.float32)
    depth = np.full(pixels, np.inf, dtype=np.float32)
    drawn: list[Part] = []
    tables: dict[int, _Table] = {}
    to_clip = view.to_clip.copy()
    if view.perspective:
        # Depths of -near / distance: the same order, but far things keep their precision in 32 bits.
        to_clip[2] = (0.0, 0.0, 0.0, -to_clip[2, 3] / (to_clip[2, 2] - 1.0))
    to_clip = to_clip @ view.world_to_view

    def draw(mesh: bpy.types.Mesh, entry: Part, index: int) -> None:
        matrix, points = entry.drawn()
        _ = _agent.raster_view(mesh, (to_clip @ matrix).ravel().tolist(), view.width, view.height, "BUFFERS",
                               depth_buffer=depth, tri_buffer=triangle, bary_buffer=weights, object_buffer=part,
                               id_seed=index, skip_attribute=SKIP_ATTRIBUTE, positions=points)

    for entry in _that_fit(waiting, view.eye if view.perspective else None):
        index = len(drawn)
        if entry.mesh is not None:
            draw(entry.mesh, entry, index)
        else:
            assert entry.source is not None
            evaluated = entry.source.evaluated_get(depsgraph)
            mesh = evaluated.to_mesh()
            if mesh is None:
                continue
            try:
                draw(mesh, entry, index)
                tables[index] = _table(mesh, extra)
            finally:
                evaluated.to_mesh_clear()
        drawn.append(entry)

    # Read all that shows now: whatever evaluates the scene again may free its meshes.
    for index in np.unique(part[part >= 0]).tolist():
        mesh = drawn[index].mesh
        if mesh is not None:
            key = mesh.as_pointer()
            if key not in cache:
                cache[key] = _table(mesh, extra)
            tables[index] = cache[key]
        if (moved := drawn[index].moved) is not None and not moved.rides:
            tables[index] = _as_moved(drawn[index], moved, tables[index])
    for entry in drawn:
        entry.mesh = None
    shape = (view.height, view.width)
    return Sight(view, drawn, part.reshape(shape)[::-1], triangle.reshape(shape)[::-1],
                 weights.reshape(*shape, 2)[::-1], len(waiting) - len(drawn), cache, tables)


def shadow_maps(squares: Sequence[tuple[Floats, Floats, float]], size: int, only: Collection[int] | None = None) -> list[npt.NDArray[np.float32]]:
    """What the sun sees, as how far toward it the first thing is at each texel of a square, minus infinity for nothing; row 0 lowest.
    ``squares``: the same axes for all (rows: across, up, toward the sun), then each one's middle along those and half its width (``steady``)."""
    if _kept is None or not squares:
        return _shadow_maps(squares, size, only)
    # What stands still is drawn once, for as long as a square is asked for; what is lively is drawn over it each time.
    lively = _kept.lively if only is None else _kept.lively & frozenset(only)
    still = frozenset(part.owner.session_uid for part in _kept.parts) - _kept.lively
    still = still if only is None else still & frozenset(only)
    keys = [(axes.tobytes(), centre[:2].tobytes(), half, size, still) for axes, centre, half in squares]
    missing = [k for k, key in enumerate(keys) if key not in _kept.maps]
    for k, found in zip(missing, _shadow_maps([squares[k] for k in missing], size, still), strict=True):
        _kept.maps[keys[k]] = found
    out: list[npt.NDArray[np.float32]] = []
    over = _shadow_maps(squares, size, lively) if lively else None
    for k, key in enumerate(keys):
        _kept.maps.move_to_end(key)
        out.append(_kept.maps[key] if over is None else np.maximum(_kept.maps[key], over[k]))
    taken = sum(found.nbytes for found in _kept.maps.values())
    while taken > _KEPT_MAPS:
        taken -= _kept.maps.popitem(last=False)[1].nbytes
    return out


def _shadow_maps(squares: Sequence[tuple[Floats, Floats, float]], size: int, only: Collection[int] | None) -> list[npt.NDArray[np.float32]]:
    if not squares:
        return []
    axes = squares[0][0]
    low = np.min([centre[:2] - half for _axes, centre, half in squares], axis=0)
    high = np.max([centre[:2] + half for _axes, centre, half in squares], axis=0)
    # Whatever is over them may cast on them, however far toward the sun it is.
    clip = np.zeros((4, 4))
    clip[0, :3], clip[1, :3], clip[3, 3] = 2.0 * axes[0] / (high[0] - low[0]), 2.0 * axes[1] / (high[1] - low[1]), 1.0
    clip[0, 3], clip[1, 3] = -(high[0] + low[0]) / (high[0] - low[0]), -(high[1] + low[1]) / (high[1] - low[1])
    depsgraph = bpy.context.evaluated_depsgraph_get()
    casters = [part for part in _gather(View("OWN", np.eye(4), clip, size, size, perspective=False), depsgraph, only) if part.owner.visible_shadow]
    heights = [float(part.middle @ axes[2]) for part in casters]
    top = max((height + part.radius for height, part in zip(heights, casters, strict=True)), default=1.0)
    bottom = min((height - part.radius for height, part in zip(heights, casters, strict=True)), default=0.0)
    middle, reach = 0.5 * (top + bottom), max(0.5 * (top - bottom), 1e-6) * 1.01
    maps = [np.full(size * size, np.inf, dtype=np.float32) for _ in squares]
    views: list[Floats] = []
    for _axes, centre, half in squares:
        view = np.eye(4)
        view[0, :3], view[1, :3], view[2, :3] = axes[0] / half, axes[1] / half, -axes[2] / reach
        view[0, 3], view[1, 3], view[2, 3] = -centre[0] / half, -centre[1] / half, middle / reach
        views.append(view)
    for part in _that_fit(casters, None):
        on = [k for k, (_axes, centre, half) in enumerate(squares) if (np.abs(axes[:2] @ part.middle - centre[:2]) < half + part.radius).all()]
        evaluated = None
        mesh = part.mesh
        if mesh is None and on:
            assert part.source is not None
            evaluated = part.source.evaluated_get(depsgraph)
            mesh = evaluated.to_mesh()
        try:
            if mesh is not None:
                matrix, points = (part.matrix, None) if part.moved is None or part.moved.rides else part.drawn()
                for k in on:
                    _ = _agent.raster_view(mesh, (views[k] @ matrix).ravel().tolist(), size, size, "BUFFERS", depth_buffer=maps[k],
                                           skip_attribute=SKIP_ATTRIBUTE, positions=points)
        finally:
            if evaluated is not None:
                evaluated.to_mesh_clear()
    return [(middle - reach * depth).reshape(size, size) for depth in maps]


def pixels_of(points: Floats) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """The rows and columns of the pixels points are on; -1 for a point that is nowhere."""
    whole = np.floor(np.where(np.isfinite(points), np.clip(points, -1.0, 1e6), -1.0)).astype(np.int64)
    return whole[:, 1], whole[:, 0]


def metres(view: View, points: Floats, depth: float) -> float:
    """How far across points in the picture reach, at a depth."""
    return float(np.linalg.norm(np.ptp(points, axis=0))) * view.pixel_size(depth) if len(points) else math.nan
