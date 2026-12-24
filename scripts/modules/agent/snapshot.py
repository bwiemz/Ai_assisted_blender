# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Multi-view diagnostic snapshots, rendered on the CPU (no GPU, window or scene changes).

Modes: CLAY (back faces tinted red), NORMAL (object normal as colour), ATTRIBUTE (a float
attribute on a blue-to-red ramp, or a colour attribute as stored), UV_CHECKER, ISLANDS, DEPTH,
TOON (``agent.toon.shade``: each object's toon settings, lit from ``light``), and the diagnostic
passes: SILHOUETTE (flat white on black, with alpha), WIREFRAME (the visible edges of faces
only), MATCAP (view-space normals on a sphere picture, :data:`MATCAPS`) and PARTS (a colour per
``agent.parts`` part, each numbered where most of it shows).
Views use Blender axes: "front" looks along +Y (from -Y), "right" looks along -X (from +X),
"top" looks down -Z, "three_quarter" is front-right at 45 degrees azimuth, 20 degrees up. Any
other view is ``"az<degrees>el<degrees>"`` (:func:`view_vectors`), and a list of views can hold
turntable presets (:data:`TURNTABLES`).
"""

from __future__ import annotations

import importlib
import json
import math
import os
import re
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import Any, cast

import _agent
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Euler, Matrix, Vector

from ._numbers import finite, number, shown, whole
from ._posing import posing
from ._result import returns
from .image import grid as _image_grid
from .image import read as _image_read
from .image import text as _image_text
from .image import write as _image_write
from .schema import suggest
from .skin import ROM_HUMANOID, BoneRotation, resolve_pose

__all__ = (
    "BACKGROUND",
    "DIAGNOSTIC_PASSES",
    "MATCAPS",
    "MODES",
    "PART_PALETTE",
    "SKIP_ATTRIBUTE",
    "TURNTABLES",
    "UNASSIGNED_COLOR",
    "VIEWS",
    "WIRE_MIN_EDGE_PX",
    "GBuffer",
    "MeshTables",
    "bounds",
    "compare",
    "diagnostic_sheet",
    "expressions",
    "gbuffer",
    "multiview",
    "panels",
    "poses",
    "resolve_views",
    "sheet",
    "view_matrices",
    "view_pixels",
    "view_vectors",
)

MODES: tuple[str, ...] = ("CLAY", "NORMAL", "ATTRIBUTE", "UV_CHECKER", "ISLANDS", "DEPTH", "TOON", "SILHOUETTE",
                          "WIREFRAME", "MATCAP", "PARTS")
#: The sphere pictures MATCAP shades with: a warm clay, a soft grey, and polished metal.
MATCAPS: tuple[str, ...] = ("CLAY", "SOFT_GREY", "METAL")
#: Part colours (sRGB, 0..1) by a part's number in the legend (the first is 1), repeating after the last.
PART_PALETTE: tuple[tuple[float, float, float], ...] = (
    (0.90, 0.30, 0.25), (0.25, 0.60, 0.90), (0.35, 0.80, 0.35), (0.95, 0.75, 0.20), (0.70, 0.40, 0.85),
    (0.20, 0.80, 0.80), (0.95, 0.55, 0.70), (0.55, 0.40, 0.25), (0.65, 0.85, 0.20), (0.30, 0.35, 0.80),
    (0.95, 0.50, 0.15), (0.50, 0.75, 0.60),
)
#: The colour of faces in no part, and of objects without parts.
UNASSIGNED_COLOR: tuple[float, float, float] = (0.55, 0.55, 0.55)

#: A boolean point attribute: points where it is true are left out of every snapshot, with the
#: triangles and edges that touch them (an outline shell, say).
SKIP_ATTRIBUTE = "agent_snapshot_skip"

#: View name -> (direction from the target to the camera, up vector).
VIEWS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "front": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "back": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    "right": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "left": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "top": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "bottom": ((0.0, 0.0, -1.0), (0.0, -1.0, 0.0)),
    "three_quarter": (
        (math.cos(math.radians(20)) * math.sin(math.radians(45)),
         -math.cos(math.radians(20)) * math.cos(math.radians(45)),
         math.sin(math.radians(20))),
        (0.0, 0.0, 1.0),
    ),
}

DEFAULT_VIEWS: tuple[str, ...] = ("front", "right", "back", "left", "top", "three_quarter")
#: Turntable presets a list of views can hold: the views round the objects 10 degrees up, every 60 or 45 degrees.
TURNTABLES: dict[str, tuple[str, ...]] = {
    "TURNTABLE_6": tuple(f"az{azimuth}el10" for azimuth in range(0, 360, 60)),
    "TURNTABLE_8": tuple(f"az{azimuth}el10" for azimuth in range(0, 360, 45)),
}
#: The passes ``diagnostic_sheet`` draws by default, a row each.
DIAGNOSTIC_PASSES: tuple[str, ...] = ("CLAY", "SILHOUETTE", "WIREFRAME", "MATCAP", "UV_CHECKER", "PARTS")
_BUFFER_MODES = ("SILHOUETTE", "WIREFRAME", "MATCAP", "PARTS")  # drawn from the visibility buffer
_ORBIT = re.compile(r"az(-?\d+(?:\.\d+)?)el(-?\d+(?:\.\d+)?)")
_EDGE_COLOR = (235, 235, 235, 255)  # WIREFRAME's lines
# Covered pixels a visible face under which WIREFRAME's lines run together: a face 3 pixels
# across is more line than face, and the row reads as the silhouette.
_WIRE_MIN_FACE_PX = 9.0
_MATCAP_LIGHT = np.array((-0.45, 0.6, 0.66)) / np.linalg.norm((-0.45, 0.6, 0.66))  # view space: toward the light

#: The colour behind every view, linear RGBA (its bytes are 46, 46, 46, 255).
BACKGROUND: tuple[float, float, float, float] = (0.18, 0.18, 0.18, 1.0)
_BACKGROUND = BACKGROUND
#: Wire lines are drawn at this opacity so dense meshes keep their shading readable.
_WIRE_COLOR = (0.0, 0.0, 0.0, 0.55)

#: In each view, an object's wire is drawn only when the median length of its edges on screen is
#: at least this many pixels: shorter edges cover the surface with lines and turn it black.
WIRE_MIN_EDGE_PX = 4.0


_MOST_SIZE = 4096  # a panel's widest render, in pixels


def _flatten(matrix: Matrix) -> list[float]:
    return [v for row in matrix for v in row]


def _world_bounds(objects: Sequence[bpy.types.Object], depsgraph: bpy.types.Depsgraph) -> tuple[Vector, float]:
    """
    Centre and radius of the combined world-space bounding boxes of the evaluated objects (the
    originals' matrices are stale until the depsgraph evaluates, e.g. right after a move).
    """
    evaluated = [obj.evaluated_get(depsgraph) for obj in objects]
    corners = [obj.matrix_world @ c for obj in evaluated for c in _local_corners(obj)]
    lo = Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners)))
    hi = Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners)))
    centre = (lo + hi) * 0.5
    radius = max((hi - lo).length * 0.5, 1e-6)
    return centre, radius


def _local_corners(obj_eval: bpy.types.Object) -> list[Vector]:
    """
    The evaluated object's bounding box corners in object space, leaving out points flagged
    ``SKIP_ATTRIBUTE`` (read from the evaluated mesh only when it has that attribute).
    """
    data = obj_eval.data
    if isinstance(data, bpy.types.Mesh) and len(data.vertices) and data.attributes.get(SKIP_ATTRIBUTE) is not None:
        flags = data.attributes[SKIP_ATTRIBUTE]
        skip = np.zeros(len(data.vertices), dtype=np.bool_)
        if isinstance(flags, bpy.types.BoolAttribute) and flags.domain == 'POINT':
            flags.data.foreach_get("value", skip)
        if not skip.all():
            co = np.empty(len(data.vertices) * 3, dtype=np.float64)
            data.vertices.foreach_get("co", co)
            kept = co.reshape(-1, 3)[~skip]
            lo, hi = kept.min(axis=0), kept.max(axis=0)
            return [Vector((x, y, z)) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    return [Vector(c) for c in obj_eval.bound_box]


def bounds(objects: Iterable[bpy.types.Object | str]) -> tuple[list[float], list[float]]:
    """
    The world bounding box views frame the evaluated objects on (outline shells and other
    ``SKIP_ATTRIBUTE`` points left out): (lo, hi). With ``view_matrices`` it gives a view's
    matrices.
    """
    objs = _resolve(objects)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = [obj.evaluated_get(depsgraph) for obj in objs]
    corners = [obj.matrix_world @ c for obj in evaluated for c in _local_corners(obj)]
    return ([min(c[k] for c in corners) for k in range(3)], [max(c[k] for c in corners) for k in range(3)])


def _cross(a: Vector, b: Vector) -> Vector:
    """3D cross product (``Vector.cross`` is typed to also return a float for 2D vectors)."""
    return Vector((a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x))


def _median_edge_px(mesh: bpy.types.Mesh, object_to_clip: Matrix, size: int) -> float | None:
    """The median length of ``mesh``'s edges in a ``size`` px view; None for no edges."""
    if len(mesh.edges) == 0:
        return None
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    edges = np.empty(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", edges)
    matrix = np.array(object_to_clip, dtype=np.float64)
    # Orthographic: clip x and y are affine in the position, and w is 1.
    xy = co.reshape(-1, 3).astype(np.float64) @ matrix[:2, :3].T
    ends = xy[edges.reshape(-1, 2)]
    lengths = np.linalg.norm(ends[:, 0] - ends[:, 1], axis=1) * (size * 0.5)
    return float(np.median(lengths))


def _check_name(kind: str, value: object, names: Iterable[str], what: str) -> str:
    """``value`` if it is one of ``names``; else an error naming ``what`` and the closest names."""
    known = list(names)
    if not isinstance(value, str):
        raise TypeError(f"{what}: {kind} must be a {kind} name, not {type(value).__name__}")
    if value not in known:
        raise ValueError(f"{what}: unknown {kind} {value!r}{suggest(value, known)}; {kind}s: {', '.join(known)}")
    return value


def _names_list(kind: str, value: object, names: Iterable[str]) -> list[str]:
    """``views`` or ``modes`` checked: a list of names (one string would be read letter by letter)."""
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise TypeError(f"{kind}s must be a list of {kind} names (such as [{next(iter(names))!r}]), not {value!r}")
    known = list(names)
    return [_check_name(kind, item, known, f"{kind}s") for item in value]


def _orbit(view: str, what: str) -> tuple[float, float] | None:
    """An ``"az<deg>el<deg>"`` view's azimuth and elevation; None for another string."""
    found = _ORBIT.fullmatch(view)
    if found is None:
        return None
    azimuth, elevation = float(found.group(1)), float(found.group(2))
    if not finite(azimuth):
        raise ValueError(f"{what}: view {view!r}: the azimuth must be a number of degrees a float holds")
    if not -90.0 <= elevation <= 90.0:
        raise ValueError(f"{what}: view {view!r}: the elevation must be from -90 to 90 degrees")
    return azimuth % 360.0, elevation


def _check_view(value: object, what: str) -> str:
    """``value`` if it names a view; else an error naming ``what`` and the value."""
    if not isinstance(value, str):
        raise TypeError(f"{what}: view must be a view name, not {type(value).__name__}")
    if value in VIEWS or _orbit(value, what) is not None:
        return value
    if value in TURNTABLES:
        raise ValueError(f"{what}: {value!r} is a list of views, not one: give it where a list of views goes")
    raise ValueError(f"{what}: unknown view {value!r}{suggest(value, [*VIEWS, *TURNTABLES])}; views: "
                     f"{', '.join(VIEWS)}, or 'az<degrees>el<degrees>' (such as 'az45el10')")


def view_vectors(view: str) -> tuple[Vector, Vector]:
    """
    A view's direction from the objects to the camera, and its up. ``view`` is a :data:`VIEWS`
    name or ``"az<degrees>el<degrees>"``: the azimuth goes round from the front toward the right
    (az0el0 is "front", az90el0 "right", az180el0 "back", az270el0 "left"), the elevation up from
    level (-90 to 90; az0el90 looks straight down, as "top"). Up is +Z, or, looking straight down
    (up), +Y (-Y), as the named views have it.

    :raises ValueError: For an unknown view, or an elevation out of range (naming the view).
    """
    name = _check_view(view, "view")
    if name in VIEWS:
        direction, up = VIEWS[name]
        return Vector(direction), Vector(up)
    orbit = _orbit(name, "view")
    assert orbit is not None
    azimuth, elevation = math.radians(orbit[0]), math.radians(orbit[1])
    parts = (math.sin(azimuth) * math.cos(elevation), -math.cos(azimuth) * math.cos(elevation), math.sin(elevation))
    direction = Vector([0.0 if abs(v) < 1e-12 else v for v in parts])  # az90el0 is exactly "right"
    return direction, _up_for(direction)


def resolve_views(views: str | Sequence[str]) -> list[str]:
    """
    The views a ``views`` argument names, each checked: a turntable preset
    (:data:`TURNTABLES`), or a list of views and presets, each preset expanded where it stands.

    :raises TypeError: For something other than a preset or a list (one view name is not a list:
        it would be read letter by letter).
    :raises ValueError: For an unknown view or preset (naming it).
    """
    given = cast(object, views)  # callers send any JSON
    if isinstance(given, str) and given in TURNTABLES:
        return list(TURNTABLES[given])
    if not isinstance(given, (list, tuple)):
        raise TypeError(f"views must be a list of views (such as ['front']) or a turntable preset "
                        f"({', '.join(TURNTABLES)}), not {shown(given)}")
    items = list(cast(Sequence[object], given))
    found: list[str] = []
    for item in items:
        if isinstance(item, str) and item in TURNTABLES:
            found.extend(TURNTABLES[item])
        else:
            found.append(_check_view(item, "views"))
    return found


#: The near and far planes' distances from the camera, in radii of the framed sphere (the camera
#: stands two radii from its centre): the sphere with half a radius to spare either way.
_CLIP = (0.5, 3.5)


def _view_projection(view: str, centre: Vector, radius: float, clip: tuple[float, float] = _CLIP
                     ) -> tuple[Matrix, Matrix]:
    """View matrix (world to camera, camera looks down -Z) and orthographic projection."""
    direction, up_hint = view_vectors(view)
    return _look(direction, up_hint, centre, radius, clip)


def _look(direction: Vector, up_hint: Vector, centre: Vector, radius: float, clip: tuple[float, float] = _CLIP
          ) -> tuple[Matrix, Matrix]:
    """
    ``_view_projection`` for any direction: the camera on ``direction`` from ``centre`` (not
    parallel to ``up_hint``), framing a sphere of ``radius``, its near and far planes ``clip``
    radii from the camera.
    """
    to_camera = direction.normalized()
    up = up_hint.normalized()
    forward = -to_camera
    right = _cross(forward, up).normalized()
    true_up = _cross(right, forward)
    eye = centre + to_camera * (radius * 2.0)
    back = -forward
    rotation = Matrix((
        (right.x, right.y, right.z),
        (true_up.x, true_up.y, true_up.z),
        (back.x, back.y, back.z),
    ))
    view_matrix = rotation.to_4x4()
    view_matrix.translation = -(rotation @ eye)

    near, far = radius * clip[0], radius * clip[1]
    s = 1.0 / (radius * 1.05)
    projection = Matrix((
        (s, 0.0, 0.0, 0.0),
        (0.0, s, 0.0, 0.0),
        (0.0, 0.0, -2.0 / (far - near), -(far + near) / (far - near)),
        (0.0, 0.0, 0.0, 1.0),
    ))
    return view_matrix, projection


def _resolve(objects: Iterable[bpy.types.Object | str]) -> list[bpy.types.Object]:
    result: list[bpy.types.Object] = []
    for item in objects:
        obj = bpy.data.objects[item] if isinstance(item, str) else item
        if obj.type in {'MESH', 'CURVE', 'SURFACE', 'META', 'FONT', 'CURVES', 'POINTCLOUD'}:
            result.append(obj)
    if not result:
        raise ValueError("no objects with geometry to snapshot")
    return result


def view_matrices(lo: Sequence[float], hi: Sequence[float], view: str = "front") -> tuple[Matrix, Matrix]:
    """
    The view matrix (world to camera) and orthographic projection that ``view_pixels`` would
    frame objects whose world bounding box is ``lo``..``hi`` with, to draw any geometry
    (``_agent.raster_view``) in the same framing without objects in the scene.
    """
    low, high = Vector(lo), Vector(hi)
    return _view_projection(view, (low + high) * 0.5, max((high - low).length * 0.5, 1e-6))


def view_pixels(
    objects: Iterable[bpy.types.Object | str],
    view: str = "front",
    mode: str = "CLAY",
    *,
    size: int = 384,
    wire: bool = False,
    attribute: str | None = None,
    uv_map: str | None = None,
    light: Sequence[float] | None = None,
    matcap: str = "CLAY",
    bounds: tuple[Sequence[float], float] | None = None,
    aa: int = 1,
) -> np.ndarray:
    """
    Render one view of the evaluated objects.

    :param wire: Draw mesh edges on top (depth tested), except on meshes whose edges are shorter
        than ``WIRE_MIN_EDGE_PX`` on screen (the median), or more than the view has pixels:
        their wire would cover them, so they are drawn shaded only.
    :param light: For TOON: the direction toward the light, in world space (default: toward
        the sun the toon materials follow, as ``agent.toon.shade``). TOON draws no wire: its
        outlines are its own.
    :param matcap: For MATCAP: one of :data:`MATCAPS`.
    :param bounds: ``(centre, radius)``, a world-space sphere to frame instead of the objects'
        bounds (another renderer's view of the same sphere then lines up pixel for pixel).
    :param aa: TOON's anti-aliasing, 1 to 4 (``size`` times it at most 4096): shaded at ``aa``
        times the size and box-filtered down (``agent.toon.shade``). The other modes draw as ever.
    :return: uint8 array of shape (size, size, 4), rows bottom first (Blender pixel order).
        SILHOUETTE is white and opaque where the objects are, black and clear elsewhere; the other
        diagnostic passes (WIREFRAME, MATCAP, PARTS) and TOON draw no wire.
    """
    factor = _check_aa(aa, size, mode == "TOON")
    return _render(objects, view, mode, size=size, wire=wire, attribute=attribute, uv_map=uv_map, light=light,
                   matcap=matcap, bounds=None if bounds is None else _check_bounds(bounds), aa=factor)[0]


def _check_bounds(value: object) -> tuple[Vector, float]:
    """``view_pixels``' ``bounds``: (centre, radius), checked."""
    if not isinstance(value, (list, tuple)) or len(cast(Sequence[object], value)) != 2:
        raise TypeError(f"bounds must be (centre, radius), not {shown(value)}")
    centre, radius = cast(Sequence[object], value)
    if isinstance(centre, str) or not isinstance(centre, Sequence) or len(centre) != 3:
        raise TypeError(f"bounds: the centre must be 3 numbers (x, y, z), not {shown(centre)}")
    point = Vector([number(v, f"bounds centre[{i}]") for i, v in enumerate(centre)])
    return point, number(radius, "bounds radius", low=0.0, above=True)


def _check_clip(value: object) -> tuple[float, float]:
    """``gbuffer``'s ``clip``: (near, far) in radii from the camera, 0 <= near < far, checked."""
    if isinstance(value, str) or not isinstance(value, Sequence) or len(value) != 2:
        raise TypeError(f"clip must be (near, far) in radii from the camera, not {shown(value)}")
    near, far = (number(v, f"clip[{i}]", low=0.0) for i, v in enumerate(value))
    if far <= near:
        raise ValueError(f"clip: the far plane ({far:g}) must lie beyond the near one ({near:g})")
    return near, far


@dataclass
class _SheetNotes:
    """What a diagnostic sheet's cells could not show as asked, gathered across its cells."""

    no_uv: dict[str, None] = field(default_factory=dict)  # objects without a UV map, in order
    dense: dict[str, float] = field(default_factory=dict)  # view -> covered pixels a visible face
    unnamed: dict[str, set[int]] = field(default_factory=dict)  # object -> part ids its table does not name

    def lines(self) -> list[str]:
        """The notes, one line each."""
        found = [f"{name} has no UV map: drawn in CLAY in the UV_CHECKER row" for name in self.no_uv]
        found += [f"{name} draws part ids {sorted(ids)} that its part table does not name: drawn in the unassigned "
                  f"colour" for name, ids in self.unnamed.items()]
        if self.dense:
            found.append(f"WIREFRAME is too dense to read in {', '.join(self.dense)} (as few as "
                         f"{min(self.dense.values()):.1f} pixels a visible face): draw a part close-up with part=, "
                         f"or a larger size")
        return found


def _render(
    objects: Iterable[bpy.types.Object | str],
    view: str,
    mode: str,
    *,
    size: int,
    wire: bool,
    attribute: str | None,
    uv_map: str | None,
    framing: Sequence[bpy.types.Object] | None = None,
    depth_out: np.ndarray | None = None,
    light: Sequence[float] | None = None,
    matcap: str = "CLAY",
    bounds: tuple[Vector, float] | None = None,
    notes: _SheetNotes | None = None,
    aa: int = 1,
    tables: _Tables | None = None,
) -> tuple[np.ndarray, dict[str, float | None]]:
    """
    ``view_pixels``, and the objects whose wire was too dense to draw: name -> the median edge
    length on screen in pixels (None when not measured: more edges than the view has pixels).
    ``framing``: frame these objects' bounds instead of the drawn objects'. ``depth_out``: a
    ``size * size`` float32 array of inf to use as the depth buffer (bottom row first); it holds
    the depth where the objects cover a pixel and stays inf elsewhere. ``bounds``: frame this
    (centre, radius) instead. ``notes``: gather here what the view could not show as asked, and
    draw on where a mode cannot instead of raising (UV_CHECKER draws a mesh without UVs in CLAY).
    ``aa``: TOON's anti-aliasing (checked by the caller). ``tables``: the mesh tables read for a
    sheet's other views.
    """
    _ = _check_name("mode", mode, MODES, "mode")
    _ = _check_name("matcap", matcap, MATCAPS, "matcap")
    objs, depsgraph, view_matrix, projection = _frame(objects, view, framing, bounds)

    depth = np.full(size * size, np.inf, dtype=np.float32) if depth_out is None else depth_out
    if depth.shape != (size * size,) or depth.dtype != np.float32:
        raise ValueError(f"depth_out must be a float32 array of {size * size}, not {depth.dtype} {depth.shape}")
    if mode == "TOON":
        # agent.toon builds on this module, so it is loaded when first needed, not imported.
        toon = importlib.import_module(".toon", __package__)
        buffer = _draw_gbuffer(objs, depsgraph, view_matrix, projection, size * aa, toon.gbuffer_attributes(objs),
                               tables)
        near = buffer.depth if aa == 1 else buffer.depth.reshape(size, aa, size, aa).min(axis=(1, 3))
        np.minimum(depth, near.ravel(), out=depth)
        shaded: np.ndarray = toon.shade(buffer, aa=aa) if light is None else toon.shade(buffer, light=light, aa=aa)
        return shaded, {}
    if mode in _BUFFER_MODES:
        numbers = _part_numbers(objs)[1] if mode == "PARTS" else None
        buffer = _draw_gbuffer(objs, depsgraph, view_matrix, projection, size,
                               (_parts_module().PART_ATTRIBUTE,) if numbers is not None else (), tables,
                               bare=mode == "SILHOUETTE")
        np.minimum(depth, buffer.depth.ravel(), out=depth)
        if mode == "SILHOUETTE":
            return _shade_silhouette(buffer), {}
        if mode == "WIREFRAME":
            lines, per_face = _shade_wireframe(buffer)
            if notes is not None and per_face < _WIRE_MIN_FACE_PX:
                notes.dense[view] = per_face
            return lines, {}
        if mode == "MATCAP":
            return _shade_matcap(buffer, matcap), {}
        assert numbers is not None
        return _shade_parts(buffer, numbers, size, None if notes is None else notes.unnamed), {}

    color = np.empty((size, size, 4), dtype=np.uint8)
    color[:, :] = [round(c * 255) for c in _BACKGROUND]
    wire_skipped: dict[str, float | None] = {}
    for index, obj in enumerate(objs):
        obj_eval = obj.evaluated_get(depsgraph)
        mesh = obj_eval.to_mesh()
        if mesh is None:
            continue
        try:
            object_to_view = view_matrix @ obj_eval.matrix_world
            drawn_as = mode
            if mode == "UV_CHECKER" and notes is not None and uv_map is None and not len(mesh.uv_layers):
                drawn_as = "CLAY"
                notes.no_uv[obj.name] = None
            draw_wire = wire
            if wire:
                # More edges than pixels: lines a pixel or less long that cover the whole
                # surface (a 25M-face mesh came out black), and most of the snapshot's time;
                # not measured. Otherwise the median edge on screen decides: a small dense head
                # on a body is black too.
                median = None if len(mesh.edges) > size * size else _median_edge_px(
                    mesh, projection @ object_to_view, size)
                if len(mesh.edges) > size * size or (median is not None and median < WIRE_MIN_EDGE_PX):
                    draw_wire = False
                    wire_skipped[obj.name] = None if median is None else round(median, 2)
            _agent.raster_view(
                mesh,
                _flatten(projection @ object_to_view),
                size,
                size,
                drawn_as,
                view_matrix=_flatten(object_to_view),
                attribute=attribute,
                uv_map=uv_map,
                wire=draw_wire,
                wire_color=_WIRE_COLOR,
                background=_BACKGROUND,
                color_buffer=color,
                depth_buffer=depth,
                id_seed=index,
                skip_attribute=SKIP_ATTRIBUTE,
            )
        finally:
            obj_eval.to_mesh_clear()
    return color, wire_skipped


def _frame(objects: Iterable[bpy.types.Object | str], view: str, framing: Sequence[bpy.types.Object] | None,
           bounds: tuple[Vector, float] | None = None, clip: tuple[float, float] = _CLIP
           ) -> tuple[list[bpy.types.Object], bpy.types.Depsgraph, Matrix, Matrix]:
    """
    The objects with geometry, the evaluated depsgraph, and the view and projection framing them
    (or ``framing``'s objects, or the sphere ``bounds``: (centre, radius)), clipped at ``clip``.
    """
    objs = _resolve(objects)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    centre, radius = bounds if bounds is not None else _world_bounds(list(framing) if framing else objs, depsgraph)
    view_matrix, projection = _view_projection(view, centre, radius, clip)
    return objs, depsgraph, view_matrix, projection


@dataclass(frozen=True, eq=False)
class MeshTables:
    """
    One object's evaluated mesh as ``gbuffer`` drew it: copies, so values can be looked up after
    the evaluated mesh is gone. Corners, triangles and faces are those of the evaluated mesh
    (modifiers applied), which can differ from the object's own mesh.
    """

    name: str
    #: Object to world, (4, 4).
    matrix_world: npt.NDArray[np.float64]
    #: Vertex positions in object space, (V, 3).
    positions: npt.NDArray[np.float32]
    #: The vertex of each face corner, (C,).
    corner_verts: npt.NDArray[np.int32]
    #: The corners of each triangle (``loop_triangles``' ``loops``), (T, 3).
    corner_tris: npt.NDArray[np.int32]
    #: The face of each triangle, (T,).
    tri_faces: npt.NDArray[np.int32]
    #: Corner normals in object space, custom normals included, (C, 3).
    corner_normals: npt.NDArray[np.float32]
    #: Each face's material slot, (F,).
    material_indices: npt.NDArray[np.int32]
    #: UV map name -> per-corner UVs, (C, 2).
    uv_maps: Mapping[str, npt.NDArray[np.float32]]
    #: The active UV map, None without UV maps.
    active_uv: str | None = None
    #: The UV map that renders (``active_render``: the one a material's UV node with no map name
    #: reads), None without UV maps.
    render_uv: str | None = None
    #: Attributes ``gbuffer`` was asked for: name -> (domain, values), one row per element of
    #: the domain ('POINT', 'CORNER' or 'FACE').
    attributes: Mapping[str, tuple[str, npt.NDArray[np.float64]]] = field(default_factory=dict[str, Any])


#: Attribute data types ``gbuffer`` reads: type -> (``foreach_get`` property, components).
_ATTRIBUTE_READS: dict[str, tuple[str, int]] = {
    'FLOAT': ("value", 1), 'INT': ("value", 1), 'INT8': ("value", 1), 'BOOLEAN': ("value", 1),
    'FLOAT2': ("vector", 2), 'FLOAT_VECTOR': ("vector", 3), 'FLOAT_COLOR': ("color", 4), 'BYTE_COLOR': ("color", 4),
}
_ATTRIBUTE_DOMAINS = ('POINT', 'CORNER', 'FACE')


def _read_attribute(mesh: bpy.types.Mesh, name: str) -> tuple[str, npt.NDArray[np.float64]] | None:
    """(domain, values) of attribute ``name``, None when the mesh has none of that name."""
    attribute = mesh.attributes.get(name)
    if attribute is None:
        return None
    read = _ATTRIBUTE_READS.get(attribute.data_type)
    if read is None or attribute.domain not in _ATTRIBUTE_DOMAINS:
        raise ValueError(f"attributes: {name!r} on {mesh.name!r} is a {attribute.data_type} on {attribute.domain}; "
                         f"readable are {', '.join(_ATTRIBUTE_READS)} on {', '.join(_ATTRIBUTE_DOMAINS)}")
    prop, width = read
    count = len(attribute.data)
    out = np.empty(count * width, dtype=np.bool_ if attribute.data_type == 'BOOLEAN' else np.float64)
    if count:
        attribute.data.foreach_get(prop, out)
    values = out.astype(np.float64)
    return attribute.domain, values.reshape(-1, width) if width > 1 else values


def _mesh_tables(name: str, matrix_world: Matrix, mesh: bpy.types.Mesh | None,
                 attributes: Sequence[str] = ()) -> MeshTables:
    """Copy what ``GBuffer`` needs out of an evaluated mesh (None: an object that gave no mesh)."""
    def ints(count: int, collection: Any, prop: str, width: int = 1) -> npt.NDArray[np.int32]:
        out = np.empty(count * width, dtype=np.int32)
        if count:
            collection.foreach_get(prop, out)
        return out.reshape(-1, width) if width > 1 else out

    def floats(count: int, collection: Any, prop: str, width: int) -> npt.NDArray[np.float32]:
        out = np.empty(count * width, dtype=np.float32)
        if count:
            collection.foreach_get(prop, out)
        return out.reshape(-1, width)

    world = np.array(matrix_world, dtype=np.float64)
    if mesh is None:
        return MeshTables(name, world, np.empty((0, 3), np.float32), np.empty(0, np.int32),
                          np.empty((0, 3), np.int32), np.empty(0, np.int32), np.empty((0, 3), np.float32),
                          np.empty(0, np.int32), {})
    mesh.calc_loop_triangles()
    tris, corners = len(mesh.loop_triangles), len(mesh.loops)
    return MeshTables(
        name=name,
        matrix_world=world,
        positions=floats(len(mesh.vertices), mesh.vertices, "co", 3),
        corner_verts=ints(corners, mesh.loops, "vertex_index"),
        corner_tris=ints(tris, mesh.loop_triangles, "loops", 3),
        tri_faces=ints(tris, mesh.loop_triangles, "polygon_index"),
        corner_normals=floats(len(mesh.corner_normals), mesh.corner_normals, "vector", 3),
        material_indices=ints(len(mesh.polygons), mesh.polygons, "material_index"),
        uv_maps={layer.name: floats(corners, layer.uv, "vector", 2) for layer in mesh.uv_layers},
        active_uv=mesh.uv_layers.active.name if mesh.uv_layers.active is not None else None,
        render_uv=next((layer.name for layer in mesh.uv_layers if layer.active_render), None),
        attributes={n: read for n in attributes if (read := _read_attribute(mesh, n)) is not None},
    )


@dataclass(frozen=True, eq=False)
class GBuffer:
    """
    A visibility buffer: per pixel, which object and triangle is drawn there and where on the
    triangle, rows bottom first. Values on the meshes (UVs, normals, colours, positions) are
    interpolated to pixels with ``corner_values``, ``point_values`` and ``face_values``; pixels
    another object (or nothing) covers are NaN.
    """

    #: The ``loop_triangles`` index drawn at each pixel, -1 where nothing is, (H, W).
    tri: npt.NDArray[np.int32]
    #: Perspective-correct weights of the triangle's 2nd and 3rd corners (the 1st is 1 - both), (H, W, 2).
    bary: npt.NDArray[np.float32]
    #: The index into ``names`` of the object drawn at each pixel, -1 where nothing is, (H, W).
    object: npt.NDArray[np.int32]
    #: Normalised device depth, inf where nothing is drawn, (H, W).
    depth: npt.NDArray[np.float32]
    #: The drawn objects' names.
    names: list[str]
    #: World to camera (the camera looks down -Z).
    view_matrix: Matrix
    #: Camera to clip space (orthographic).
    projection: Matrix
    #: Each object's evaluated mesh tables, in ``names`` order.
    meshes: tuple[MeshTables, ...]

    def mask(self, index: int) -> npt.NDArray[np.bool_]:
        """The pixels object ``index`` is drawn on, (H, W)."""
        return self.object == self._index(index)

    def corner_values(self, index: int, values: npt.ArrayLike,
                      matrix: npt.NDArray[np.float64] | None = None) -> npt.NDArray[np.float64]:
        """
        Per-corner ``values`` of object ``index`` (one row per corner of its evaluated mesh, such
        as UVs, custom normals or colours) interpolated to its pixels: (H, W) for (C,) values,
        (H, W, k) for (C, k); NaN off the object. ``matrix``: multiply each row by it first (k, k).
        """
        tables = self.meshes[self._index(index)]
        data = self._values(values, len(tables.corner_verts), "corner", tables.name)
        return self._interpolate(index, data, lambda tri: tables.corner_tris[tri], matrix)

    def point_values(self, index: int, values: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """``corner_values`` for per-vertex ``values`` (one row per vertex of the evaluated mesh)."""
        tables = self.meshes[self._index(index)]
        data = self._values(values, len(tables.positions), "vertex", tables.name)
        return self._interpolate(index, data, lambda tri: tables.corner_verts[tables.corner_tris[tri]])

    def face_values(self, index: int, values: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Per-face ``values`` of object ``index`` at its pixels (constant over each face); NaN off it."""
        tables = self.meshes[self._index(index)]
        data = self._values(values, len(tables.material_indices), "face", tables.name)
        mask = self.mask(index)
        out = np.full(self.tri.shape + data.shape[1:], np.nan)
        out[mask] = data[tables.tri_faces[self.tri[mask]]]
        return out

    def attribute(self, index: int, name: str) -> npt.NDArray[np.float64] | None:
        """
        Attribute ``name`` of object ``index`` at its pixels, interpolated as its domain needs
        (NaN off the object); None when ``gbuffer`` was not asked for it or the evaluated mesh has
        none of that name.
        """
        found = self.meshes[self._index(index)].attributes.get(name)
        if found is None:
            return None
        domain, values = found
        if domain == 'POINT':
            return self.point_values(index, values)
        if domain == 'CORNER':
            return self.corner_values(index, values)
        return self.face_values(index, values)

    def world_positions(self) -> npt.NDArray[np.float64]:
        """The world-space position drawn at each pixel, (H, W, 3); NaN where nothing is drawn."""
        out = np.full((*self.tri.shape, 3), np.nan)
        for index, tables in enumerate(self.meshes):
            mask = self.mask(index)
            corners = tables.corner_verts[tables.corner_tris[self.tri[mask]]].ravel()
            verts, back = np.unique(corners, return_inverse=True)  # only those drawn are moved
            world = tables.positions[verts].astype(np.float64) @ tables.matrix_world[:3, :3].T + tables.matrix_world[:3, 3]
            bary = self.bary[mask].astype(np.float64)
            weights = np.column_stack((1.0 - bary[:, 0] - bary[:, 1], bary[:, 0], bary[:, 1]))
            out[mask] = np.einsum("nk,nkj->nj", weights, world[back.reshape(-1, 3)])
        return out

    def without(self, names: Sequence[str]) -> GBuffer:
        """
        This view drawn again, at the same size and from the same camera, without the objects
        ``names``: what they hide. The rest are drawn as the scene evaluates them now, keeping
        the attributes this buffer has.

        :raises TypeError: If ``names`` is not a list of names.
        :raises ValueError: For a name this buffer did not draw.
        """
        given = cast(object, names)
        if isinstance(given, str) or not isinstance(given, Sequence):
            raise TypeError(f"names must be a list of object names, not {given!r}")
        left_out = {_check_name("object", name, self.names, "names") for name in names}
        objs = [obj for name in self.names if name not in left_out
                and (obj := bpy.data.objects.get(name)) is not None]
        attributes = sorted({name for tables in self.meshes for name in tables.attributes})
        depsgraph = bpy.context.evaluated_depsgraph_get()
        return _draw_gbuffer(objs, depsgraph, self.view_matrix, self.projection, self.tri.shape[0], attributes)

    def _index(self, index: object) -> int:
        return whole(index, "index", low=0, high=len(self.names) - 1)

    @staticmethod
    def _values(values: npt.ArrayLike, count: int, what: str, name: str) -> npt.NDArray[Any]:
        """``values`` as an array, checked; ``_interpolate`` makes the rows it needs float64."""
        data = np.asarray(values)
        if data.dtype.kind not in "biuf":
            raise TypeError(f"values must be numbers, not an array of {data.dtype}")
        if data.ndim == 0 or len(data) != count:
            raise ValueError(f"values must have one row per {what} of {name!r}'s evaluated mesh ({count}), "
                             f"not shape {data.shape}")
        return data

    def _interpolate(self, index: int, data: npt.NDArray[Any],
                     rows: Callable[[npt.NDArray[np.int32]], npt.NDArray[np.int32]],
                     matrix: npt.NDArray[np.float64] | None = None) -> npt.NDArray[np.float64]:
        """
        ``data`` rows ``rows(tri)`` (corners or vertices, (n, 3)) blended by each pixel's weights,
        each row times ``matrix`` first when given. Only the rows drawn are read: a view shows few
        of a dense mesh's.
        """
        mask = self.mask(index)
        tri = self.tri[mask]
        bary = self.bary[mask].astype(np.float64)
        weights = np.column_stack((1.0 - bary[:, 0] - bary[:, 1], bary[:, 0], bary[:, 1]))
        drawn = data[rows(tri)].astype(np.float64)
        if matrix is not None:
            drawn = (drawn.reshape(-1, data.shape[1]) @ matrix).reshape(drawn.shape)
        out = np.full(self.tri.shape + data.shape[1:], np.nan)
        out[mask] = np.einsum("nk,nk...->n...", weights, drawn)
        return out


def gbuffer(objects: Iterable[bpy.types.Object | str], view: str = "front", *, size: int = 384,
            attributes: Sequence[str] = (), direction: Sequence[float] | None = None,
            bounds: tuple[Sequence[float], float] | None = None,
            clip: tuple[float, float] | None = None) -> GBuffer:
    """
    The visibility buffer of one view of the evaluated objects, framed as ``view_pixels`` frames
    them, for shading on the CPU (``toon.shade``) or reading mesh values per pixel. The scene is
    not changed.

    :param objects: Objects or names; those without geometry are left out, as ``view_pixels`` does.
    :param size: Width and height in pixels, 32 to 4096.
    :param attributes: Attribute names to keep for ``GBuffer.attribute`` (point, corner or face
        domain; numbers, vectors or colours). A mesh without one simply has none.
    :param direction: Instead of ``view``, any view: the direction from the objects to the camera
        (x, y, z, any length but 0), framed alike. Up is +Z, or, looking straight down (up), +Y
        (-Y), as the named views have it: ``(0, -1, 0)`` draws as ``"front"`` does.
    :param bounds: ``(centre, radius)``: frame this world-space sphere instead of the objects'
        bounds, as ``view_pixels`` does.
    :param clip: ``(near, far)``: the near and far planes' distances from the camera, in radii of
        the framed sphere (the camera stands two radii from its centre); None: (0.5, 3.5). Unreal's
        orthographic shots (the lookdev gym's) clip at (0, 4).
    :raises ValueError: For an attribute ``GBuffer.attribute`` cannot read (an edge domain, a
        matrix, ...), a direction of length 0, or a ``clip`` whose far plane is not beyond its near
        one or whose near plane is behind the camera.
    """
    size = _check_size(size)
    names = cast(object, attributes)  # callers send any JSON
    if isinstance(names, str) or not isinstance(names, Sequence) or \
            not all(isinstance(n, str) for n in names):
        raise TypeError(f"attributes must be a list of attribute names, not {attributes!r}")
    sphere = None if bounds is None else _check_bounds(bounds)
    planes = _CLIP if clip is None else _check_clip(clip)
    if direction is None:
        objs, depsgraph, view_matrix, projection = _frame(objects, view, None, sphere, planes)
    else:
        towards = _direction(direction)
        objs = _resolve(objects)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        centre, radius = sphere if sphere is not None else _world_bounds(objs, depsgraph)
        view_matrix, projection = _look(towards, _up_for(towards), centre, radius, planes)
    return _draw_gbuffer(objs, depsgraph, view_matrix, projection, size, attributes)


def _direction(direction: object) -> Vector:
    """``direction`` as a unit vector, else an error naming it."""
    if isinstance(direction, str) or not isinstance(direction, Sequence) or len(direction) != 3:
        raise TypeError(f"direction must be 3 numbers (x, y, z), not {shown(direction)}")
    values = [number(value, "direction") for value in direction]
    towards = Vector(values)
    if towards.length == 0.0:
        raise ValueError("direction must not be 0: give the direction from the objects to the camera")
    return towards.normalized()


def _up_for(towards: Vector) -> Vector:
    """The up the named views use for a camera looking back along ``towards``: +Z, or +Y looking
    straight down and -Y straight up."""
    if abs(towards.x) <= 1e-12 and abs(towards.y) <= 1e-12:
        return Vector((0.0, 1.0 if towards.z > 0.0 else -1.0, 0.0))
    return Vector((0.0, 0.0, 1.0))


class _Tables:
    """
    The mesh tables of the objects a sheet draws, read once for all its views (a dense mesh's take
    longer to read than to draw). Only for as long as the scene stands still.
    """

    def __init__(self) -> None:
        self._attributes: tuple[str, ...] = ()
        self._found: dict[int, MeshTables] = {}

    def of(self, obj: bpy.types.Object, matrix_world: Matrix, mesh: bpy.types.Mesh,
           attributes: Sequence[str]) -> MeshTables:
        if tuple(attributes) != self._attributes:  # another mode's: keep one set, they are large
            self._attributes = tuple(attributes)
            self._found.clear()
        key = obj.session_uid
        if key not in self._found:
            self._found[key] = _mesh_tables(obj.name, matrix_world, mesh, attributes)
        return self._found[key]


def _draw_gbuffer(objs: Sequence[bpy.types.Object], depsgraph: bpy.types.Depsgraph, view_matrix: Matrix,
                  projection: Matrix, size: int, attributes: Sequence[str] = (), tables: _Tables | None = None,
                  *, bare: bool = False) -> GBuffer:
    """
    ``gbuffer`` for objects already resolved and framed. ``tables``: where to keep the meshes'
    tables for the next view. ``bare``: leave them empty, where only what is covered matters.
    """
    tables = _Tables() if tables is None else tables
    pixels = size * size
    tri = np.full(pixels, -1, dtype=np.int32)
    bary = np.zeros(pixels * 2, dtype=np.float32)
    ids = np.full(pixels, -1, dtype=np.int32)
    depth = np.full(pixels, np.inf, dtype=np.float32)
    meshes: list[MeshTables] = []
    for index, obj in enumerate(objs):
        obj_eval = obj.evaluated_get(depsgraph)
        mesh = obj_eval.to_mesh()
        if mesh is None:
            meshes.append(_mesh_tables(obj.name, obj_eval.matrix_world, None))
            continue
        try:
            object_to_view = view_matrix @ obj_eval.matrix_world
            _ = _agent.raster_view(mesh, _flatten(projection @ object_to_view), size, size, "BUFFERS",
                                   depth_buffer=depth, tri_buffer=tri, bary_buffer=bary, object_buffer=ids, id_seed=index,
                                   skip_attribute=SKIP_ATTRIBUTE)
            meshes.append(_mesh_tables(obj.name, obj_eval.matrix_world, None) if bare
                          else tables.of(obj, obj_eval.matrix_world, mesh, attributes))
        finally:
            obj_eval.to_mesh_clear()
    return GBuffer(tri=tri.reshape(size, size), bary=bary.reshape(size, size, 2), object=ids.reshape(size, size),
                   depth=depth.reshape(size, size), names=[obj.name for obj in objs], view_matrix=view_matrix,
                   projection=projection, meshes=tuple(meshes))


def _save_png(pixels: np.ndarray, filepath: str) -> None:
    height, width = pixels.shape[:2]
    image = bpy.data.images.new("agent_snapshot_tmp", width, height, alpha=True)
    try:
        flat = (pixels.astype(np.float32) / 255.0).ravel()
        # foreach_set takes any buffer (the fast path); the stub only lists Sequence.
        image.pixels.foreach_set(flat)  # pyright: ignore[reportArgumentType]
        image.filepath_raw = filepath
        image.file_format = 'PNG'
        image.save()
    finally:
        bpy.data.images.remove(image)


_snapshot_counter = 0


@returns("filepath", "width", "height", "cells", "wire_skipped", "wire_notes",
         nested={"wire_notes": ("*",), "wire_notes.*": ("median_edge_px", "views_skipped")})
def multiview(
    objects: Iterable[bpy.types.Object | str],
    *,
    views: str | Sequence[str] = DEFAULT_VIEWS,
    modes: Sequence[str] = ("CLAY",),
    size: int = 384,
    wire: bool = True,
    attribute: str | None = None,
    uv_map: str | None = None,
    filepath: str | None = None,
    light: Sequence[float] | None = None,
    matcap: str = "CLAY",
    aa: int = 1,
) -> dict[str, Any]:
    """
    Render a contact sheet: one row per mode, one column per view, each cell ``size`` pixels.

    :param objects: Objects (or names); their evaluated geometry is drawn together.
    :param views: Views (``VIEWS`` names or ``"az<deg>el<deg>"``) and turntable presets
        (:data:`TURNTABLES`), or one preset.
    :param modes: Names from ``MODES``. ATTRIBUTE needs ``attribute``.
    :param wire: Draw mesh edges on top (depth tested), except, in each view, on meshes whose
        edges are shorter than ``WIRE_MIN_EDGE_PX`` on screen (the median), or more than a cell
        has pixels: their wire would cover them, so they are drawn shaded only.
    :param light: For TOON: the direction toward the light, as ``view_pixels`` takes it.
    :param matcap: For MATCAP: one of :data:`MATCAPS`.
    :param filepath: PNG path; default ``<bpy.app.tempdir>/agent_snapshot_<n>.png``.
    :param aa: TOON's anti-aliasing, as ``view_pixels`` takes it.
    :return: {"filepath", "width", "height", "cells": [[view, mode], ...], "wire_skipped": [names],
        "wire_notes": {name: {"median_edge_px", "views_skipped": [views]}}} with cells in reading
        order (first row left to right, then the next row), and the objects drawn without their
        wire in some view: ``median_edge_px`` is the shortest median over those views (None when
        not measured: more edges than a cell has pixels).
    """
    global _snapshot_counter
    objs = _resolve(objects)
    views, modes = resolve_views(views), _names_list("mode", modes, MODES)
    rows, cols = len(modes), len(views)
    if rows == 0 or cols == 0:
        raise ValueError("need at least one view and one mode")
    factor = _check_aa(aa, size, "TOON" in modes)
    sheet = np.zeros((rows * size, cols * size, 4), dtype=np.uint8)
    cells: list[list[str]] = []
    wire_skipped: list[str] = []
    wire_notes: dict[str, dict[str, Any]] = {}
    tables = _Tables()
    for r, mode in enumerate(modes):
        for c, view in enumerate(views):
            cell, skipped = _render(
                objs, view, mode, size=size, wire=wire, attribute=attribute, uv_map=uv_map, light=light, matcap=matcap,
                aa=factor, tables=tables)
            for name, median in skipped.items():
                if name not in wire_skipped:
                    wire_skipped.append(name)
                note = wire_notes.setdefault(name, {"median_edge_px": None, "views_skipped": []})
                if view not in note["views_skipped"]:
                    note["views_skipped"].append(view)
                if median is not None and (note["median_edge_px"] is None or median < note["median_edge_px"]):
                    note["median_edge_px"] = median
            # Row 0 is the top of the picture; pixel rows are stored bottom first.
            top = (rows - 1 - r) * size
            sheet[top:top + size, c * size:(c + 1) * size] = _opaque(cell)
            cells.append([view, mode])

    if filepath is None:
        _snapshot_counter += 1
        filepath = os.path.join(bpy.app.tempdir or "/tmp", f"agent_snapshot_{_snapshot_counter}.png")
    _save_png(sheet, filepath)
    return {"filepath": filepath, "width": cols * size, "height": rows * size, "cells": cells,
            "wire_skipped": wire_skipped, "wire_notes": wire_notes}


# --- Labelled QA sheets ------------------------------------------------------------------------

#: The keys a ``sheet`` panel may have.
PANEL_KEYS = ("objects", "view", "mode", "label", "armature", "pose", "shape_keys", "frame", "wire", "attribute",
              "uv_map", "light", "image", "matcap", "part", "bounds")
#: Expression sheets show at most this many shape keys.
_MAX_EXPRESSIONS = 24
_LABEL_COLOR = (0.95, 0.95, 0.95, 1.0)


def _objects_of(value: object, what: str) -> list[bpy.types.Object]:
    """An object, a name, or a list of them, as objects; ValueError naming unknown names."""
    items: list[object] = list(cast("Sequence[object]", value)) if isinstance(value, (list, tuple)) else [value]
    found: list[bpy.types.Object] = []
    for item in items:
        if isinstance(item, bpy.types.Object):
            found.append(item)
        elif isinstance(item, str):
            obj = bpy.data.objects.get(item)
            if obj is None:
                raise ValueError(f"{what}: no object {item!r}{suggest(item, bpy.data.objects.keys())}")
            found.append(obj)
        else:
            raise TypeError(f"{what} must be objects or object names, not {type(item).__name__}")
    if not found:
        raise ValueError(f"{what} is empty")
    return found


def _pose_rotations(armature_obj: bpy.types.Object, pose: object, what: str) -> dict[str, Matrix]:
    """A panel's ``pose`` (rotations, or a ``ROM_HUMANOID`` name) as local rotation matrices."""
    if isinstance(pose, str):
        if pose not in ROM_HUMANOID:
            raise ValueError(f"{what}: no pose {pose!r} in ROM_HUMANOID{suggest(pose, ROM_HUMANOID)}")
        pose = ROM_HUMANOID[pose]
    if not isinstance(pose, Mapping):
        raise TypeError(f"{what}: pose must be a ROM_HUMANOID name or {{bone: rotation}}, not {type(pose).__name__}")
    resolved = resolve_pose(armature_obj, cast("Mapping[str, BoneRotation]", pose))
    return {bone: Euler(tuple(math.radians(a) for a in xyz), 'XYZ').to_matrix() for bone, xyz in resolved.items()}


@contextmanager
def _panel_state(panel: Mapping[str, Any], objects: Sequence[bpy.types.Object], what: str) -> Generator[None]:
    """Apply a panel's frame, shape keys and pose; put everything back afterwards."""
    scene = bpy.context.scene
    with ExitStack() as stack:
        if panel.get("frame") is not None:
            frame = panel["frame"]
            if isinstance(frame, bool) or not isinstance(frame, (int, float)):
                raise TypeError(f"{what}: frame must be a number, not {type(frame).__name__}")
            if not finite(frame):
                raise ValueError(f"{what}: frame must be a finite number, not {shown(frame)}")
            old_frame, old_subframe = scene.frame_current, scene.frame_subframe
            stack.callback(scene.frame_set, old_frame, subframe=old_subframe)
            # Floor, not int(): frame_set takes a subframe from 0 to 1 (-1.5 is -2 and a half).
            whole = math.floor(frame)
            scene.frame_set(whole, subframe=float(frame) - whole)
        shape_keys = panel.get("shape_keys")
        if shape_keys:
            if not isinstance(shape_keys, Mapping):
                raise TypeError(f"{what}: shape_keys must be {{name: value}}, not {type(shape_keys).__name__}")
            blocks: list[bpy.types.ShapeKey] = []
            names: set[str] = set()
            for obj in objects:
                key = getattr(obj.data, "shape_keys", None)
                if isinstance(key, bpy.types.Key):
                    blocks.extend(key.key_blocks)
                    names.update(key.key_blocks.keys())
            values = cast("Mapping[str, object]", shape_keys)
            for name in values:
                if name not in names:
                    raise ValueError(f"{what}: no shape key {name!r} on {', '.join(o.name for o in objects)}"
                                     f"{suggest(str(name), names)}")
            saved = [(block, block.value) for block in blocks if block.name in values]

            def restore() -> None:
                for block, value in saved:
                    block.value = value

            stack.callback(restore)
            for block, _value in saved:
                value = values[block.name]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise TypeError(f"{what}: shape key {block.name!r} value must be a number, not {value!r}")
                block.value = float(value)
        armature = panel.get("armature")
        if panel.get("pose") is not None:
            if armature is None:
                raise ValueError(f"{what}: pose needs an armature")
            rig = _objects_of(armature, f"{what}: armature")[0]
            rotations = _pose_rotations(rig, panel["pose"], what)
            apply = stack.enter_context(posing(rig, None))
            apply(rotations)
        bpy.context.view_layer.update()
        yield


def _label_cell(pixels: np.ndarray, label: str, size: int) -> npt.NDArray[np.float32]:
    """A rendered cell (uint8, bottom row first) as float RGBA, top row first, with its label on a
    darkened strip at the top."""
    cell = pixels[::-1].astype(np.float32) / 255.0
    if label:
        strip = max(12, size // 12)
        cell[:strip, :, :3] *= 0.45
        text_px = max(8, round(strip * 0.72))
        cell = _image_text(cell, label, (4, (strip - math.ceil(text_px * 1.3)) // 2), origin="TOP", size_px=text_px,
                          color=_LABEL_COLOR)
    return cell


def _assemble(cells: Sequence[npt.NDArray[np.float32]], columns: int, size: int, title: str | None,
              filepath: str | None, labels: list[str]) -> dict[str, Any]:
    """Lay ``cells`` out in rows of ``columns`` under a title row, and write the PNG."""
    global _snapshot_counter
    grid = _image_grid(cells, columns=columns, origin="TOP", pad=0, background=_BACKGROUND)
    if title:
        row = max(20, size // 8)
        heading = np.empty((row, grid.shape[1], 4), dtype=np.float32)
        heading[...] = (0.08, 0.08, 0.08, 1.0)
        text_px = max(10, round(row * 0.6))
        heading = _image_text(heading, title, (6, (row - math.ceil(text_px * 1.3)) // 2), origin="TOP",
                             size_px=text_px, color=_LABEL_COLOR)
        grid = np.concatenate((heading, grid))
    if filepath is None:
        _snapshot_counter += 1
        filepath = os.path.join(bpy.app.tempdir or "/tmp", f"agent_sheet_{_snapshot_counter}.png")
    written = _image_write(filepath, grid, origin="TOP")
    return {"filepath": str(written), "width": int(grid.shape[1]), "height": int(grid.shape[0]), "panels": labels}


def _positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive int, not {value!r}")
    return value


def _check_aa(aa: object, size: object, toon: bool) -> int:
    """``aa`` (TOON's anti-aliasing, 1 to 4), checked: with ``toon`` (a TOON view is drawn) and
    ``aa`` over 1, ``size`` times it at most ``_MOST_SIZE``. aa=1 and the other modes add no limit.
    ``size`` must be an int first (a TypeError naming it), as the callers that do not check it pass it."""
    if isinstance(size, bool) or not isinstance(size, int):
        raise TypeError(f"size must be an int, not {type(size).__name__}")
    factor = whole(aa, "aa", low=1, high=4)
    if toon and factor > 1 and size * factor > _MOST_SIZE:
        raise ValueError(f"aa: {size} px at aa {factor} shades {size * factor} px a side, over the {_MOST_SIZE} a "
                         "view may; lower size or aa")
    return factor


def _check_size(size: object) -> int:
    if isinstance(size, bool) or not isinstance(size, int):
        raise TypeError(f"size must be an int, not {type(size).__name__}")
    if size < 32:
        raise ValueError(f"size must be at least 32, not {shown(size)}")
    if size > _MOST_SIZE:
        raise ValueError(f"size must be at most {_MOST_SIZE}, not {shown(size)}")
    return size


@returns("filepath", "width", "height", "panels")
def sheet(panels: Sequence[Mapping[str, Any]], *, columns: int | None = None, size: int = 384,
          title: str | None = None, filepath: str | None = None, aa: int = 1) -> dict[str, Any]:
    """
    A labelled QA sheet: one cell per panel, each its own view of its own objects, in any pose,
    or a picture made elsewhere (an engine's screenshot) beside them.

    Each panel is a dict:

    - ``objects`` (required, unless ``image``): objects or names, drawn together and framed on
      their bounds;
    - ``image``, instead of ``objects``: a picture file (PNG, JPEG, ...) shown whole, fitted in the
      cell on the background, its values as stored; only ``label`` goes with it (default: the
      file's name);
    - ``view`` (default ``"front"``: a ``VIEWS`` name or ``"az<deg>el<deg>"``) and ``mode``
      (default ``"CLAY"``, from ``MODES``);
    - ``label``: the text on the cell's darkened top strip (default ``"<view> <mode>"``);
    - ``armature`` with ``pose``: bone rotations as ``skin.resolve_pose`` takes them (local Euler
      degrees or anatomical motions), or a name from ``skin.ROM_HUMANOID``; other bones go to rest;
    - ``shape_keys``: ``{name: value}`` on the panel's objects;
    - ``frame``: the scene frame;
    - ``wire`` (default False), ``attribute``, ``uv_map``, ``light`` and ``matcap``, as for ``multiview``;
    - ``part``: an ``agent.parts`` part's name: the panel is framed on that part's faces (a close-up);
    - ``bounds``, instead of ``part``: ``(centre, radius)`` (world space): the panel is framed on that sphere.

    Pose, shape keys and frame are applied for their panel only and put back exactly afterwards.

    :param columns: Cells per row; default about square.
    :param size: Pixels per cell side.
    :param title: A row of text above the cells.
    :param filepath: PNG path; default ``<bpy.app.tempdir>/agent_sheet_<n>.png``.
    :param aa: TOON panels' anti-aliasing, as ``view_pixels`` takes it.
    :return: {"filepath", "width", "height", "panels": [labels]}, panels in reading order.
    :raises ValueError: No panels, a panel without objects or image, or an unknown key, view, mode,
        object, bone, pose or shape key, or an image that is not a readable file (each names the
        panel).
    """
    if isinstance(panels, Mapping) or not isinstance(panels, Sequence):  # pyright: ignore[reportUnnecessaryIsInstance] (callers send any JSON)
        raise TypeError("panels must be a list of panel dicts")
    if not panels:
        raise ValueError("sheet needs at least one panel")
    cell_size = _check_size(size)
    per_row = _positive_int("columns", columns) if columns is not None else math.ceil(math.sqrt(len(panels)))
    toon = any(isinstance(panel, Mapping) and panel.get("mode") == "TOON" for panel in cast(Sequence[object], panels))
    cells, labels = _render_panels(panels, cell_size, None, _check_aa(aa, cell_size, toon))
    return _assemble(cells, min(per_row, len(cells)), cell_size, title, filepath, labels)


def _render_panels(panels: Sequence[Mapping[str, Any]], cell_size: int, framing: Sequence[bpy.types.Object] | None,
                   aa: int = 1) -> tuple[list[npt.NDArray[np.float32]], list[str]]:
    """Each panel rendered and labelled, top row first; ``framing``: frame all on these objects; ``aa``: TOON's
    anti-aliasing."""
    cells: list[npt.NDArray[np.float32]] = []
    labels: list[str] = []
    for index, panel in enumerate(panels):
        what = f"panel {index}"
        if not isinstance(panel, Mapping):  # pyright: ignore[reportUnnecessaryIsInstance] (callers send any JSON)
            raise TypeError(f"{what} must be a dict, not {type(panel).__name__}")
        unknown = [key for key in panel if key not in PANEL_KEYS]
        if unknown:
            raise ValueError(f"{what}: unknown key {unknown[0]!r}{suggest(str(unknown[0]), PANEL_KEYS)}; "
                             f"keys: {', '.join(PANEL_KEYS)}")
        if "image" in panel:
            label = _picture_label(panel, what)
            cells.append(_label_cell(_picture_cell(panel["image"], cell_size, what), label, cell_size))
            labels.append(label)
            continue
        if "objects" not in panel:
            raise ValueError(f"{what} has no objects")
        objs = _objects_of(panel["objects"], f"{what}: objects")
        view = _check_view(panel.get("view", "front"), what)
        mode = _check_name("mode", panel.get("mode", "CLAY"), MODES, what)
        label = str(panel.get("label", f"{view} {mode}"))
        if "part" in panel and "bounds" in panel:
            raise ValueError(f"{what}: give part or bounds to frame it on, not both")
        close_up = _part_bounds(objs, panel["part"]) if "part" in panel else \
            _sphere(panel["bounds"], what) if "bounds" in panel else None
        with _panel_state(panel, objs, what):
            pixels, _skipped = _render(objs, view, mode, size=cell_size, wire=bool(panel.get("wire", False)),
                                       attribute=panel.get("attribute"), uv_map=panel.get("uv_map"),
                                       framing=framing, light=panel.get("light"),
                                       matcap=panel.get("matcap", "CLAY"), bounds=close_up, aa=aa)
        cells.append(_label_cell(_opaque(pixels), label, cell_size))
        labels.append(label)
    return cells, labels


def _picture_label(panel: Mapping[str, Any], what: str) -> str:
    """An image panel's label (default its file's name); ValueError for a key that is not for it."""
    others = [key for key in panel if key not in ("image", "label")]
    if others:
        raise ValueError(f"{what}: {others[0]!r} does not go with an image (it shows the picture as it is); "
                         "an image panel takes only 'image' and 'label'")
    source = cast(object, panel["image"])
    if not isinstance(source, str) or not source:
        raise TypeError(f"{what}: image must be a picture's path, not {shown(source)}")
    return str(panel.get("label", os.path.basename(source)))


def _picture_cell(source: str, size: int, what: str) -> npt.NDArray[np.uint8]:
    """The picture at ``source`` fitted whole in a ``size`` cell (bilinear, centred) on the sheet's
    background, as a rendered cell is (uint8 RGBA, bottom row first)."""
    try:
        picture = _image_read(source, origin="TOP")
    except ValueError as ex:
        raise ValueError(f"{what}: image {source!r} cannot be read: {ex}") from ex
    height, width = picture.shape[:2]
    scale = size / max(height, width)
    rows_out, cols_out = max(1, round(height * scale)), max(1, round(width * scale))
    rows = np.clip((np.arange(rows_out) + 0.5) * height / rows_out - 0.5, 0.0, height - 1.0)
    cols = np.clip((np.arange(cols_out) + 0.5) * width / cols_out - 0.5, 0.0, width - 1.0)
    r0, c0 = np.floor(rows).astype(np.int64), np.floor(cols).astype(np.int64)
    r1, c1 = np.minimum(r0 + 1, height - 1), np.minimum(c0 + 1, width - 1)
    fr, fc = (rows - r0)[:, None, None], (cols - c0)[None, :, None]
    top = picture[r0][:, c0] * (1.0 - fc) + picture[r0][:, c1] * fc
    bottom = picture[r1][:, c0] * (1.0 - fc) + picture[r1][:, c1] * fc
    fitted = np.clip(top * (1.0 - fr) + bottom * fr, 0.0, 1.0)
    cell = np.empty((size, size, 4), dtype=np.uint8)
    cell[...] = np.round(np.asarray(_BACKGROUND) * 255.0).astype(np.uint8)
    row, col = (size - rows_out) // 2, (size - cols_out) // 2
    cell[row:row + rows_out, col:col + cols_out, :3] = np.round(fitted[..., :3] * 255.0).astype(np.uint8)
    return cell[::-1].copy()


@returns("filepath", "width", "height", "panels")
def poses(mesh_obj: bpy.types.Object | str | Sequence[bpy.types.Object | str], armature_obj: bpy.types.Object | str,
          poses: Mapping[str, Mapping[str, Any]] | None = None, *, views: Sequence[str] = ("front",),
          mode: str = "CLAY", size: int = 320, filepath: str | None = None,
          light: Sequence[float] | None = None) -> dict[str, Any]:
    """
    A sheet of the skinned mesh in each pose: one row per pose, one column per view (with one
    view, up to five poses a row). Labels read ``"<pose> <view>"``.

    :param mesh_obj: The skinned mesh, or several objects (body, clothes) drawn together.
    :param poses: ``{name: {bone: rotation}}`` as ``skin.check_deformation`` takes them; None for
        ``ROM_HUMANOID``.
    :param light: For ``mode="TOON"``: the direction toward the light, as ``view_pixels`` takes it.
    :return: As ``sheet``.
    :raises ValueError: For bones the armature lacks (``ROM_HUMANOID`` needs the UE5 humanoid bones).
    """
    objects = _objects_of(mesh_obj, "mesh_obj")
    rig = _objects_of(armature_obj, "armature_obj")[0]
    views = resolve_views(views)
    chosen = ROM_HUMANOID if poses is None else poses
    if not chosen:
        raise ValueError("poses is empty")
    panels = [{"objects": objects, "armature": rig, "pose": rotations, "view": view, "mode": mode,
               "label": f"{name} {view}", "light": light} for name, rotations in chosen.items() for view in views]
    if not panels:
        raise ValueError("views is empty")
    columns = len(views) if len(views) > 1 else min(5, len(panels))
    return sheet(panels, columns=columns, size=size, title=f"Poses: {rig.name}", filepath=filepath)


@returns("filepath", "width", "height", "panels", "omitted")
def expressions(obj: bpy.types.Object | str, shapes: Sequence[str] | Mapping[str, float] | None = None, *,
                view: str = "front", size: int = 256, filepath: str | None = None, mode: str = "CLAY",
                light: Sequence[float] | None = None) -> dict[str, Any]:
    """
    A sheet of facial expressions: one cell per shape key, set alone (every other key at 0).

    :param shapes: Names (each at 1.0), ``{name: value}``, or None for every key but the basis
        (at most 24; the rest are listed in ``omitted``).
    :param mode: From ``MODES``; TOON shows the expressions in the toon look.
    :param light: For TOON: the direction toward the light, as ``view_pixels`` takes it.
    :return: As ``sheet``, plus ``omitted``: the keys left out. Labels are the key's name, with
        its value when that is not 1.
    :raises ValueError: The object has no shape keys, or an unknown key name.
    """
    target = _objects_of(obj, "obj")[0]
    key = getattr(target.data, "shape_keys", None)
    if not isinstance(key, bpy.types.Key) or len(key.key_blocks) < 2:
        raise ValueError(f"{target.name!r} has no shape keys besides the basis")
    basis = key.reference_key.name
    names = [block.name for block in key.key_blocks if block.name != basis]
    omitted: list[str] = []
    if shapes is None:
        chosen = {name: 1.0 for name in names[:_MAX_EXPRESSIONS]}
        omitted = names[_MAX_EXPRESSIONS:]
    elif isinstance(shapes, Mapping):
        chosen = {str(name): float(value) for name, value in shapes.items()}
    elif isinstance(shapes, str):
        raise TypeError("shapes must be a list of names or {name: value}, not one string")
    else:
        chosen = dict.fromkeys((str(name) for name in shapes), 1.0)
    for name in chosen:
        if name not in names:
            raise ValueError(f"{target.name!r} has no shape key {name!r}{suggest(name, names)}")
    if not chosen:
        raise ValueError("shapes is empty")
    panels = [{"objects": [target], "view": view, "mode": mode, "light": light,
               "label": name if value == 1.0 else f"{name} {value:g}",
               "shape_keys": {**dict.fromkeys(names, 0.0), name: value}} for name, value in chosen.items()]
    info = dict(sheet(panels, columns=min(6, len(panels)), size=size, title=f"Expressions: {target.name}",
                      filepath=filepath))
    info["omitted"] = omitted
    return info


@returns("filepath", "width", "height", "panels")
def compare(before: bpy.types.Object | str | Sequence[bpy.types.Object | str],
            after: bpy.types.Object | str | Sequence[bpy.types.Object | str], *,
            views: Sequence[str] = ("front", "right"), mode: str = "CLAY", labels: tuple[str, str] = ("before", "after"),
            size: int = 384, filepath: str | None = None) -> dict[str, Any]:
    """
    Before and after, framed together so that sizes compare: the first row is ``before`` in each
    view, the second ``after``. Labels read ``"<label> <view>"``.

    :param before: Objects (or names) drawn in the first row.
    :param after: Objects drawn in the second row.
    :return: As ``sheet``.
    """
    first = _objects_of(before, "before")
    second = _objects_of(after, "after")
    if len(cast("Sequence[object]", labels)) != 2:
        raise ValueError(f"labels must be two strings, not {labels!r}")
    views = resolve_views(views)
    if not views:
        raise ValueError("views is empty")
    cell_size = _check_size(size)
    panels = [{"objects": objects, "view": view, "mode": mode, "label": f"{label} {view}"}
              for objects, label in ((first, labels[0]), (second, labels[1])) for view in views]
    cells, names = _render_panels(panels, cell_size, [*first, *second])
    return _assemble(cells, len(views), cell_size, None, filepath, names)


# --- Diagnostic passes ---------------------------------------------------------------------------


def _opaque(pixels: np.ndarray) -> np.ndarray:
    """A rendered cell with every pixel opaque: on a sheet, SILHOUETTE's clear black shows as black."""
    out = np.array(pixels, dtype=np.uint8, copy=True)
    out[..., 3] = 255
    return out


def _filled(shape: tuple[int, ...]) -> npt.NDArray[np.uint8]:
    out = np.empty((*shape, 4), dtype=np.uint8)
    out[...] = [round(c * 255) for c in _BACKGROUND]
    return out


def _shade_silhouette(buffer: GBuffer) -> npt.NDArray[np.uint8]:
    """White and opaque where anything is drawn, black and clear elsewhere."""
    out = np.zeros((*buffer.tri.shape, 4), dtype=np.uint8)
    out[buffer.tri >= 0] = 255
    return out


def _shade_wireframe(buffer: GBuffer) -> tuple[npt.NDArray[np.uint8], float]:
    """
    The edges of the faces drawn, on the background: a pixel is on an edge where its neighbour
    to the right or below shows another face (of any object) or nothing. Only what is in front is
    drawn, so hidden edges are not; a face's own triangulation is not an edge. Also the covered
    pixels a visible face (inf when nothing is drawn): under a few, the lines run together.
    """
    key = np.full(buffer.tri.shape, -1, dtype=np.int64)
    for index, tables in enumerate(buffer.meshes):
        mask = buffer.mask(index)
        if mask.any():
            key[mask] = (index << 32) | tables.tri_faces[buffer.tri[mask]].astype(np.int64)
    drawn = key >= 0
    edge = np.zeros(key.shape, dtype=np.bool_)
    across = key[:, 1:] != key[:, :-1]
    edge[:, :-1] |= across & drawn[:, :-1]
    edge[:, 1:] |= across & drawn[:, 1:] & ~drawn[:, :-1]  # a face's left side, with nothing left of it
    down = key[1:] != key[:-1]
    edge[:-1] |= down & drawn[:-1]
    edge[1:] |= down & drawn[1:] & ~drawn[:-1]
    out = _filled(key.shape)
    out[edge] = _EDGE_COLOR
    faces = int(np.unique(key[drawn]).size)
    return out, int(drawn.sum()) / faces if faces else math.inf


def _matcap_rgb(normals: npt.NDArray[np.float64], matcap: str) -> npt.NDArray[np.float64]:
    """The sphere picture ``matcap`` at view-space unit normals (x right, y up, z toward the camera), 0..1."""
    lit = normals @ _MATCAP_LIGHT
    if matcap == "CLAY":
        rim = (1.0 - np.clip(normals[:, 2], 0.0, 1.0)) ** 3
        shade = 0.22 + 0.78 * np.clip(lit, 0.0, 1.0)
        rgb = np.array((0.78, 0.60, 0.48))[None, :] * shade[:, None] + 0.18 * rim[:, None]
    elif matcap == "SOFT_GREY":
        wrap = np.clip((lit + 0.6) / 1.6, 0.0, 1.0)
        rgb = np.repeat((0.12 + 0.7 * wrap)[:, None], 3, axis=1)
    else:  # METAL: a bright sky over a dark ground, reflected, and a tight highlight
        reflected = 2.0 * normals[:, 2:3] * normals - np.array((0.0, 0.0, 1.0))
        up = reflected[:, 1]
        environment = np.where(up > 0.0, 0.55 + 0.4 * up, 0.08 + 0.12 * (1.0 + up))
        highlight = np.clip(reflected @ _MATCAP_LIGHT, 0.0, 1.0) ** 60
        rgb = environment[:, None] * np.array((0.78, 0.80, 0.86))[None, :] + highlight[:, None]
    return np.clip(rgb, 0.0, 1.0)


def _shade_matcap(buffer: GBuffer, matcap: str) -> npt.NDArray[np.uint8]:
    """Each pixel's normal (custom normals included), turned into view space, looked up on ``matcap``."""
    normals = np.full((*buffer.tri.shape, 3), np.nan)
    to_view = np.array(buffer.view_matrix.to_3x3(), dtype=np.float64)
    for index, tables in enumerate(buffer.meshes):
        mask = buffer.mask(index)
        if not mask.any():
            continue
        try:
            to_world = np.linalg.inv(tables.matrix_world[:3, :3]).T  # normals turn by the inverse transpose
        except np.linalg.LinAlgError:
            continue  # a scale of 0 flattens it: no normal to show
        normals[mask] = buffer.corner_values(index, tables.corner_normals, (to_view @ to_world).T)[mask]
    shown_at = np.isfinite(normals).all(axis=2)
    found = normals[shown_at]
    found /= np.maximum(np.linalg.norm(found, axis=1, keepdims=True), 1e-12)
    found[found[:, 2] < 0.0] *= -1.0  # a back face shows its other side
    out = _filled(buffer.tri.shape)
    out[shown_at, :3] = np.round(_matcap_rgb(found, matcap) * 255.0).astype(np.uint8)
    return out


def _parts_module() -> Any:
    """``agent.parts``, loaded when first needed: it imports modules that import this one."""
    return importlib.import_module(".parts", __package__)


def _part_numbers(objs: Sequence[bpy.types.Object]) -> tuple[dict[str, int], list[dict[int, int]], list[str]]:
    """
    The legend (each part name's number, from 1, in the order of the objects and then of their
    part ids; a name on several objects has one number), each object's part id -> number, and
    a note on each object drawn without parts. Only the part tables are read, so an object in
    Edit mode, or whose faces carry ids its table does not name, still draws: ``_shade_parts``
    draws those faces in the unassigned colour and reports them.
    """
    parts = _parts_module()
    legend: dict[str, int] = {}
    numbers: list[dict[int, int]] = []
    notes: list[str] = []
    for obj in objs:
        table: dict[int, str] = {}
        if obj.type == 'MESH':
            try:
                table = parts.names(obj)
            except (TypeError, ValueError) as error:  # a hand-edited table: the sheet still draws, and says so
                notes.append(f"{obj.name}: its part table cannot be read ({error}): drawn in the unassigned colour")
                numbers.append({})
                continue
        if not table:
            notes.append(f"{obj.name} has no parts: drawn in the unassigned colour")
        numbers.append({pid: legend.setdefault(name, len(legend) + 1) for pid, name in table.items()})
    return legend, numbers, notes


def _carried_names(objs: Sequence[bpy.types.Object]) -> set[str]:
    """The part names some face of the objects carries, as drawn (their evaluated meshes)."""
    parts = _parts_module()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    found: set[str] = set()
    for obj in objs:
        if obj.type != 'MESH':
            continue
        try:
            table: dict[int, str] = parts.names(obj)
        except (TypeError, ValueError):  # _part_numbers notes it
            continue
        if not table:
            continue
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        if mesh is None:
            continue
        try:
            attribute = cast(object, mesh.attributes.get(parts.PART_ATTRIBUTE))
            if isinstance(attribute, bpy.types.IntAttribute) and attribute.domain == 'FACE':
                ids = np.zeros(len(mesh.polygons), dtype=np.int32)
                attribute.data.foreach_get("value", ids)
                found.update(table[pid] for pid in np.unique(ids).tolist() if pid in table)
        finally:
            evaluated.to_mesh_clear()
    return found


def _largest_region(mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    """The largest 4-connected region of ``mask``: each pixel takes the least index around it, jumping on, until still."""
    height, width = mask.shape
    outside = height * width
    label = np.where(mask, np.arange(outside, dtype=np.int64).reshape(height, width), outside)
    while True:
        least = label.copy()
        least[:, 1:] = np.minimum(least[:, 1:], np.where(mask[:, 1:], label[:, :-1], outside))
        least[:, :-1] = np.minimum(least[:, :-1], np.where(mask[:, :-1], label[:, 1:], outside))
        least[1:] = np.minimum(least[1:], np.where(mask[1:], label[:-1], outside))
        least[:-1] = np.minimum(least[:-1], np.where(mask[:-1], label[1:], outside))
        flat = least.ravel()
        inside = flat < outside
        flat[inside] = flat[flat[inside]]  # a label's own label is no larger: jump to it
        if np.array_equal(least, label):
            break
        label = least
    sizes = np.bincount(label[mask])
    return mask & (label == int(np.argmax(sizes)))


def _deepest(region: npt.NDArray[np.bool_]) -> tuple[int, int]:
    """The (row, column) of ``region`` furthest in from its edge (the last left as it is worn away), nearest its middle."""
    core = region
    while True:
        worn = core.copy()
        worn[1:] &= core[:-1]
        worn[:-1] &= core[1:]
        worn[:, 1:] &= core[:, :-1]
        worn[:, :-1] &= core[:, 1:]
        worn[[0, -1], :] = False
        worn[:, [0, -1]] = False
        if not worn.any():
            break
        core = worn
    rows, cols = np.nonzero(core)
    nearest = int(np.argmin((rows - rows.mean()) ** 2 + (cols - cols.mean()) ** 2))
    return int(rows[nearest]), int(cols[nearest])


def _tag_spot(mask: npt.NDArray[np.bool_]) -> tuple[int, int]:
    """
    Where a part's number goes: the (row, column) ``_deepest`` gives in ``_largest_region`` of
    ``mask`` (which must hold a pixel), both found within the mask's bounds, not the whole frame.
    """
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    top, left = int(rows[0]), int(cols[0])
    row, col = _deepest(_largest_region(mask[top:int(rows[-1]) + 1, left:int(cols[-1]) + 1]))
    return row + top, col + left


def _tag(cell: npt.NDArray[np.float32], label: str, row: int, col: int, size_px: int) -> npt.NDArray[np.float32]:
    """``cell`` (top row first) with ``label`` in white on a dark shadow, centred on (row, col)."""
    scratch = np.zeros((math.ceil(size_px * 1.6), size_px * len(label) + 8, 4), dtype=np.float32)
    drawn = _image_text(scratch, label, (2, 0), origin="TOP", size_px=size_px, color=(1.0, 1.0, 1.0, 1.0))
    rows, cols = np.nonzero(drawn[..., 3] > 0.0)
    if not len(rows):
        return cell
    x = col - (int(cols.max()) - int(cols.min()) + 1) // 2 - (int(cols.min()) - 2)
    y = row - (int(rows.max()) - int(rows.min()) + 1) // 2 - int(rows.min())
    cell = _image_text(cell, label, (x + 1, y + 1), origin="TOP", size_px=size_px, color=(0.0, 0.0, 0.0, 0.9))
    return _image_text(cell, label, (x, y), origin="TOP", size_px=size_px, color=(1.0, 1.0, 1.0, 1.0))


def _shade_parts(buffer: GBuffer, numbers: Sequence[Mapping[int, int]], size: int,
                 unnamed: dict[str, set[int]] | None = None) -> npt.NDArray[np.uint8]:
    """
    Each part's colour by its legend number, the unassigned colour for no part (or an id the
    object's table does not name: added to ``unnamed`` under the object's name), and each number
    on its part.
    """
    attribute = _parts_module().PART_ATTRIBUTE
    number = np.full(buffer.tri.shape, -1, dtype=np.int64)
    for index, lookup in enumerate(numbers):
        mask = buffer.mask(index)
        values = buffer.attribute(index, attribute) if lookup else None
        if values is None:
            number[mask] = 0
            continue
        ids = np.nan_to_num(values[mask], nan=0.0).astype(np.int64)
        keys = np.array(sorted(lookup), dtype=np.int64)
        place = np.clip(np.searchsorted(keys, ids), 0, len(keys) - 1)
        known = keys[place] == ids
        number[mask] = np.where(known, np.array([lookup[int(k)] for k in keys], dtype=np.int64)[place], 0)
        stray = np.unique(ids[~known & (ids != 0)])
        if unnamed is not None and stray.size:
            unnamed.setdefault(buffer.names[index], set()).update(int(pid) for pid in stray)
    most = int(number.max(initial=0))
    colours = np.array([UNASSIGNED_COLOR] + [PART_PALETTE[(n - 1) % len(PART_PALETTE)] for n in range(1, most + 1)])
    out = _filled(number.shape)
    drawn = number >= 0
    out[drawn, :3] = np.round(colours[number[drawn]] * 255.0).astype(np.uint8)
    top = number[::-1]
    cell = out[::-1].astype(np.float32) / 255.0
    size_px = max(9, round(size / 16))
    for each in range(1, most + 1):
        if (top == each).any():
            row, col = _tag_spot(top == each)
            cell = _tag(cell, str(each), row, col, size_px)
    return np.round(np.clip(cell, 0.0, 1.0) * 255.0).astype(np.uint8)[::-1].copy()


def _sphere(value: object, what: str) -> tuple[Vector, float]:
    """A panel's ``bounds``, checked."""
    try:
        centre, radius = cast("tuple[Sequence[float], float]", value)
        x, y, z = (float(v) for v in centre)
        size = float(radius)
    except (TypeError, ValueError):
        raise TypeError(f"{what}: bounds must be ((x, y, z), radius), not {shown(value)}") from None
    except OverflowError:  # an int too large to be a float
        raise ValueError(f"{what}: bounds must be finite with a radius above 0, not {shown(value)}") from None
    if not all(finite(v) for v in (x, y, z, size)) or size <= 0.0:
        raise ValueError(f"{what}: bounds must be finite with a radius above 0, not {shown(value)}")
    return Vector((x, y, z)), size


def _part_bounds(objs: Sequence[bpy.types.Object], part: object) -> tuple[Vector, float]:
    """The sphere round the evaluated faces of the part named ``part`` on any of the objects."""
    if not isinstance(part, str):
        raise TypeError(f"part must be a part's name, not {shown(part)}")
    if not part:
        raise ValueError("part must be a part's name, not an empty string")
    parts = _parts_module()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    points: list[npt.NDArray[np.float64]] = []
    known: set[str] = set()
    for obj in objs:
        if obj.type != 'MESH' or not parts.has_parts(obj):
            continue
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        if mesh is None:
            continue
        try:
            names = cast("list[str | None]", parts.labels(obj, mesh=mesh, strict=False))
            known.update(name for name in names if name)
            chosen = np.array([name == part for name in names], dtype=np.bool_)
            if not chosen.any():
                continue
            totals = np.zeros(len(mesh.polygons), dtype=np.int64)
            mesh.polygons.foreach_get("loop_total", totals)
            corner_verts = np.zeros(len(mesh.loops), dtype=np.int64)
            mesh.loops.foreach_get("vertex_index", corner_verts)
            co = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
            mesh.vertices.foreach_get("co", co)
            verts = np.unique(corner_verts[np.repeat(chosen, totals)])
            world = np.array(evaluated.matrix_world, dtype=np.float64)
            points.append(co.reshape(-1, 3)[verts] @ world[:3, :3].T + world[:3, 3])
        finally:
            evaluated.to_mesh_clear()
    if not points:
        raise ValueError(f"part {part!r}: no object drawn has it{suggest(part, sorted(known))}; parts: "
                         f"{', '.join(sorted(known)) or 'none'}")
    every = np.concatenate(points)
    low, high = Vector(every.min(axis=0).tolist()), Vector(every.max(axis=0).tolist())
    return (low + high) * 0.5, max((high - low).length * 0.5, 1e-6)


@returns("filepath", "width", "height", "views", "passes", "legend", "notes")
def diagnostic_sheet(objects: bpy.types.Object | str | Sequence[bpy.types.Object | str], *,
                     views: str | Sequence[str] = "TURNTABLE_8", passes: Sequence[str] = DIAGNOSTIC_PASSES,
                     size: int = 256, part: str | None = None, matcap: str = "CLAY",
                     filepath: str | None = None, aa: int = 1) -> dict[str, Any]:
    """
    The sheet a critic reads: one row per pass, one column per view, each cell labelled
    ``"<view> <pass>"``, with the PARTS legend above when PARTS is drawn. The scene is not changed.

    :param objects: Objects (or names) drawn together.
    :param views: Views and turntable presets, or one preset (default 8 round the objects, 10
        degrees up).
    :param passes: Modes, a row each (:data:`DIAGNOSTIC_PASSES` by default; any of ``MODES`` but
        ATTRIBUTE, which needs an attribute: draw that with ``multiview``).
    :param size: Pixels per cell side.
    :param part: A part's name: every cell is framed on that part's faces (a close-up).
    :param matcap: The MATCAP picture: one of :data:`MATCAPS`.
    :param filepath: PNG path; default ``<bpy.app.tempdir>/agent_sheet_<n>.png``.
    :param aa: A TOON pass's anti-aliasing, as ``view_pixels`` takes it.
    :return: ``filepath``, ``width``, ``height``, ``views`` and ``passes`` (as drawn, presets
        expanded), ``legend`` ({number: part name}, the numbers PARTS tags its parts with; a part
        no face carries is left out) and
        ``notes``: what a row could not show as asked. With PARTS, the objects drawn without
        parts and faces whose part ids their table does not name (both in the unassigned
        colour); with UV_CHECKER, the objects without a UV map (drawn in CLAY); with WIREFRAME,
        the views too dense to read.
    :raises ValueError: For an unknown view, pass, matcap or part (naming it).
    """
    objs = _resolve(_objects_of(objects, "objects"))
    names = resolve_views(views)
    if not names:
        raise ValueError("views is empty")
    given = cast(object, passes)  # callers send any JSON
    if isinstance(given, str) or not isinstance(given, (list, tuple)):
        raise TypeError(f"passes must be a list of modes (such as ['CLAY']), not {shown(given)}")
    rows = [_check_name("mode", item, MODES, "passes") for item in cast(Sequence[object], given)]
    if not rows:
        raise ValueError("passes is empty")
    if "ATTRIBUTE" in rows:
        raise ValueError("passes: ATTRIBUTE needs an attribute to draw; draw it with multiview(attribute=...)")
    cell = _check_size(size)
    factor = _check_aa(aa, cell, "TOON" in rows)
    look = _check_name("matcap", matcap, MATCAPS, "matcap")
    framed = None if part is None else _part_bounds(objs, part)
    drawn_parts = "PARTS" in rows
    legend, _numbers, part_notes = _part_numbers(objs) if drawn_parts else ({}, [], [])
    if legend:  # a part no face carries keeps its number (the colours stay) but is not listed
        carried = _carried_names(objs)
        legend = {name: n for name, n in legend.items() if name in carried}
    gathered, tables = _SheetNotes(), _Tables()
    cells: list[npt.NDArray[np.float32]] = []
    labels: list[str] = []
    for mode in rows:
        for view in names:
            pixels, _skipped = _render(objs, view, mode, size=cell, wire=False, attribute=None, uv_map=None,
                                       matcap=look, bounds=framed, notes=gathered, aa=factor, tables=tables)
            label = f"{view} {mode}"
            cells.append(_label_cell(_opaque(pixels), label, cell))
            labels.append(label)
    title = "parts: " + "   ".join(f"{n} {name}" for name, n in legend.items()) if drawn_parts and legend else None
    written = _assemble(cells, len(names), cell, title, filepath, labels)
    notes = part_notes + gathered.lines()
    return {"filepath": written["filepath"], "width": written["width"], "height": written["height"], "views": names,
            "passes": rows, "legend": {n: name for name, n in legend.items()}, "notes": notes}


#: The panels the critic's encoders read, unless asked for others.
ENCODER_PASSES: tuple[str, ...] = ("CLAY", "SILHOUETTE")


@returns("folder", "listing", "panels", "views", "passes", "notes")
def panels(objects: bpy.types.Object | str | Sequence[bpy.types.Object | str], *,
           views: str | Sequence[str] = "TURNTABLE_8", passes: Sequence[str] = ENCODER_PASSES, size: int = 256,
           folder: str) -> dict[str, Any]:
    """
    One PNG per pass and view for the critic's encoders: ``<view>_<pass>.png`` in ``folder``,
    unlabelled, the background clear, and ``panels.json`` listing them
    (``{"panels": [{"path", "view", "pass"}]}``, paths relative to ``folder``), passes outer and
    views inner as ``diagnostic_sheet`` lays them out. The scene is not changed.

    :param objects: Objects (or names) drawn together.
    :param views: Views and turntable presets, or one preset (default 8 round the objects); a view
        named twice is drawn once.
    :param passes: Modes, as ``diagnostic_sheet`` takes them (default CLAY and SILHOUETTE).
    :param size: Pixels per panel side.
    :param folder: Where to write (made when missing; panels of the same name are replaced).
    :return: ``folder``, ``listing`` (``panels.json``), ``panels`` (each ``path``, absolute,
        ``view`` and ``pass``), ``views`` and ``passes`` (as drawn, presets expanded) and ``notes``:
        what a pass could not show as asked.
    :raises TypeError: For ``passes`` that is not a list, or ``folder`` that is not a path.
    :raises ValueError: For an unknown view or pass, ATTRIBUTE, no views or passes, or a size out
        of range.
    """
    objs = _resolve(_objects_of(objects, "objects"))
    names = list(dict.fromkeys(resolve_views(views)))
    if not names:
        raise ValueError("views is empty")
    given = cast(object, passes)  # callers send any JSON
    if isinstance(given, str) or not isinstance(given, (list, tuple)):
        raise TypeError(f"passes must be a list of modes (such as ['CLAY']), not {shown(given)}")
    rows = [_check_name("mode", item, MODES, "passes") for item in cast(Sequence[object], given)]
    if not rows:
        raise ValueError("passes is empty")
    if "ATTRIBUTE" in rows:
        raise ValueError("passes: ATTRIBUTE needs an attribute to draw; draw it with multiview(attribute=...)")
    if not isinstance(cast(object, folder), str) or not folder:
        raise TypeError(f"folder must be a path, not {shown(cast(object, folder))}")
    cell = _check_size(size)
    target = os.path.abspath(folder)
    os.makedirs(target, exist_ok=True)
    gathered, tables = _SheetNotes(), _Tables()
    listed: list[dict[str, str]] = []
    for mode in rows:
        for view in names:
            pixels, _skipped = _render(objs, view, mode, size=cell, wire=False, attribute=None, uv_map=None,
                                       notes=gathered, tables=tables)
            name = f"{re.sub(r'[^A-Za-z0-9_-]', '_', view)}_{mode}.png"
            _ = _image_write(os.path.join(target, name), pixels.astype(np.float32) / 255.0, origin="BOTTOM")
            listed.append({"path": name, "view": view, "pass": mode})
    listing = os.path.join(target, "panels.json")
    with open(listing, "w", encoding="utf-8") as stream:
        json.dump({"panels": listed}, stream, indent=1)
    return {"folder": target, "listing": listing,
            "panels": [{**panel, "path": os.path.join(target, panel["path"])} for panel in listed],
            "views": names, "passes": rows, "notes": gathered.lines()}
