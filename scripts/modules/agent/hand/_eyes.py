# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Where ``agent.hand`` looks from: views that are kept under a name, so that a pixel of a picture still
means the same place when something is done there. Pixels are (x, y) from the picture's top left.
"""

from __future__ import annotations

__all__ = ("Held", "beside", "direct", "forget", "framed", "free", "held", "hold", "inner", "names", "own_faces", "place_at",
           "scene_bounds", "things", "through", "visible")

import itertools
import re
from collections import OrderedDict
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._eye import View, _camera_view, find_view  # pyright: ignore[reportPrivateUsage]
from .._numbers import finite, shown
from ..schema import suggest
from ..snapshot import SKIP_ATTRIBUTE

Floats = npt.NDArray[np.float64]

_MOST = 200  # views remembered
_SURFACES = frozenset({"MESH", "CURVE", "SURFACE", "META", "FONT", "CURVES", "POINTCLOUD"})
_MARGIN = 1.05  # as agent.snapshot frames a sphere, so a toon picture of it lies pixel on pixel


@dataclass(eq=False)
class Held:
    """A view that is kept."""

    name: str
    view: View
    #: Just these objects show (``session_uid``); None for all that is visible.
    only: frozenset[int] | None
    #: What it looks at: new things are made at this depth where the picture is empty.
    focus: Floats
    #: The sphere framed, for views without perspective: (centre, radius).
    sphere: tuple[Floats, float] | None = None
    #: How it was drawn last: what a picture after ``do`` is drawn like.
    drawn: dict[str, Any] = field(default_factory=dict[str, Any])
    #: Names it was asked to show and to leave out ("Hair*" for all that begin so): what is made later is shown by them too.
    asked: tuple[str, ...] = ()
    without: tuple[str, ...] = ()

    @property
    def focus_depth(self) -> float:
        return float(self.view.project(self.focus[None])[1][0])


_held: OrderedDict[str, Held] = OrderedDict()
_count = itertools.count(1)


def hold(view: View, only: Collection[int] | None, focus: Floats, sphere: tuple[Floats, float] | None = None) -> Held:
    """Keep a view under a new name."""
    kept = Held(f"v{next(_count)}", view, None if only is None else frozenset(only), np.asarray(focus, dtype=np.float64), sphere)
    _held[kept.name] = kept
    while len(_held) > _MOST:
        _ = _held.popitem(last=False)
    return kept


def held(name: str | None) -> Held:
    """The view kept as ``name``; the latest for None."""
    if name is None:
        if not _held:
            raise ValueError("there is no picture yet to point at: call look first")
        return next(reversed(_held.values()))
    if not isinstance(cast(object, name), str):
        raise TypeError(f"view must be a view's name (such as 'v1'), not {shown(name)}")
    found = _held.get(name)
    if found is None:
        raise ValueError(f"there is no view {name!r} (any more){suggest(name, _held)}: call look for a new picture")
    _held.move_to_end(name)
    found.only = _shown_by(found)
    return found


def _called(name: str, pattern: str) -> bool:
    """Whether a name is one with a ``*`` for any characters."""
    return re.fullmatch(".*".join(map(re.escape, pattern.split("*"))), name) is not None


def _shown_by(kept: Held) -> frozenset[int] | None:
    """What a view shows of the scene as it is now."""
    if not kept.without and not any("*" in name for name in kept.asked):
        return kept.only
    seen = {obj.name: obj.session_uid for obj in visible()}
    only = set(seen.values()) if not kept.asked or kept.only is None else kept.only | {
        uid for name, uid in seen.items() if any(_called(name, pattern) for pattern in kept.asked)}
    return frozenset(only - {uid for name, uid in seen.items() if any(_called(name, pattern) for pattern in kept.without)})


def things(value: object, arg: str) -> list[bpy.types.Object]:
    """The objects that names mean: each its own, or with a ``*`` all that are called so ("Hair*")."""
    names = [value] if isinstance(value, (str, bpy.types.Object)) else value
    if not isinstance(names, (list, tuple)) or not names:
        raise TypeError(f"{arg} must be an object's name, or several, not {shown(value)}")
    out: dict[int, bpy.types.Object] = {}
    for name in cast("Iterable[object]", names):
        if isinstance(name, bpy.types.Object):
            found = [name]
        elif not isinstance(name, str):
            raise TypeError(f"{arg} must be an object's name, not {shown(name)}")
        elif "*" in name:
            found = [obj for obj in visible() if _called(obj.name, name)]
        else:
            found = [obj for obj in (bpy.data.objects.get(name),) if obj is not None]
        if not found:
            raise ValueError(f"{arg}: there is no object {name!r}{suggest(str(name).replace('*', ''), bpy.data.objects.keys())}")
        out.update((obj.session_uid, obj) for obj in found)
    return list(out.values())


def names() -> tuple[str, ...]:
    """The views there are, the latest last."""
    return tuple(_held)


def forget() -> None:
    """Drop every view."""
    _held.clear()


def visible() -> list[bpy.types.Object]:
    """What shows in the scene. (An object just deleted leaves a gap in the list until the scene is evaluated.)"""
    listed = cast("Iterable[bpy.types.Object | None]", bpy.context.view_layer.objects)
    return [obj for obj in listed if obj is not None and obj.visible_get()]


# -- Making views ---------------------------------------------------------------------------------


def own_faces(mesh: bpy.types.Mesh, triangles: npt.NDArray[Any]) -> npt.NDArray[np.bool_]:
    """Which triangles of an object as it shows are its own, by their vertices: a toon outline is a copy of its surface round it, turned
    inside out, with the same UVs. Paint, light and what grows on a form have to do with the form alone."""
    extra = cast(Any, mesh.attributes.get(SKIP_ATTRIBUTE))
    if extra is None or extra.domain != 'POINT':
        return np.ones(len(triangles), dtype=np.bool_)
    left = np.empty(len(mesh.vertices), dtype=np.bool_)
    extra.data.foreach_get("value", left)
    return ~left[triangles].any(axis=1)


def scene_bounds(objects: Iterable[bpy.types.Object]) -> tuple[Floats, Floats] | None:
    """The world corners of the box round objects as they show; None when there is nothing."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    corners: list[Floats] = []
    for obj in objects:
        if obj.type not in _SURFACES:
            continue
        evaluated = obj.evaluated_get(depsgraph)
        matrix = np.array(cast(Any, evaluated.matrix_world), dtype=np.float64)
        box = np.array([corner[:] for corner in evaluated.bound_box], dtype=np.float64)
        if np.ptp(box, axis=0).max() <= 0.0 and evaluated.type != 'MESH':
            continue
        corners.append(box @ matrix[:3, :3].T + matrix[:3, 3])
    if not corners:
        return None
    every = np.concatenate(corners)
    return every.min(axis=0), every.max(axis=0)


def direct(towards: Floats, centre: Floats, radius: float, size: int, *, reach: float) -> View:
    """A view without perspective of a sphere, seen from the side ``towards`` points to, that shows what is
    up to ``reach`` before and behind its centre."""
    back = towards / np.linalg.norm(towards)
    if abs(back[0]) <= 1e-9 and abs(back[1]) <= 1e-9:
        up = np.array((0.0, 1.0 if back[2] > 0.0 else -1.0, 0.0))
    else:
        up = np.array((0.0, 0.0, 1.0))
    right = np.cross(up, back)
    right /= np.linalg.norm(right)
    placed = np.eye(4)
    placed[:3, 0], placed[:3, 1], placed[:3, 2] = right, np.cross(back, right), back
    away = max(reach, 2.0 * radius) * 1.01
    placed[:3, 3] = centre + back * away
    clip = np.diag([1.0 / (radius * _MARGIN), 1.0 / (radius * _MARGIN), -1.0 / away, 1.0])
    clip[2, 3] = -1.0  # near 0, far 2 * away
    return View("OWN", np.linalg.inv(placed), clip, size, size, perspective=False)


def free(eye: Floats, target: Floats, lens: float, width: int, height: int) -> View:
    """A view with perspective from ``eye`` to ``target``, through a lens in millimetres on a 36 mm sensor."""
    back = eye - target
    away = float(np.linalg.norm(back))
    if away <= 0.0:
        raise ValueError("stand and toward are the same place: there is no way to look")
    back = back / away
    up = np.array((0.0, 0.0, 1.0)) if abs(back[2]) < 0.999 else np.array((0.0, 1.0, 0.0))
    right = np.cross(up, back)
    right /= np.linalg.norm(right)
    placed = np.eye(4)
    placed[:3, 0], placed[:3, 1], placed[:3, 2], placed[:3, 3] = right, np.cross(back, right), back, eye
    near, far = max(away * 1e-3, 1e-3), max(away * 200.0, 1e5)  # who looks at a face close by sees the mountains behind it
    half = 18.0 / lens
    clip = np.zeros((4, 4))
    clip[0, 0], clip[1, 1] = 1.0 / half, width / (half * height)
    clip[2, 2], clip[2, 3], clip[3, 2] = -(far + near) / (far - near), -2.0 * far * near / (far - near), -1.0
    return View("OWN", np.linalg.inv(placed), clip, width, height, perspective=True, lens=lens)


def through(what: str, size: int) -> View:
    """The scene's camera (CAMERA), or what the person at Blender sees (PERSON)."""
    if what == "PERSON":
        return find_view(size)
    scene = bpy.context.scene
    assert scene is not None
    if scene.camera is None:
        raise ValueError("view 'camera': the scene has no camera; give stand and toward to look from a place, or take one "
                         "with agent.shots")
    return _camera_view(scene.camera, size, None)


def inner(view: View, box: tuple[float, float, float, float], size: int) -> View:
    """A part of a view, larger: ``box`` is its left, top, right and bottom pixels."""
    left, top, right, bottom = box
    wide, tall = (right - left) / view.width, (bottom - top) / view.height
    middle_x, middle_y = (left + right) / view.width - 1.0, 1.0 - (top + bottom) / view.height
    crop = np.eye(4)
    crop[0, 0], crop[0, 3], crop[1, 1], crop[1, 3] = 1.0 / wide, -middle_x / wide, 1.0 / tall, -middle_y / tall
    ratio = (right - left) / (bottom - top)
    width, height = (size, max(64, round(size / ratio))) if ratio >= 1.0 else (max(64, round(size * ratio)), size)
    return View(view.origin, view.world_to_view, crop @ view.to_clip, width, height, view.perspective, view.lens, view.space)


# -- From pixels to the world ---------------------------------------------------------------------


_AT_ONCE = 1 << 18  # places worked out at once: of a large picture's millions the numbers on the way to them would take ten times their room


def place_at(view: View, pixels: Floats, depth: float | Floats) -> Floats:
    """The world places that show at pixels (n x 2), ``depth`` metres in front of the eye."""
    pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    depths = np.broadcast_to(np.asarray(depth, dtype=np.float64), len(pixels))
    out = np.empty((len(pixels), 3))
    for start in range(0, len(pixels), _AT_ONCE):
        here = slice(start, start + _AT_ONCE)
        out[here] = _places_at(view, pixels[here], depths[here])
    return out


def _places_at(view: View, pixels: Floats, depth: Floats) -> Floats:
    z = -depth
    x, y = 2.0 * pixels[:, 0] / view.width - 1.0, 1.0 - 2.0 * pixels[:, 1] / view.height
    clip = view.to_clip
    # clip.x - x * clip.w = 0 and clip.y - y * clip.w = 0, for the two unknown camera coordinates.
    a, b = clip[0] - x[:, None] * clip[3], clip[1] - y[:, None] * clip[3]
    right_a, right_b = -(a[:, 2] * z + a[:, 3]), -(b[:, 2] * z + b[:, 3])
    det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    near = np.column_stack([(right_a * b[:, 1] - a[:, 1] * right_b) / det, (a[:, 0] * right_b - right_a * b[:, 0]) / det, z])
    back = view.view_to_world
    return near @ back[:3, :3].T + back[:3, 3]


def beside(view: View, step: Floats, depth: float | Floats) -> Floats:
    """The move in the world, square to the view, that shows as a step of (x, y) pixels at a depth: n x 3 for n depths."""
    depth = np.atleast_1d(np.asarray(depth, dtype=np.float64))
    unit = 2.0 * (depth if view.perspective else np.ones(len(depth)))
    across, up = unit / (abs(float(view.to_clip[0, 0])) * view.width), unit / (abs(float(view.to_clip[1, 1])) * view.height)
    turn = view.view_to_world[:3, :3]
    return step[0] * across[:, None] * turn[:, 0] - step[1] * up[:, None] * turn[:, 1]


def framed(objects: Collection[bpy.types.Object], centre: Floats | None, across: float | None) -> tuple[Floats, float, float]:
    """The middle and radius of what a view should show, and how far the scene goes from there."""
    found = scene_bounds(objects)
    if found is None:
        middle = np.zeros(3) if centre is None else centre
        radius = 1.0 if across is None else 0.5 * across / _MARGIN
    else:
        low, high = found
        middle = 0.5 * (low + high) if centre is None else centre
        radius = max(0.5 * float(np.linalg.norm(high - low)), 1e-6) if across is None else 0.5 * across / _MARGIN
    everything = scene_bounds(visible())
    reach = 2.0 * radius
    if everything is not None:
        corners = np.array(list(itertools.product(*zip(*everything, strict=True))))
        reach = max(reach, float(np.linalg.norm(corners - middle, axis=1).max()))
    return middle, radius, min(reach, 1e4 * radius) if finite(reach) else 2.0 * radius
