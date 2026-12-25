# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Anime eyes: an eye texture (iris, pupil, limbal ring, the upper lid's shadow, highlights), eye
surfaces that close a head's eye holes (``agent.retopo.anime_head`` and heads fitted from it),
gaze through each eye's ``look_x`` / ``look_y``, and highlight cards. ``layered_texture`` paints
the large eyes of an anime head (``agent.hero.anime``) in more layers.

Texture space: the texture's iris is a disc of radius ``IRIS_RADIUS`` (0.45) at (0.5, 0.5).
``build`` maps it so the iris spans ``IRIS_SHARE`` (0.62) of the eye opening's height, with u
toward the character's left (the head's +X) on both eyes and v up, so ``look_x = 1`` turns both
eyes to the character's left and the texture's highlights sit on the same side in both.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from . import _weights
from ._images import keep
from ._numbers import number, shown, whole
from .mocap import characterize
from .parts import check_name, stamp
from .toon import _is_overlay  # pyright: ignore[reportPrivateUsage] (an expression overlay's material, as expressions tells it)
from .toon import setup as toon_setup

__all__ = (
    "IRIS_RADIUS",
    "IRIS_SHARE",
    "LOOK_RANGE",
    "PUPIL_SHAPES",
    "build",
    "follow",
    "highlights",
    "layered_texture",
    "look",
    "of",
    "texture",
)

#: Pupil shapes ``texture`` draws.
PUPIL_SHAPES = ("ROUND", "SLIT", "STAR", "HEART")
#: The iris disc's radius in texture space, and the share of the eye opening's height its
#: diameter spans on an eye ``build`` makes.
IRIS_RADIUS, IRIS_SHARE = 0.45, 0.62
#: How far ``look_x`` / ``look_y`` of ±1 move the iris, in texture space.
LOOK_RANGE = 0.15
#: The gaze keeps every UV inside this band of the texture's sclera margin: the opening's
#: corners lie far outside the iris, and repeating samplers (EEVEE's image nodes, ``toon.shade``,
#: engines) would show the next tile's iris there.
_UV_LOW, _UV_HIGH = 0.02, 0.98
#: Pupil, lid shadow and limbal ring colours as shares of ``iris_dark``: the pupil is always the
#: darkest.
_PUPIL_SHARE, _LID_SHARE, _LIMBAL_SHARE = 0.15, 0.5, 0.6
#: How far the eye's skirt reaches out from its rim, and back behind it, as a share of the
#: opening's height: the face shapes open the lids by up to half of it (``eyeWide`` and
#: ``eyeLookUp`` together), and the template's skin falls back at most about 0.4 as far as it
#: reaches out, so the skirt stays behind the skin at rest.
_SKIRT = 0.6
#: The least of its reach the skirt keeps where the head is too narrow for all of it, and how far behind
#: the skin it must end, as a share of the opening's height (at its full reach).
_SKIRT_LEAST, _SKIRT_CLEAR = 0.3, 0.3
_RECORD = "agent_eye"
_STILL = 1e-4  # a shape key that moves the opening by less than this share of its size leaves the eye alone
_GAZE, _GAZE_KEY, _GAZE_VERSION = "AgentGaze", "agent_eyes_gaze", 1
_UV_MAP = "UVMap"
_LANDMARKS = ("eye_inner", "eye_outer", "eye_top", "eye_bottom")
_SIDES = ("L", "R")
_DEFAULT_SIZE = 512


# --- Checks -----------------------------------------------------------------------------------


def _colour(value: object, arg: str) -> npt.NDArray[np.float64]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(cast(Sequence[Any], value)) != 3:
        raise TypeError(f"{arg} must be three numbers (linear RGB), not {shown(value)}")
    return np.array([number(c, arg, low=0.0, high=1.0) for c in cast(Sequence[Any], value)], dtype=np.float64)


def _spots(value: object, arg: str) -> list[tuple[float, float, float]]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{arg} must be a list of (u, v, radius), not {shown(value)}")
    found: list[tuple[float, float, float]] = []
    for spot in cast(Sequence[Any], value):
        if isinstance(spot, (str, bytes)) or not isinstance(spot, Sequence) or len(cast(Sequence[Any], spot)) != 3:
            raise TypeError(f"{arg}: each spot must be (u, v, radius), not {shown(spot)}")
        u, v, radius = cast(Sequence[Any], spot)
        found.append((number(u, arg), number(v, arg), number(radius, arg, low=0.0, high=1.0, above=True)))
    return found


def _mesh_object(value: object, arg: str) -> bpy.types.Object:
    if not isinstance(value, bpy.types.Object) or not isinstance(value.data, bpy.types.Mesh):
        what = f"a {value.type} object" if isinstance(value, bpy.types.Object) else type(value).__name__
        raise TypeError(f"{arg} must be a mesh object, not {what}")
    return value


# --- The texture ------------------------------------------------------------------------------


def _pupil(shape: str, x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]) -> npt.NDArray[np.bool_]:
    """The pupil ``shape`` at (x, y), in units of the pupil's radius."""
    if shape == "SLIT":
        return (x / 0.3) ** 2 + y * y <= 1.0
    if shape == "STAR":  # five points, one up
        r, angle = np.hypot(x, y), np.arctan2(y, x)
        return r <= 0.45 + 0.6 * (0.5 + 0.5 * np.cos(5.0 * (angle - math.pi / 2.0))) ** 3
    if shape == "HEART":
        hx, hy = 0.85 * x, 0.85 * y + 0.15
        return (hx * hx + hy * hy - 1.0) ** 3 - hx * hx * hy ** 3 <= 0.0
    return x * x + y * y <= 1.0


def _save_png(pixels: npt.NDArray[np.float32], filepath: str) -> None:
    """``pixels`` (linear, bottom row first) as an 8-bit sRGB PNG at ``filepath``."""
    height, width = pixels.shape[:2]
    image = bpy.data.images.new("_agent_eye_texture", width, height, alpha=True, float_buffer=True)
    try:
        image.pixels.foreach_set(cast(Sequence[float], cast(object, pixels.ravel())))
        image.filepath_raw = bpy.path.abspath(filepath)
        image.file_format = 'PNG'
        image.save()
    finally:
        bpy.data.images.remove(image)


def texture(size: int = _DEFAULT_SIZE, *, iris_color: Sequence[float] = (0.25, 0.45, 0.85),
            iris_dark: Sequence[float] = (0.05, 0.1, 0.3), pupil_shape: str = "ROUND", pupil_scale: float = 0.35,
            highlights: Sequence[tuple[float, float, float]] = ((0.64, 0.7, 0.11), (0.4, 0.38, 0.05)),
            limbal_ring: float = 0.08, lid_shadow: float = 0.35, filepath: str | None = None
            ) -> npt.NDArray[np.float32]:
    """
    An anime eye texture: white sclera; the iris, a disc of radius ``IRIS_RADIUS`` at the centre,
    ``iris_color`` at the bottom darkening to ``iris_dark`` at the top, its top ``lid_shadow``
    share darker still (the upper lid's shadow) and a dark limbal ring ``limbal_ring`` of its
    radius wide; the pupil, ``pupil_scale`` of the iris's radius, the darkest colour; and white
    highlights. Colours are linear RGB.

    :param size: Width and height in pixels (4 to 8192).
    :param pupil_shape: ``ROUND``, ``SLIT`` (vertical), ``STAR`` (five points) or ``HEART``.
    :param highlights: White discs as (u, v, radius) in texture space.
    :param filepath: Also save the texture here as an 8-bit sRGB PNG.
    :return: RGBA float32, ``size`` × ``size`` × 4, bottom row first.
    :raises TypeError: For an argument of the wrong type, naming it.
    :raises ValueError: For a value out of range or an unknown pupil shape, naming the argument.
    """
    size = whole(size, "size", low=4, high=8192)
    light, dark = _colour(iris_color, "iris_color"), _colour(iris_dark, "iris_dark")
    if not isinstance(cast(object, pupil_shape), str) or pupil_shape.upper() not in PUPIL_SHAPES:
        raise ValueError(f"pupil_shape must be one of {', '.join(PUPIL_SHAPES)}, not {shown(pupil_shape)}")
    scale = number(pupil_scale, "pupil_scale", low=0.0, high=1.0, above=True)
    spots = _spots(highlights, "highlights")
    ring = number(limbal_ring, "limbal_ring", low=0.0, high=0.5)
    shadow = number(lid_shadow, "lid_shadow", low=0.0, high=1.0)
    if filepath is not None and (not isinstance(cast(object, filepath), str) or not filepath.strip()):
        raise ValueError(f"filepath must name a file, not {shown(filepath)}")
    centres = (np.arange(size, dtype=np.float64) + 0.5) / size
    v, u = np.meshgrid(centres, centres, indexing="ij")
    px = np.ones((size, size, 4), dtype=np.float64)
    distance = np.hypot(u - 0.5, v - 0.5)
    iris = distance <= IRIS_RADIUS
    up = np.clip((v - (0.5 - IRIS_RADIUS)) / (2.0 * IRIS_RADIUS), 0.0, 1.0)[..., None]
    colour = light * (1.0 - up) + dark * up
    if shadow > 0.0:
        under_lid = np.clip((up - (1.0 - shadow)) / shadow, 0.0, 1.0)
        colour = colour * (1.0 - under_lid) + dark * _LID_SHARE * under_lid
    px[iris, :3] = colour[iris]
    if ring > 0.0:
        px[iris & (distance >= IRIS_RADIUS * (1.0 - ring)), :3] = dark * _LIMBAL_SHARE
    radius = IRIS_RADIUS * scale
    px[iris & _pupil(pupil_shape.upper(), (u - 0.5) / radius, (v - 0.5) / radius), :3] = dark * _PUPIL_SHARE
    for su, sv, spot in spots:
        px[np.hypot(u - su, v - sv) <= spot] = 1.0
    out = px.astype(np.float32)
    if filepath is not None:
        _save_png(out, filepath)
    return out


def layered_texture(size: int = _DEFAULT_SIZE, *, color: Sequence[float] = (0.10, 0.34, 0.80),
                    dark: Sequence[float] | None = None, glow: Sequence[float] | None = None,
                    sclera: Sequence[float] = (0.93, 0.93, 0.95), shade: Sequence[float] = (0.52, 0.53, 0.68),
                    aspect: float = 0.78, pupil_shape: str = "ROUND", pupil_scale: float = 0.34, streaks: float = 0.5,
                    lid_shadow: float = 0.42, highlights: bool = True, filepath: str | None = None
                    ) -> npt.NDArray[np.float32]:
    """
    An anime eye painted in layers, for large eyes (``build`` with an ``iris_share`` of about 0.95): the white, shaded under
    the upper lid; an upright oval iris from ``dark`` at the top over ``color`` to ``glow`` at the bottom, where the light
    that came in at the top falls; fine streaks towards the pupil; a dark ring round the iris that fades below; the pupil,
    with a lighter ring round it; the lid's shadow over all; and the highlights, one large and two small. Colours are
    linear RGB.

    :param size: Width and height in pixels (4 to 8192).
    :param dark: The iris's colour at the top; None is ``color``'s own, very dark.
    :param glow: Its colour at the bottom; None is ``color``'s own, very light.
    :param shade: The white's colour in the lid's shadow.
    :param aspect: The iris's width as a share of its height, 0.5 to 1.
    :param pupil_shape: ``ROUND``, ``SLIT``, ``STAR`` or ``HEART``.
    :param pupil_scale: The pupil's size as a share of the iris's.
    :param streaks: How strong the streaks are, 0 to 1.
    :param lid_shadow: How far down the iris the lid's shadow falls, 0 to 1.
    :param highlights: False leaves the highlights out, for :func:`highlights`' cards.
    :param filepath: Also save the texture here as an 8-bit sRGB PNG.
    :return: RGBA float32, ``size`` × ``size`` × 4, bottom row first.
    :raises TypeError: For an argument of the wrong type, naming it.
    :raises ValueError: For a value out of range or an unknown pupil shape, naming the argument.
    """
    size = whole(size, "size", low=4, high=8192)
    body = _colour(color, "color")
    deep = 0.1 * body + 0.05 * body ** 2 if dark is None else _colour(dark, "dark")
    light = np.maximum(body ** 0.38, 0.08) if glow is None else _colour(glow, "glow")
    white, shaded = _colour(sclera, "sclera"), _colour(shade, "shade")
    narrow = number(aspect, "aspect", low=0.5, high=1.0)
    if not isinstance(cast(object, pupil_shape), str) or pupil_shape.upper() not in PUPIL_SHAPES:
        raise ValueError(f"pupil_shape must be one of {', '.join(PUPIL_SHAPES)}, not {shown(pupil_shape)}")
    scale = number(pupil_scale, "pupil_scale", low=0.0, high=1.0, above=True)
    fine = number(streaks, "streaks", low=0.0, high=1.0)
    shadow = number(lid_shadow, "lid_shadow", low=0.0, high=1.0)
    if not isinstance(cast(object, highlights), bool):
        raise TypeError(f"highlights must be True or False, not {shown(highlights)}")
    if filepath is not None and (not isinstance(cast(object, filepath), str) or not filepath.strip()):
        raise ValueError(f"filepath must name a file, not {shown(filepath)}")
    centres = (np.arange(size, dtype=np.float64) + 0.5) / size
    v, u = np.meshgrid(centres, centres, indexing="ij")
    x, y = (u - 0.5) / (IRIS_RADIUS * narrow), (v - 0.5) / IRIS_RADIUS
    out, turn = np.hypot(x, y), np.arctan2(y, x)
    pixel = 1.0 / (size * IRIS_RADIUS * narrow)

    def within(distance: npt.NDArray[np.float64], soft: float = 0.0) -> npt.NDArray[np.float64]:
        """1 inside (``distance`` below 0) to 0 outside, over ``soft`` or a pixel."""
        t = np.clip(0.5 - distance / max(soft, 1.5 * pixel), 0.0, 1.0)
        return np.asarray(t * t * (3.0 - 2.0 * t), dtype=np.float64)

    def over(below: npt.NDArray[np.float64], colour: npt.NDArray[np.float64], share: npt.NDArray[np.float64]
             ) -> npt.NDArray[np.float64]:
        return np.asarray(below + (colour - below) * share[..., None], dtype=np.float64)

    # The white: the lid's shadow follows the lid's arch.
    px = over(np.broadcast_to(white, (size, size, 3)).copy(), shaded, within(0.62 + 0.10 * x * x - y, 0.30))
    # The iris, from its top down.
    iris = over(np.broadcast_to(deep, (size, size, 3)).copy(), body, within(y - 0.30 + 0.35 * out, 1.0))
    iris = over(iris, light, 0.92 * within(np.hypot(x / 0.95, (y + 0.80) / 0.80) - 0.62, 0.85))
    lines = 0.5 + 0.5 * np.cos(17.0 * turn + 2.0 * np.sin(5.0 * turn)) * np.cos(29.0 * turn + 1.3)
    ring = within(np.abs(out - 0.62) - 0.24, 0.30)
    iris = over(iris, light, 0.45 * fine * ring * lines ** 2 * within(y - 0.35, 0.6))
    iris = over(iris, deep, 0.55 * fine * ring * (1.0 - lines) ** 3)
    # The ring round the iris: strong above, giving way to the light below.
    iris = over(iris, 0.45 * deep, within(0.90 - out, 0.10) * (0.35 + 0.65 * within(-y - 0.55, 0.9)))
    # The pupil, and a paler edge under it.
    px_, py_ = x * narrow / scale, y / (1.18 * scale)
    if pupil_shape.upper() == "ROUND":
        near = np.hypot(px_ / narrow, py_)
        iris = over(iris, 0.5 * (light + body), 0.75 * within(np.abs(near - 1.12) - 0.05, 0.10) * within(y - 0.0, 0.4))
        pupil = within((near - 1.0) * scale, 0.04)
    else:
        pupil = _pupil(pupil_shape.upper(), px_, py_).astype(np.float64)
    iris = over(iris, 0.18 * deep, pupil)
    if shadow > 0.0:
        iris = over(iris, 0.35 * deep, 0.80 * within(1.0 - 2.0 * shadow + 0.12 * x * x - y, 0.35))
    px = over(px, iris, within(out - 1.0))
    if highlights:
        bright = np.ones(3)
        px = over(px, bright, within(np.hypot((x + 0.38) / 0.36, (y - 0.42) / 0.30) - 1.0))
        px = over(px, bright, within(np.hypot((x - 0.40) / 0.15, (y + 0.36) / 0.13) - 1.0))
        px = over(px, bright, 0.85 * within(np.hypot((x - 0.18) / 0.075, (y + 0.62) / 0.065) - 1.0))
    found = np.concatenate((np.clip(px, 0.0, 1.0), np.ones((size, size, 1))), axis=2).astype(np.float32)
    if filepath is not None:
        _save_png(found, filepath)
    return found


_texture = texture  # ``build``'s ``texture`` argument hides the function there


# --- Eyes -------------------------------------------------------------------------------------


def _boundary_ring(head: bpy.types.Object, side: str) -> npt.NDArray[np.int64]:
    """The vertices of the longest closed loop of the head's open edges in vertex group
    ``eye_ring_<side>``, in order, leaving out expression overlays' pieces (their borders are open
    loops too). ValueError when there is none."""
    mesh = cast(bpy.types.Mesh, head.data)
    group = head.vertex_groups[f"eye_ring_{side}"].index
    edge_of_loop = np.empty(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("edge_index", edge_of_loop)
    overlays = [k for k, slot in enumerate(head.material_slots) if _is_overlay(slot.material)]
    if overlays:
        sides = np.empty(len(mesh.polygons), dtype=np.int64)
        mesh.polygons.foreach_get("loop_total", sides)
        material = np.empty(len(mesh.polygons), dtype=np.int64)
        mesh.polygons.foreach_get("material_index", material)
        edge_of_loop = edge_of_loop[~np.repeat(np.isin(material, overlays), sides)]
    uses = np.bincount(edge_of_loop, minlength=len(mesh.edges))
    ends = np.empty(len(mesh.edges) * 2, dtype=np.int64)
    mesh.edges.foreach_get("vertices", ends)
    ends = ends.reshape(-1, 2)[uses == 1]
    members = {int(v) for v in np.unique(ends) if any(g.group == group and g.weight > 0.0
                                                      for g in mesh.vertices[int(v)].groups)}
    neighbours: dict[int, list[int]] = {}
    for a, b in ends.tolist():
        if a in members and b in members:
            neighbours.setdefault(a, []).append(b)
            neighbours.setdefault(b, []).append(a)
    loops: list[list[int]] = []
    seen: set[int] = set()
    for start, around in neighbours.items():
        if start in seen or len(around) != 2:
            continue
        loop, previous, here = [start], -1, start
        while True:
            seen.add(here)
            ahead = [n for n in neighbours[here] if n != previous]
            if not ahead or len(neighbours[here]) != 2:
                break
            previous, here = here, ahead[0]
            if here == start:
                loops.append(loop)
                break
            loop.append(here)
    if not loops:
        raise ValueError(f"head_obj: {head.name!r} has no eye hole on side {side} (a loop of open edges in "
                         f"vertex group 'eye_ring_{side}')")
    return np.array(max(loops, key=len), dtype=np.int64)


def _co(points: bpy.types.MeshVertices | Any) -> npt.NDArray[np.float64]:
    """The positions of a mesh's vertices, or of a shape key's points."""
    co = np.empty(len(points) * 3, dtype=np.float64)
    points.foreach_get("co", co)
    return co.reshape(-1, 3)


def _resampled(ring: npt.NDArray[np.float64], count: int) -> npt.NDArray[np.float64]:
    """``count`` points evenly spaced along the closed polyline ``ring``."""
    closed = np.vstack([ring, ring[:1]])
    lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(lengths)])
    wanted = np.arange(count, dtype=np.float64) * along[-1] / count
    return np.stack([np.interp(wanted, along, closed[:, axis]) for axis in range(3)], axis=1)


class _Eye:
    """One eye's frame in the head's object space: the ring, its plane, the texture's axes."""

    side: str
    ring: npt.NDArray[np.float64]
    centre: npt.NDArray[np.float64]  # the landmarks' centre
    plane_centre: npt.NDArray[np.float64]  # the centre on the ring's plane
    normal: npt.NDArray[np.float64]  # out of the eye, toward the viewer
    u: npt.NDArray[np.float64]
    v: npt.NDArray[np.float64]
    metres: float  # metres per texture unit
    height: float  # the opening's height
    skin: BVHTree  # the head's faces

    def __init__(self, head: bpy.types.Object, side: str, landmarks: dict[str, int], share: float) -> None:
        mesh = cast(bpy.types.Mesh, head.data)
        self.side = side

        def at(name: str) -> npt.NDArray[np.float64]:
            return np.array(mesh.vertices[landmarks[f"{name}_{side}"]].co, dtype=np.float64)

        hole = _co(mesh.vertices)[_boundary_ring(head, side)]
        middle = hole.mean(axis=0)
        normal = np.linalg.svd(hole - middle)[2][2]
        self.centre = (at("eye_inner") + at("eye_outer") + at("eye_top") + at("eye_bottom")) / 4.0
        bounds = np.array([corner[:] for corner in head.bound_box], dtype=np.float64)
        if float(np.dot(normal, self.centre - bounds.mean(axis=0))) < 0.0:
            normal = -normal
        self.normal = normal
        self.plane_centre = self.centre - normal * float(np.dot(self.centre - middle, normal))
        across = np.array([1.0, 0.0, 0.0]) - normal * normal[0]
        if float(np.linalg.norm(across)) < 1e-6:
            raise ValueError(f"head_obj: the eye on side {side} faces sideways (along the head's X axis)")
        self.u = across / np.linalg.norm(across)
        self.v = np.asarray(np.cross(normal, self.u), dtype=np.float64)
        if self.v[2] < 0.0:
            self.v = -self.v
        height = abs(float(np.dot(at("eye_top") - at("eye_bottom"), self.v)))
        if height < 1e-6:
            raise ValueError(f"head_obj: the eye opening on side {side} has no height (eye_top_{side} and "
                             f"eye_bottom_{side} meet)")
        self.metres = share * height / (2.0 * IRIS_RADIUS)
        self.height = height
        self.skin = BVHTree.FromPolygons(_co(mesh.vertices).tolist(), [tuple(face.vertices) for face in mesh.polygons])
        # Counter-clockwise seen from the front, so faces face the viewer.
        turning = np.cross(hole - self.plane_centre, np.roll(hole, -1, axis=0) - self.plane_centre) @ normal
        self.ring = hole if float(turning.sum()) > 0.0 else hole[::-1]

    def uv(self, points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        offset = points - self.centre
        return np.stack([0.5 + offset @ self.u / self.metres, 0.5 + offset @ self.v / self.metres], axis=1)

    def surface(self, depth: float, segments: int) -> tuple[npt.NDArray[np.float64], list[tuple[int, ...]]]:
        """Points and faces of the concave surface closing the ring, ``depth`` behind it at the
        centre, then the skirt: a ring up to ``_SKIRT`` of the opening's height out from the rim and as
        far behind it, joined to the rim by the last ``segments`` faces. A lid that a shape key
        opens shows the skirt, not the inside of the head."""
        edge = _resampled(self.ring, segments)
        rings = max(2, segments // 4)
        points: list[npt.NDArray[np.float64]] = []
        for k in range(rings):
            s = 1.0 - k / rings
            points.append(self.plane_centre + (edge - self.plane_centre) * s - self.normal * depth * (1.0 - s * s))
        points.append((self.plane_centre - self.normal * depth)[None])
        faces: list[tuple[int, ...]] = []
        for k in range(rings - 1):
            outer, inner = k * segments, (k + 1) * segments
            faces += [(outer + i, outer + (i + 1) % segments, inner + (i + 1) % segments, inner + i)
                      for i in range(segments)]
        last, centre = (rings - 1) * segments, rings * segments
        faces += [(last + i, last + (i + 1) % segments, centre) for i in range(segments)]
        outward = edge - self.plane_centre
        outward -= np.outer(outward @ self.normal, self.normal)
        outward /= np.maximum(np.linalg.norm(outward, axis=1), 1e-12)[:, None]
        points.append(self._skirt(edge, outward - self.normal))
        skirt = centre + 1
        faces += [(skirt + i, skirt + (i + 1) % segments, (i + 1) % segments, i) for i in range(segments)]
        return np.vstack(points), faces

    def _skirt(self, edge: npt.NDArray[np.float64], way: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """The skirt's outer ring: ``_SKIRT`` of the opening's height along ``way`` from the rim, or as much of it as
        leaves it well inside the head (large eyes reach round to the temples)."""
        reach = _SKIRT * self.height * way
        out = edge + _SKIRT_LEAST * reach
        for k in range(len(edge)):
            for share in np.linspace(1.0, _SKIRT_LEAST, 9):
                point = edge[k] + share * reach[k]
                near, normal, _, _ = self.skin.find_nearest(Vector(point.tolist()))
                if near is None or normal is None or float((point - np.array(near)) @ np.array(normal)) \
                        < -_SKIRT_CLEAR * share * self.height:
                    out[k] = point
                    break
        return out

    def record(self, depth: float, segments: int) -> dict[str, Any]:
        return {"side": self.side, "centre": self.centre.tolist(), "normal": self.normal.tolist(),
                "u": self.u.tolist(), "v": self.v.tolist(), "metres": self.metres, "depth": depth,
                "skirt_faces": segments}


def _head_bone(head: bpy.types.Object) -> tuple[bpy.types.Object, str] | None:
    """The armature deforming ``head`` and its head bone (``agent.mocap.characterize``'s, else the
    bone deforming the eye rings most), if the head is skinned."""
    armature = next((m.object for m in head.modifiers if isinstance(m, bpy.types.ArmatureModifier)
                     and m.object is not None and isinstance(m.object.data, bpy.types.Armature)), None)
    if armature is None:
        return None
    data = cast(bpy.types.Armature, armature.data)
    try:
        found = characterize(armature).bone("head")
        if found:
            return armature, str(found)
    except ValueError:
        pass  # not a full humanoid: fall back to the weights
    rings = {g.index for g in head.vertex_groups if g.name.startswith("eye_ring_")}
    bones = {g.index: g.name for g in head.vertex_groups if g.name in data.bones}
    verts, groups, weights = _weights.sparse(cast(bpy.types.Mesh, head.data))
    by_ring = np.isin(verts, verts[np.isin(groups, sorted(rings))])
    totals = {name: float(weights[by_ring & (groups == index)].sum()) for index, name in bones.items()
              if (by_ring & (groups == index)).any()}
    if not totals:
        return None
    return armature, max(totals, key=lambda bone: totals[bone])


def _gaze_group() -> bpy.types.NodeTree:
    """The shared ``AgentGaze`` geometry nodes group: the UV map ``UVMap`` moved by ``Offset`` and
    kept inside the texture's sclera margin."""
    for existing in bpy.data.node_groups:
        if (existing.bl_idname == "GeometryNodeTree" and existing.name.startswith(_GAZE)
                and existing.get(_GAZE_KEY) == _GAZE_VERSION):
            return existing
    tree = bpy.data.node_groups.new(_GAZE, "GeometryNodeTree")
    assert isinstance(tree, bpy.types.GeometryNodeTree)
    interface = tree.interface
    assert interface is not None
    _ = interface.new_socket("Geometry", in_out='INPUT', socket_type="NodeSocketGeometry")  # pyright: ignore[reportArgumentType]
    _ = interface.new_socket("Offset", in_out='INPUT', socket_type="NodeSocketVector")  # pyright: ignore[reportArgumentType]
    _ = interface.new_socket("Geometry", in_out='OUTPUT', socket_type="NodeSocketGeometry")  # pyright: ignore[reportArgumentType]
    nodes, links = tree.nodes, tree.links
    given, result = nodes.new("NodeGroupInput"), nodes.new("NodeGroupOutput")
    read = nodes.new("GeometryNodeInputNamedAttribute")
    read.data_type = 'FLOAT_VECTOR'  # pyright: ignore[reportAttributeAccessIssue]
    read.inputs["Name"].default_value = _UV_MAP  # pyright: ignore[reportAttributeAccessIssue]
    moved = nodes.new("ShaderNodeVectorMath")
    moved.operation = 'ADD'  # pyright: ignore[reportAttributeAccessIssue]
    low = nodes.new("ShaderNodeVectorMath")
    low.operation = 'MAXIMUM'  # pyright: ignore[reportAttributeAccessIssue]
    low.inputs[1].default_value = (_UV_LOW, _UV_LOW, 0.0)  # pyright: ignore[reportAttributeAccessIssue]
    high = nodes.new("ShaderNodeVectorMath")
    high.operation = 'MINIMUM'  # pyright: ignore[reportAttributeAccessIssue]
    high.inputs[1].default_value = (_UV_HIGH, _UV_HIGH, 0.0)  # pyright: ignore[reportAttributeAccessIssue]
    store = nodes.new("GeometryNodeStoreNamedAttribute")
    store.data_type = 'FLOAT2'  # pyright: ignore[reportAttributeAccessIssue]
    store.domain = 'CORNER'  # pyright: ignore[reportAttributeAccessIssue]
    store.inputs["Name"].default_value = _UV_MAP  # pyright: ignore[reportAttributeAccessIssue]
    _ = links.new(given.outputs["Geometry"], store.inputs["Geometry"])
    _ = links.new(read.outputs["Attribute"], moved.inputs[0])
    _ = links.new(given.outputs["Offset"], moved.inputs[1])
    _ = links.new(moved.outputs["Vector"], low.inputs[0])
    _ = links.new(low.outputs["Vector"], high.inputs[0])
    _ = links.new(high.outputs["Vector"], store.inputs["Value"])
    _ = links.new(store.outputs["Geometry"], result.inputs["Geometry"])
    tree[_GAZE_KEY] = _GAZE_VERSION
    return tree


def _drive_gaze(eye: bpy.types.Object, modifier: bpy.types.NodesModifier) -> None:
    """``modifier``'s Offset follows the eye's ``look_x`` / ``look_y`` (±1: ±``LOOK_RANGE``)."""
    interface = cast(bpy.types.NodeTree, modifier.node_group).interface
    assert interface is not None
    identifier = next(item.identifier for item in interface.items_tree
                      if isinstance(item, bpy.types.NodeTreeInterfaceSocket) and item.name == "Offset")
    properties = modifier.properties
    assert properties is not None
    offset = getattr(getattr(properties, "inputs"), identifier)  # noqa: B009 (missing from the stub)
    for axis, prop in enumerate(("look_x", "look_y")):
        eye[prop] = 0.0
        ui = eye.id_properties_ui(prop)
        assert ui is not None
        ui.update(min=-1.0, max=1.0, soft_min=-1.0, soft_max=1.0,
                  description="Gaze: ±1 moves the iris ±LOOK_RANGE of the eye texture")
        curve = cast(bpy.types.FCurve, offset.driver_add("value", axis))
        driver = curve.driver
        assert driver is not None
        driver.type = 'SCRIPTED'
        driver.expression = f"-{LOOK_RANGE} * {prop}"
        variable = driver.variables.new()
        variable.name = prop
        variable.type = 'SINGLE_PROP'
        target = variable.targets[0]
        target.id_type = 'OBJECT'
        target.id = eye
        target.data_path = f'["{prop}"]'


def _eye_image(given: object, name: str) -> bpy.types.Image:
    """The eye texture as an image: ``given`` is an image's name or an image file, pixels (H × W ×
    3 or 4, linear, bottom row first), or None for ``texture()``'s."""
    if isinstance(given, str):
        found = bpy.data.images.get(given)
        if found is not None:
            return found
        try:
            return bpy.data.images.load(bpy.path.abspath(given), check_existing=True)
        except RuntimeError as ex:
            raise ValueError(f"texture: no image or image file {given!r} ({ex})") from ex
    pixels = _texture() if given is None else np.asarray(given, dtype=np.float32)
    height, width = pixels.shape[:2]
    if pixels.shape[2] == 3:
        pixels = np.concatenate([pixels, np.ones((height, width, 1), dtype=np.float32)], axis=2)
    image = bpy.data.images.new(name, width, height, alpha=True, float_buffer=True)
    image.pixels.foreach_set(cast(Sequence[float], cast(object, pixels.ravel())))
    return keep(image)  # saved with the blend file


def _eye_material(image: bpy.types.Image, name: str) -> bpy.types.Material:
    """Material ``name``: ``image`` (edges extended) as the Principled base colour."""
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    tree = material.node_tree
    assert tree is not None
    shader = next(node for node in tree.nodes if node.type == 'BSDF_PRINCIPLED')
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = image  # pyright: ignore[reportAttributeAccessIssue]
    node.extension = 'EXTEND'  # pyright: ignore[reportAttributeAccessIssue]
    _ = tree.links.new(node.outputs["Color"], shader.inputs["Base Color"])
    return material


def _new_ids() -> dict[str, set[bpy.types.ID]]:
    return {kind: set(getattr(bpy.data, kind))
            for kind in ("objects", "meshes", "materials", "images", "node_groups")}


def _undo_new(before: dict[str, set[bpy.types.ID]]) -> None:
    """Remove what was made since ``before`` (``_new_ids``)."""
    for kind in ("objects", "meshes", "materials", "images", "node_groups"):
        collection = getattr(bpy.data, kind)
        for made in [i for i in collection if i not in before[kind]]:
            collection.remove(made)


def _place(obj: bpy.types.Object, head: bpy.types.Object, bone: tuple[bpy.types.Object, str] | None) -> None:
    """Parent ``obj`` (made in the head's object space) to the head, or to its head bone, staying
    where the head's rest shape puts it."""
    if bone is None:
        obj.parent = head
        obj.matrix_parent_inverse = Matrix.Identity(4)
        obj.matrix_basis = Matrix.Identity(4)
        return
    armature, name = bone
    rest_bone = cast(bpy.types.Armature, armature.data).bones[name]
    rest = armature.matrix_world @ rest_bone.matrix_local @ Matrix.Translation((0.0, rest_bone.length, 0.0))
    obj.parent = armature
    obj.parent_type = 'BONE'
    obj.parent_bone = name
    obj.matrix_parent_inverse = rest.inverted() @ head.matrix_world
    obj.matrix_basis = Matrix.Identity(4)


def build(head_obj: bpy.types.Object, *, sides: Sequence[str] = _SIDES, depth: float = 0.004, segments: int = 24,
          texture: str | npt.NDArray[np.floating[Any]] | None = None, name: str | None = None,
          part: str | None = None, iris_share: float = IRIS_SHARE) -> list[bpy.types.Object]:
    """
    Close the head's eye holes with anime eyes: for each side, ``<name>_Eye_<side>``, a concave
    surface whose rim follows the hole's open edges and whose centre sits ``depth`` behind their
    plane, and a skirt from the rim out and back behind the skin, 0.6 of the opening's height
    each way: lids the face shapes open (``eyeWide``, ``eyeLook*``) show more eye, not the inside
    of the head. Its UV map ``UVMap`` is planar: the landmarks' centre at (0.5, 0.5), u toward the
    character's left on both eyes, v up, the texture's iris spanning ``iris_share`` of the
    opening's height. Both eyes share material ``AgentEye`` (the texture, edges extended) and
    then get ``agent.toon.setup`` (``draw_over=False``, no outline: the head's draws the lash
    line), each parented to the head, or to its armature's head bone when the head is skinned.

    Gaze: each eye's custom properties ``look_x`` and ``look_y`` (-1 to 1) move the iris
    ±``LOOK_RANGE`` in texture space, through the ``AgentGaze`` geometry nodes modifier (it
    keeps the UVs in the texture's sclera margin, so the opening's corners never sample the next
    tile). Set them with ``look``: Blender re-evaluates the drivers when animation or the UI
    changes a property, not when Python does. Each eye records ``agent_eye`` (side, centre,
    normal, the texture's u and v axes, metres per texture unit, depth, and how many of its last
    faces are the skirt) for ``highlights``.

    :param head_obj: A head with ``agent_landmarks`` (``eye_inner``, ``eye_outer``, ``eye_top``
        and ``eye_bottom`` of each side) and vertex groups ``eye_ring_<side>``, as
        ``agent.retopo.anime_head`` and ``fit_template`` make it.
    :param sides: ``L`` and/or ``R``.
    :param depth: How far the eye's centre sits behind its rim's plane, in metres.
    :param segments: Vertices around each eye (8 to 256).
    :param texture: An image's name or an image file, pixels (H × W × 3 or 4, linear, bottom row
        first), or None for ``texture()``'s defaults (an image packed into the blend file: save
        it to a file before a toon export).
    :param name: The eyes' name prefix; default the head's name.
    :param part: The part (``agent.parts``) both eyes' faces are in; None is ``eye_L`` and
        ``eye_R``, each eye its own side's.
    :param iris_share: How much of the opening's height the iris spans, 0.3 to 1.2.
    :return: The eyes, in the order of ``sides``.
    :raises TypeError: For an argument of the wrong type, naming it.
    :raises ValueError: For a head without ``agent_landmarks``, an ``eye_ring_<side>`` group or an
        eye hole, or a value out of range, naming it. Nothing is made then.
    """
    head = _mesh_object(head_obj, "head_obj")
    if isinstance(sides, (str, bytes)) or not isinstance(cast(object, sides), Sequence) or not sides \
            or any(side not in _SIDES for side in sides) or len(set(sides)) != len(sides):
        raise ValueError(f"sides must list 'L' and/or 'R' once each, not {shown(sides)}")
    deep = number(depth, "depth", low=0.0, high=0.1, above=True)
    count = whole(segments, "segments", low=8, high=256)
    if name is not None and (not isinstance(cast(object, name), str) or not name.strip()):
        raise ValueError(f"name must be a non-empty string or None, not {shown(name)}")
    own_part = None if part is None else check_name(part)
    share = number(iris_share, "iris_share", low=0.3, high=1.2)
    if texture is not None and not isinstance(cast(object, texture), (str, np.ndarray)):
        raise TypeError(f"texture must be an image name or file, pixels or None, not {type(texture).__name__}")
    if isinstance(texture, np.ndarray) and (texture.ndim != 3 or texture.shape[2] not in (3, 4)
                                            or min(texture.shape[:2]) < 1):
        raise ValueError(f"texture: pixels must be H x W x 3 or 4, not {texture.shape}")
    raw = head.get("agent_landmarks")
    wanted = [f"{landmark}_{side}" for side in sides for landmark in _LANDMARKS]
    landmarks: dict[str, int] = {}
    if raw is not None and hasattr(raw, "to_dict"):
        landmarks = {str(k): int(v) for k, v in raw.to_dict().items()}
    elif isinstance(raw, dict):
        landmarks = {str(k): int(v) for k, v in cast(dict[Any, Any], raw).items()}
    missing = [key for key in wanted if key not in landmarks]
    vertices = len(cast(bpy.types.Mesh, head.data).vertices)
    if missing or any(not 0 <= landmarks[key] < vertices for key in wanted):
        raise ValueError(f"head_obj: {head.name!r} has no agent_landmarks for its eyes (missing {missing or wanted}): "
                         "agent.retopo.anime_head and fit_template make them")
    for side in sides:
        if head.vertex_groups.get(f"eye_ring_{side}") is None:
            raise ValueError(f"head_obj: {head.name!r} has no vertex group 'eye_ring_{side}' (the eye hole's loops)")
    frames = [_Eye(head, side, landmarks, share) for side in sides]
    bone = _head_bone(head)
    prefix = head.name if name is None else name
    collection = head.users_collection[0] if head.users_collection else bpy.context.scene.collection
    before = _new_ids()
    made: list[bpy.types.Object] = []
    try:
        image = _eye_image(texture, f"AgentEye_{prefix}")
        material = _eye_material(image, "AgentEye")
        group = _gaze_group()
        for frame in frames:
            points, faces = frame.surface(deep, count)
            mesh = bpy.data.meshes.new(f"{prefix}_Eye_{frame.side}")
            mesh.from_pydata(points.tolist(), [], faces)
            mesh.validate()
            mesh.shade_smooth()
            ends = np.empty(len(mesh.edges) * 2, dtype=np.int32)
            mesh.edges.foreach_get("vertices", ends)
            # The rim folds back into the skirt: smooth, its shade would spread over the white.
            mesh.edges.foreach_set("use_edge_sharp", (ends.reshape(-1, 2) < count).all(axis=1))
            layer = mesh.uv_layers.new(name=_UV_MAP)
            assert layer is not None
            corner_vertices = np.empty(len(mesh.loops), dtype=np.int64)
            mesh.loops.foreach_get("vertex_index", corner_vertices)
            layer.uv.foreach_set("vector", frame.uv(points)[corner_vertices].ravel())
            mesh.materials.append(material)
            eye = bpy.data.objects.new(mesh.name, mesh)
            collection.objects.link(eye)
            _place(eye, head, bone)
            modifier = cast(bpy.types.NodesModifier, eye.modifiers.new(_GAZE, 'NODES'))
            modifier.node_group = group
            _drive_gaze(eye, modifier)
            eye[_RECORD] = frame.record(deep, count)
            _ = stamp(eye, own_part or f"eye_{frame.side}")
            _ = toon_setup(eye, draw_over=False, outline_width=0.0)
            made.append(eye)
    except BaseException:
        _undo_new(before)
        raise
    return made


def of(head_obj: bpy.types.Object) -> list[bpy.types.Object]:
    """The eyes ``build`` made for ``head_obj`` (the character's, for one on a skeleton), left first."""
    head = _mesh_object(head_obj, "head_obj")
    bone = _head_bone(head) if any(isinstance(m, bpy.types.ArmatureModifier) for m in head.modifiers) else None
    eyes = [obj for obj in (head if bone is None else bone[0]).children if _RECORD in obj and obj.type == 'MESH']
    return sorted(eyes, key=lambda eye: str(_eye_record(eye)[1].get("side")))


def follow(eye_obj: bpy.types.Object, head_obj: bpy.types.Object, keys: Sequence[str]) -> list[str]:
    """
    Make an eye move, turn and grow with its opening as the head's shape keys ``keys`` shape it (the sliders of a
    character, not the lids' expressions, which close over the eye): for each that moves the opening, the eye gets a shape
    key of the same name with the opening's own move (its best fit in the opening's plane), driven by the head's.

    :param eye_obj: An eye ``build`` made for the head.
    :param keys: Names of the head's shape keys; ones it has already followed are fitted again.
    :return: The keys the eye follows.
    :raises TypeError: For objects that are not meshes.
    :raises ValueError: For an ``eye_obj`` that ``build`` did not make, or a head without the keys or the opening.
    """
    eye, record = _eye_record(eye_obj)
    head = _mesh_object(head_obj, "head_obj")
    blocks = cast(bpy.types.Mesh, head.data).shape_keys
    held = {} if blocks is None else {block.name: block for block in blocks.key_blocks}
    missing = [key for key in keys if key not in held]
    if missing or blocks is None:
        raise ValueError(f"head_obj: {head.name!r} has no shape keys {', '.join(missing) or 'at all'}")
    ring = _boundary_ring(head, str(record["side"]))
    rest = _co(blocks.reference_key.data)[ring]
    middle = rest.mean(axis=0)
    # Along the opening only: how it moves says nothing of what lies before or behind it.
    toward = np.linalg.pinv(rest - middle, rcond=0.12)
    own = cast(bpy.types.Mesh, eye.data)
    points = _co(own.vertices) - middle
    followed: list[str] = []
    for key in keys:
        shift = _co(held[key].data)[ring] - rest
        if float(np.abs(shift).max()) < _STILL * float(np.ptp(rest, axis=0).max()):
            continue
        shift_by = shift.mean(axis=0)
        moved = points + middle + points @ (toward @ (shift - shift_by)) + shift_by
        if own.shape_keys is None:
            _ = eye.shape_key_add(name="Basis", from_mix=False)
        shapes = cast(bpy.types.Key, own.shape_keys)
        block = shapes.key_blocks.get(key)
        if block is None:
            block = eye.shape_key_add(name=key, from_mix=False)
        block.slider_min, block.slider_max = held[key].slider_min, held[key].slider_max
        block.data.foreach_set("co", moved.astype(np.float32).ravel())
        _ = block.driver_remove("value")
        driver = cast(bpy.types.FCurve, block.driver_add("value")).driver
        assert driver is not None
        driver.type = 'SUM'
        variable = driver.variables.new()
        variable.type = 'SINGLE_PROP'
        target = variable.targets[0]
        target.id_type = 'KEY'
        target.id = blocks
        target.data_path = f'key_blocks["{bpy.utils.escape_identifier(key)}"].value'
        followed.append(key)
    own.update_tag()
    return followed


def _eye_record(eye_obj: object) -> tuple[bpy.types.Object, dict[str, Any]]:
    eye = _mesh_object(eye_obj, "eye_obj")
    raw = eye.get(_RECORD)
    if raw is None or not hasattr(raw, "to_dict"):
        raise ValueError(f"eye_obj: {eye.name!r} is not an eye agent.eyes.build made (it has no {_RECORD})")
    return eye, cast(dict[str, Any], raw.to_dict())


def look(eye_obj: bpy.types.Object, x: float | None = None, y: float | None = None) -> None:
    """
    Turn an eye ``build`` made: set its ``look_x`` (toward the character's left) and/or
    ``look_y`` (up), each -1 to 1, and have Blender re-evaluate its gaze.

    :raises TypeError: If ``eye_obj`` is not a mesh object, or a value is not a number.
    :raises ValueError: If ``eye_obj`` is not an eye ``build`` made, or a value is out of range.
    """
    eye, _ = _eye_record(eye_obj)
    values = {prop: number(value, prop, low=-1.0, high=1.0)
              for prop, value in (("look_x", x), ("look_y", y)) if value is not None}
    for prop, value in values.items():
        eye[prop] = value
    eye.update_tag()


def highlights(eye_obj: bpy.types.Object, spots: Sequence[tuple[float, float, float]] = ((0.64, 0.7, 0.11),), *,
               offset: float = 0.0008) -> bpy.types.Object:
    """
    Highlight cards for an eye ``build`` made: ``<eye>_Highlights``, one square per spot (u, v,
    radius in the eye's texture space, as ``texture`` draws them), ``offset`` in front of the eye
    surface and facing out of it, parented to the eye (they do not follow its gaze). Material
    ``AgentEyeHighlight`` (white emission) and ``agent.toon.setup`` (``draw_over=True``: drawn
    over hair, white in light and shadow, no outline).

    :param offset: Metres in front of the eye surface.
    :raises TypeError: For an argument of the wrong type, naming it.
    :raises ValueError: If ``eye_obj`` is not an eye ``build`` made, or a spot is off the eye.
        Nothing is made then.
    """
    eye, record = _eye_record(eye_obj)
    found = _spots(spots, "spots")
    if not found:
        raise ValueError("spots: give at least one (u, v, radius)")
    gap = number(offset, "offset", low=0.0, high=0.01, above=True)
    centre, normal = np.array(record["centre"]), np.array(record["normal"])
    u_axis, v_axis, metres = np.array(record["u"]), np.array(record["v"]), float(record["metres"])
    mesh = cast(bpy.types.Mesh, eye.data)
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    mesh.calc_loop_triangles()
    tris = np.zeros(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tris)
    owners = np.zeros(len(mesh.loop_triangles), dtype=np.int32)
    mesh.loop_triangles.foreach_get("polygon_index", owners)
    # The skirt behind the lids is not the eye's face: a spot off the opening is off the eye.
    front = owners < len(mesh.polygons) - int(record.get("skirt_faces", 0))
    tree = BVHTree.FromPolygons(co.reshape(-1, 3).tolist(), tris.reshape(-1, 3)[front].tolist(), all_triangles=True)
    points: list[npt.NDArray[np.float64]] = []
    faces: list[tuple[int, ...]] = []
    for su, sv, radius in found:
        aim = centre + (su - 0.5) * metres * u_axis + (sv - 0.5) * metres * v_axis
        location, _, _, _ = tree.ray_cast(Vector((aim + normal * 0.1).tolist()), Vector((-normal).tolist()))
        if location is None:
            raise ValueError(f"spots: ({su:g}, {sv:g}) is off the eye {eye.name!r}")
        middle = np.array(location, dtype=np.float64) + normal * gap
        half = radius * metres
        start = len(points)
        points += [middle + half * (a * u_axis + b * v_axis) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        faces.append((start, start + 1, start + 2, start + 3))
    before = _new_ids()
    try:
        cards = bpy.data.meshes.new(f"{eye.name}_Highlights")
        cards.from_pydata([p.tolist() for p in points], [], faces)
        cards.validate()
        layer = cards.uv_layers.new(name=_UV_MAP)
        assert layer is not None
        layer.uv.foreach_set("vector", [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0] * len(faces))
        material = bpy.data.materials.new("AgentEyeHighlight")
        material.use_nodes = True
        node_tree = material.node_tree
        assert node_tree is not None
        shader = next(node for node in node_tree.nodes if node.type == 'BSDF_PRINCIPLED')
        cast(Any, shader.inputs["Base Color"]).default_value = (1.0, 1.0, 1.0, 1.0)
        cast(Any, shader.inputs["Emission Color"]).default_value = (1.0, 1.0, 1.0, 1.0)
        cast(Any, shader.inputs["Emission Strength"]).default_value = 1.0
        cards.materials.append(material)
        obj = bpy.data.objects.new(cards.name, cards)
        for collection in list(eye.users_collection) or [bpy.context.scene.collection]:
            collection.objects.link(obj)
        obj.parent = eye
        obj.matrix_parent_inverse = Matrix.Identity(4)
        obj.matrix_basis = Matrix.Identity(4)
        _ = toon_setup(obj, base_color=(1.0, 1.0, 1.0, 1.0), shadow_tint=(1.0, 1.0, 1.0, 1.0), draw_over=True,
                       outline_width=0.0)
    except BaseException:
        _undo_new(before)
        raise
    return obj
