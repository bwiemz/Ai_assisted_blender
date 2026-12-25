# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The picture as a game would show it (``look``'s mode LIT): a sun that casts shadows, light from the sky in them,
corners that darken, air that takes the colour out of what is far, and a glow round what is bright.

``agent.toon`` says how a thing itself is shaded; what has no toon look is painted in two soft tones. The light is a
record of the scene's (``light_of``), set by the step ``light`` of ``agent.hand.do`` (``_light``).
"""

from __future__ import annotations

__all__ = ("KEY", "Light", "light_of", "lit")

import dataclasses
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._eye import Sight, View, by_part, shadow_maps
from ._paint import in_pieces
from ._picture import (
    BACKGROUND,
    Picture,
    blurred,
    edge_lines,
    encoded,
    hollows,
    seen_base,
    seen_values,
)
from ._sky import behind, sky_towards
from ._water import WATER, mirrored
from ._work import linear

if TYPE_CHECKING:
    from ..toon import ToonSettings

Floats = npt.NDArray[np.float64]
Floats32 = npt.NDArray[np.float32]
Bools = npt.NDArray[np.bool_]

#: The scene's custom property with its light, as JSON.
KEY = "agent_hand_light"
_MAP = 2048  # texels: how wide a picture of what the sun sees is
_CASCADES = 4
_LOOKS = 28  # places round each, to see how much of them the sun reaches
_ROUNDED = 0.007  # of the picture's height: how wide the brush is that shadows are drawn with
_CORNER = np.array((0.42, 0.34, 0.5))  # what is left of the light in a deep corner: a warm violet, never grey


@dataclass(frozen=True)
class Light:
    """What a scene is lit by. Colours are as displayed (sRGB)."""

    #: Toward the sun, in the world.
    toward: tuple[float, float, float] = (0.4, -0.6, 0.7)
    sun: tuple[float, float, float] = (1.0, 0.97, 0.91)
    #: How bright the sunlit side is.
    strength: float = 1.0
    #: What is left of a colour in the shade.
    shade: tuple[float, float, float] = (0.66, 0.66, 0.82)
    #: Metres at which the air has taken half of a colour; None for clear air.
    haze: float | None = None
    #: The colour of the air; None for the sky's at the horizon.
    haze_colour: tuple[float, float, float] | None = None
    glow: float = 0.25
    #: How much stronger all colours are in the end, as games grade their pictures.
    vivid: float = 0.0

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self))


def light_from(kept: str) -> Light:
    """A light as it was written down."""
    given = cast("dict[str, Any]", json.loads(kept))
    return cast(Any, Light)(**{key: tuple(cast("list[Any]", value)) if isinstance(value, list) else value for key, value in given.items()})


def light_of(scene: bpy.types.Scene | None) -> Light:
    """The light a scene is looked at in: as set by hand, else its sun, else as the toon look starts."""
    kept = None if scene is None else scene.get(KEY)
    if isinstance(kept, str):
        try:
            return light_from(kept)
        except (TypeError, ValueError):
            pass
    from .. import toon

    return Light(toward=toon._toon_light_direction())  # pyright: ignore[reportPrivateUsage]


# -- Shadows --------------------------------------------------------------------------------------


def _basis(toward: Floats) -> Floats:
    """Rows: across, up and toward the sun."""
    up = np.array((0.0, 0.0, 1.0)) if abs(toward[2]) < 0.95 else np.array((0.0, 1.0, 0.0))
    right = np.cross(up, toward)
    right /= np.linalg.norm(right)
    return np.stack([right, np.cross(toward, right), toward])


def _shadowed(sight: Sight, places: Floats, normals: Floats, away: Floats, toward: Floats, only: Any) -> Floats32:
    """How much of the sun each place gets, 0 to 1. The nearer, the finer: what is seen is parted by how far off it is, and
    each part has a picture from the sun of its own."""
    out = np.ones(len(places), dtype=np.float32)
    basis = _basis(toward)
    slope = np.clip(normals @ toward, 0.0, 1.0)
    faced = slope > 0.02  # what is turned away is in the shade anyway
    out[~faced] = 0.0
    if not faced.any():
        return out
    ranges = np.zeros(len(places), dtype=np.int8)
    if sight.view.perspective:
        nearest = max(float(np.quantile(away[faced][::37], 0.01)), 1e-3)
        ranges = np.clip(np.floor(np.log(np.maximum(away / nearest, 1.0)) / math.log(4.0)), 0, _CASCADES - 1).astype(np.int8)
    chosen: list[tuple[Any, Floats, Floats, float]] = []
    for k in range(_CASCADES):
        here = np.flatnonzero(faced & (ranges == k))
        if not len(here):
            continue
        flat = places[here] @ basis.T
        low, high = flat.min(axis=0), flat.max(axis=0)
        centre, half = 0.5 * (low + high), 0.5 * float((high - low)[:2].max()) * 1.02 + 1e-4
        chosen.append((here, flat, centre, half))
    maps = shadow_maps([(basis, centre, half) for _here, _flat, centre, half in chosen], _MAP, only)
    for (here, flat, centre, half), depth in zip(chosen, maps, strict=True):
        texel = 2.0 * half / _MAP
        # Off the surface by a texel or two, so that nothing shades itself.
        ways = normals[here] @ basis.T
        lifted = flat + ways * (1.6 * texel * (1.0 + 1.5 * np.sqrt(1.0 - slope[here] ** 2)))[:, None]
        x = (lifted[:, 0] - centre[0]) / texel + 0.5 * _MAP - 0.5
        y = (lifted[:, 1] - centre[1]) / texel + 0.5 * _MAP - 0.5
        height = (lifted[:, 2] + 0.6 * texel).astype(np.float32)
        reach = _ROUNDED * sight.view.height * sight.view.pixel_size(1.0) * (away[here] if sight.view.perspective else np.ones(len(here))) / texel
        falls = np.clip(-ways[:, :2] / np.maximum(ways[:, [2]], 0.2), -3.0, 3.0) * texel  # how much higher the surface is, a texel on
        out[here] = _drawn(depth, x.astype(np.float32), y.astype(np.float32), height, reach.astype(np.float32), falls.astype(np.float32), texel)
    return out


def _drawn(depth: Floats32, x: Floats32, y: Floats32, height: Floats32, reach: Floats32, falls: Floats32, texel: float) -> Floats32:
    """Shadows as they are drawn: their borders are as smooth as a brush of ``reach`` texels leaves them, and what is smaller than
    that is not there. A place is lit when more than half of what lies round it sees the sun."""
    size, flat = depth.shape[0], depth.reshape(-1)
    out = np.empty(len(x), dtype=np.float32)
    turn, far = np.arange(_LOOKS) * 2.39996, np.sqrt((np.arange(_LOOKS) + 0.5) / _LOOKS)
    ways = np.column_stack([np.cos(turn) * far, np.sin(turn) * far]).astype(np.float32)

    def part(here: slice) -> None:
        wide = np.maximum(reach[here], 1.5)
        total = np.zeros(len(wide), dtype=np.float32)
        at, up, high, fall = x[here] + np.float32(0.5), y[here] + np.float32(0.5), height[here], falls[here]
        for one, two in ways:
            across, along = one * wide, two * wide
            index = np.clip((up + along).astype(np.int32), 0, size - 1) * size + np.clip((at + across).astype(np.int32), 0, size - 1)
            total += flat[index] <= high + fall[:, 0] * across + fall[:, 1] * along + np.float32(0.12 * texel) * wide
        out[here] = _step(0.38, 0.62, total / np.float32(_LOOKS))

    _ = in_pieces(len(x), part, 60_000)
    return out


# -- Shading --------------------------------------------------------------------------------------


def _step(low: Any, high: Any, x: Any) -> Any:
    t = np.clip((x - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _toon_part(sight: Sight, k: int, own: ToonSettings, spots: Any, base: Floats, normals: Floats, viewer: Floats,
               toward: Floats, sunlit: Floats32) -> tuple[Floats, Floats, Any]:
    """A thing with a toon look, by ``agent.toon``'s formulas: its colour in the light, what of it is lit, and what is its face."""
    from .. import toon

    rows, columns, triangle = spots
    count = len(rows)
    ilm = seen_values(sight, k, own.ilm, own.uv_map, rows, columns, triangle)
    threshold = np.full(count, 0.5) if ilm is None else ilm[:, 1]
    soft = max(own.shadow_softness, 1e-4)
    turned = np.einsum("nk,k->n", normals, toward)
    bright = _step(threshold - soft, threshold + soft, 0.5 * turned + 0.5)
    cast_on = sunlit.astype(np.float64)
    face = np.zeros(count, dtype=bool)
    if own.sdf is not None and own.face_group is not None:
        table = sight.table(k)
        weights = table.extra.faces.get(toon.FACE_ATTRIBUTE)
        matrix = sight.parts[k].matrix[:3, :3]
        if weights is not None:
            face = weights[table.verts[triangle]].mean(axis=1) > 0.5
            forward = matrix @ np.array(own.forward)
            forward /= np.linalg.norm(forward)
            left = np.cross(matrix @ np.array(own.up), forward)
            left /= np.linalg.norm(left)
            along, across = float(toward @ forward), float(toward @ left)
            theta = math.atan2(abs(across), along) / math.pi
            axis = 0.5 if own.sdf_mirror_u is None else own.sdf_mirror_u
            values = seen_values(sight, k, own.sdf, own.uv_map, rows, columns, triangle, mirrored=None if across > 0.0 else axis)
            if values is not None:
                bright = np.where(face, _step(theta - soft, theta + soft, values[:, 0]), bright)
                # Hair and a hat cast on a face, but a face does not on itself.
                cast_on = np.where(face & (turned < 0.35), 1.0, cast_on)
    shade = seen_values(sight, k, own.hair_shadow, own.uv_map, rows, columns, triangle)
    if shade is not None:
        bright = bright * shade[:, 0]
    bright = np.minimum(bright, cast_on)
    colour = base
    if own.ramp_tints and ilm is not None:
        tints = np.array([tint[:3] for tint in own.ramp_tints])
        pick = np.floor(ilm[:, 3] * (len(tints) - 1) + 0.5).astype(np.int64)
        colour = base * tints[np.clip(pick, 0, len(tints) - 1)]
    tint = np.array(own.shadow_tint[:3])
    out = colour * (tint + (1.0 - tint) * bright[:, None])
    if ilm is not None:
        half = toward + viewer
        half /= np.maximum(np.linalg.norm(half, axis=1), 1e-12)[:, None]
        sharp = np.einsum("nk,nk->n", normals, half)
        out += (ilm[:, 0] * _step(1.0 - own.specular_size - 0.004, 1.0 - own.specular_size + 0.004, sharp) * (0.35 + 0.65 * cast_on))[:, None]
    if own.rim > 0.0:
        out += (_step(0.55, 0.75, 1.0 - np.einsum("nk,nk->n", normals, viewer)) * bright * own.rim)[:, None] * colour
    if own.highlight is not None:
        ring = seen_values(sight, k, own.highlight, own.highlight_uv, rows, columns, triangle)
        if ring is not None:
            out += (ring[:, 0] * bright)[:, None]
    return out, bright, face


def _air(view: View, places: Floats, colours: Floats, light: Light, toward: Floats) -> Floats:
    """What the air between leaves of colours, and puts to them: more of it far off and low down."""
    assert light.haze is not None
    way = places - view.eye
    far = np.linalg.norm(way, axis=1)
    way /= np.maximum(far, 1e-9)[:, None]
    thick = np.exp(-np.clip(places[:, 2] - view.eye[2], 0.0, None) / (1.2 * light.haze))
    taken = 1.0 - np.exp2(-far / light.haze * thick)
    colour = sky_towards(way) if light.haze_colour is None else None
    air = linear(np.array(light.haze_colour or (0.72, 0.82, 0.93))) if colour is None else linear(colour)
    toward_sun = np.clip(way @ toward, 0.0, 1.0) ** 6
    air = air + (0.35 * toward_sun)[:, None] * linear(np.array(light.sun))
    return colours + taken[:, None] * (air - colours)


def _glow(picture: Floats32, much: float) -> Floats32:
    """Light that spills from what is bright onto what is round it."""
    bright = np.clip(picture - 0.82, 0.0, 1.5)
    small = bright[::2, ::2]
    out = np.zeros_like(picture)
    for reach, share in ((3, 0.45), (9, 0.35), (27, 0.2)):
        wide = max(1, round(reach * max(picture.shape[:2]) / 2560))
        soft = blurred(blurred(small, wide), wide)
        out += share * np.repeat(np.repeat(soft, 2, axis=0), 2, axis=1)[:out.shape[0], :out.shape[1]]
    return (picture + much * 2.0 * out).astype(np.float32)


def lit(sight: Sight, only: Any, *, light: Sequence[float] | None = None) -> Picture:
    """What a view shows, in the light of its scene, top row first."""
    from .. import toon

    view = sight.view
    given = light_of(bpy.context.scene)
    toward = np.array(given.toward if light is None else light, dtype=np.float64)
    toward /= np.linalg.norm(toward)
    top = np.empty((view.height, view.width, 4), dtype=np.float32)
    top[...] = (*BACKGROUND, 1.0)
    covered = sight.part >= 0
    if view.perspective:
        behind(top, view, covered)
    top[..., :3] = linear(top[..., :3].astype(np.float64))
    if covered.any():
        rows, columns = np.nonzero(covered)
        part, _face, places, normals = sight.at(rows, columns)
        viewer = view.eye - places if view.perspective else np.broadcast_to(-view.direction, places.shape).copy()
        away = np.linalg.norm(viewer, axis=1)
        viewer /= np.maximum(away, 1e-9)[:, None]
        backs = np.einsum("nk,nk->n", normals, viewer) < -0.2
        normals = np.where(backs[:, None], -normals, normals)
        base = linear(seen_base(sight, rows, columns, smooth=True))
        sunlit = _shadowed(sight, places, normals, away, toward, only)
        sun = linear(np.array(given.sun)) * given.strength
        shade = linear(np.array(given.shade))
        corner = np.clip(1.6 * hollows(sight, covered)[rows, columns], 0.0, 1.0)[:, None]
        # What has no look of its own: two soft tones, the shade bluer above and warmer below.
        bright = np.minimum(_step(0.44, 0.7, 0.5 * (normals @ toward) + 0.5), sunlit)[:, None]
        up = (0.5 + 0.5 * normals[:, 2])[:, None]
        filled = shade * (0.78 + 0.34 * up)
        colours = base * (filled + (sun - filled) * bright)
        triangles = sight.triangle[rows, columns]
        for k, here in by_part(part):
            own = toon.settings_of(sight.parts[k].owner)
            if own is None:
                continue
            found, is_lit, face = _toon_part(sight, k, own, (rows[here], columns[here], triangles[here]), base[here], normals[here], viewer[here],
                                             toward, sunlit[here])
            if min(own.shadow_tint[:3]) > 0.999:  # it shines of itself: neither sun nor corners change it
                colours[here] = found
                corner[here] = 0.0
                continue
            colours[here] = found * (1.0 + (sun - 1.0) * is_lit[:, None])
            corner[here[face]] *= 0.2  # a face stays clean: its form is in its own shadow and lines
        colours *= 1.0 + (_CORNER - 1.0) * corner * (0.75 - 0.4 * bright)
        if view.perspective and given.haze is not None:
            colours = _air(view, places, colours, given, toward)
        top[rows, columns, :3] = colours
        wet = np.array([WATER in entry.owner for entry in sight.parts])
        if wet.any() and (here := np.flatnonzero(wet[part])).size:
            colours[here] = mirrored(sight, top, rows[here], columns[here], places[here], colours[here], toward)
            top[rows[here], columns[here], :3] = colours[here]
        looks = [toon.settings_of(entry.owner) for entry in sight.parts]
        ink = np.array([(0.0, 0.0, 0.0) if own is None else own.outline_color[:3] for own in looks])
        edge_lines(sight, top, covered, places, normals, ink, [0.0 if own is None else own.outline_width for own in looks])
    out = _glow(top[..., :3], given.glow) if given.glow > 0.0 else top[..., :3]
    if given.vivid > 0.0:
        grey = (out @ np.array((0.2126, 0.7152, 0.0722), dtype=np.float32))[..., None]
        out = np.maximum(grey + (1.0 + 0.8 * given.vivid) * (out - grey), 0.0)
    # A soft shoulder: what is brighter than the screen can show keeps its colour.
    out = np.where(out > 0.75, 0.75 + 0.25 * (1.0 - np.exp(-(out - 0.75) / 0.25)), out)
    top[..., :3] = encoded(out)
    return top


def halved(picture: Picture) -> Picture:
    """A picture at half its size, each pixel the mean of four."""
    tall, wide = picture.shape[0] // 2, picture.shape[1] // 2
    rgb = linear(picture[:2 * tall, :2 * wide, :3].astype(np.float64)).reshape(tall, 2, wide, 2, 3).mean(axis=(1, 3))
    out = np.ones((tall, wide, 4), dtype=np.float32)
    out[..., :3] = encoded(rgb)
    return out
