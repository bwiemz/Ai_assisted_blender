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
from mathutils.kdtree import KDTree

from .._eye import Ints, Sight, View, by_part, see, shadow_maps
from ._eyes import place_at
from ._mist import layers_of, misty, shafts
from ._paint import in_pieces, noise_at
from ._picture import (
    BACKGROUND,
    Picture,
    blurred,
    edge_lines,
    encoded,
    hollows,
    seen_base,
    seen_values,
    skin,
    whole_skin,
)
from ._relief import chipped
from ._sky import FAR, behind, sky_towards
from ._water import (
    BANK,
    FALLING,
    MIST,
    WATER,
    foam_on,
    into,
    mirrored,
    under_water,
    washed,
)
from ._work import CAST_ON, FINISHED, GROWN, HEWN, LOCK, SHEER, linear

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
_GLOWS = 0.45  # how strong the light of a glowing sky is at a ``fill`` of 1
_ON_WATER = 0.3  # of a shadow, how much shows on water
#: How deep into leaves the sun is asked for, in shares of how deep it shines: between these it fades.
_INTO = (0.25, 0.6, 1.0)
_ON_TOP = 1.9  # doublings: how much lighter a clump of leaves in the shade is above than at its side
_INNER_EDGE = 0.15  # of the line of light at an edge: what is left of it where the next thing stands close behind
_WORKED_THROUGH = 0.13  # of the sun: what reaches the shade of leaves through them
_MASSED = 0.3  # of how deep it shines: how wide the brush is their shade is drawn with. Leaf by leaf it would be a speckle
_ROUNDED = 0.007  # of the picture's height: how wide the brush is that shadows are drawn with
_BAND = 0.012  # of how far a thing reaches from end to end: how wide a band of light at its edge may be
_UNEVEN = 0.05  # of the same: how long it is broad, before it gets thin again
_BOUND_HUE = 0.4  # of the hue of a scene's shade, how much a figure takes on with it: all of it, and white cloth is blue
_BOUND_DEEP = 0.66  # and what is left of its light there besides
_BOUND_GREY = 0.3  # how much of its colours' strength it loses there
_UNDERFOOT = 0.05  # of a figure's height: how far round its feet the ground is darker
_GREY = np.array((0.2126, 0.7152, 0.0722))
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
    #: What share of the land lies in the shadow of clouds, how wide one is in metres, and which of their patterns.
    clouds: float = 0.0
    cloud_size: float = 60.0
    #: How much of the sun a cloud takes from the land under it, 0 to 1.
    cloud_dark: float = 0.8
    cloud_seed: int = 0
    #: Places in the world, each with how far round it: there the clouds let the sun through, or there one stands before it.
    sunlit: tuple[tuple[float, float, float, float], ...] = ()
    shaded: tuple[tuple[float, float, float, float], ...] = ()
    #: How strongly light streams from a sun in the picture past what stands before it.
    beams: float = 0.0
    #: How bright the edges are that a sun in front of the viewer catches.
    rim: float = 0.0
    #: How wide they are: 1 is a line, 3 a band.
    rim_width: float = 1.0
    #: How much of this shade lies on what has a toon look, which otherwise knows its own alone, 0 to 1. With 1 it is a third deeper too.
    bind: float = 0.0
    #: Which way the brighter side of the sky lies for what stands in the shade, and how much brighter it is; None for the sun's side,
    #: and then for hewn stone only.
    fill: tuple[float, float, float] | None = None
    fill_much: float = 0.0
    #: The colour of a bright part of the sky on that side, as after the sun is down or before it: its light is added in the shade, on what
    #: faces it, and what does not stays dark; None for a sky of one colour.
    fill_colour: tuple[float, float, float] | None = None
    #: Mists that lie in low places, one row each: see ``_mist``.
    mist: tuple[Any, ...] = ()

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


def _shadowed(sight: Sight, places: Floats, normals: Floats, away: Floats, toward: Floats, only: Any,
              sheer: Floats | None = None) -> tuple[Floats32, Floats32]:
    """How much of the sun each place gets, 0 to 1, and how much of it what is no leaf leaves to what grows. The nearer, the finer: what is
    seen is parted by how far off it is, and each part has a picture from the sun of its own. ``sheer``: how deep the sun shines into each."""
    out, open_ = np.ones(len(places), dtype=np.float32), np.ones(len(places), dtype=np.float32)
    basis = _basis(toward)
    slope = np.clip(normals @ toward, 0.0, 1.0)
    faced = slope > 0.02  # what is turned away is in the shade anyway
    out[~faced] = 0.0
    if not faced.any():
        return out, open_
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
    squares = [(basis, centre, half) for _here, _flat, centre, half in chosen]
    maps = shadow_maps(squares, _MAP, only)
    grows = [sheer is not None and bool((sheer[here] > 0.0).any()) for here, _flat, _centre, _half in chosen]
    solid = iter(shadow_maps([square for square, any_ in zip(squares, grows, strict=True) if any_], _MAP, _solid(only)) if any(grows) else ())
    for (here, flat, centre, half), depth, any_ in zip(chosen, maps, grows, strict=True):
        texel = 2.0 * half / _MAP
        # Off the surface by a texel or two, so that nothing shades itself.
        ways = normals[here] @ basis.T
        lifted = flat + ways * (1.6 * texel * (1.0 + 1.5 * np.sqrt(1.0 - slope[here] ** 2)))[:, None]
        x = (lifted[:, 0] - centre[0]) / texel + 0.5 * _MAP - 0.5
        y = (lifted[:, 1] - centre[1]) / texel + 0.5 * _MAP - 0.5
        height = (lifted[:, 2] + 0.6 * texel).astype(np.float32)
        reach = _ROUNDED * sight.view.height * sight.view.pixel_size(1.0) * (away[here] if sight.view.perspective else np.ones(len(here))) / texel
        falls = np.clip(-ways[:, :2] / np.maximum(ways[:, [2]], 0.2), -3.0, 3.0) * texel  # how much higher the surface is, a texel on
        spots = (x.astype(np.float32), y.astype(np.float32))
        out[here] = _drawn(depth, *spots, height, reach.astype(np.float32), falls.astype(np.float32), texel)
        if sheer is not None and any_:
            grown = np.flatnonzero(sheer[here] > 0.0)
            # Leaves over it take of the sun as they lie deeper over it, and no more than that.
            deep = sheer[here][grown]
            wide = np.maximum(reach[grown], _MASSED * deep / texel).astype(np.float32)
            total = np.zeros(len(grown), dtype=np.float32)
            for k, share in enumerate(_INTO):
                total += _drawn(depth, spots[0][grown], spots[1][grown], (height[grown] + share * deep).astype(np.float32), wide, np.zeros((len(grown), 2), dtype=np.float32), texel,
                                turned=0.8 * k, soft=0.3)
            # What is no leaf takes all of it, right from where it stands: a foot in the grass, a stone, a trunk.
            open_[here[grown]] = whole = _drawn(next(solid), spots[0][grown], spots[1][grown], height[grown], reach[grown].astype(np.float32), falls[grown].astype(np.float32), texel)
            out[here[grown]] = np.minimum(total / len(_INTO), whole)
    return out, open_


def _solid(only: Any) -> set[int]:
    """What the sun does not shine into, as ``shadow_maps`` wants it: neither leaves nor the form that they grow on."""
    scene = bpy.context.scene
    assert scene is not None
    out = {obj.session_uid for obj in scene.objects
           if not isinstance(obj.data, bpy.types.Mesh) or (SHEER not in obj.data.attributes and GROWN not in obj.data)}
    return out if only is None else out & set(only)


def _clouded(places: Floats, toward: Floats, light: Light) -> Floats32:
    """How much of the sun the clouds leave each place, 0 to 1: large soft shapes on the land, that part a wide green."""
    slant = toward[:2] / max(float(toward[2]), 0.15)
    ground = places[:, :2] - places[:, [2]] * slant
    flat = np.column_stack([ground, np.zeros(len(ground))]) / light.cloud_size
    form = 0.7 * noise_at(flat, 7000 + light.cloud_seed) + 0.3 * noise_at(2.7 * flat, 7100 + light.cloud_seed)
    edge = 0.5 + 0.42 * (0.5 - light.clouds)
    if light.clouds <= 0.0:
        form = np.full(len(ground), edge - 0.3)
    for spots, level in ((light.shaded, edge + 0.3), (light.sunlit, edge - 0.3)):
        for k, (x, y, z, wide) in enumerate(spots):
            off = np.linalg.norm(ground - (np.array((x, y)) - z * slant), axis=1) / wide
            near = np.flatnonzero(off < 4.0)
            # No lamp's round spot: here and there its border runs out to more than twice as far.
            here = np.column_stack([ground[near], np.zeros(len(near))]) / wide
            torn = 0.7 * noise_at(1.3 * here, 7200 + light.cloud_seed + k) + 0.3 * noise_at(4.0 * here, 7300 + light.cloud_seed + k)
            form[near] += (level - form[near]) * _step(1.45, 0.85, off[near] * (1.0 - 0.62 * np.clip((torn - 0.36) / 0.28, 0.0, 1.0)))
    return (1.0 - light.cloud_dark * _step(edge - 0.035, edge + 0.035, form)).astype(np.float32)


def _on_the_curve(sight: Sight, rows: Any, columns: Any, part: Any, places: Floats, backs: Bools) -> Floats:
    """The places on the rounded form that each thing's normals stand for, and not on its flat faces: those would lie in the
    shadow of one another, and tear the border of a coarse form's shade into triangles."""
    out = places.copy()
    for k, here in by_part(part):
        table, matrix = sight.table(k), sight.parts[k].matrix
        triangle = sight.triangle[rows[here], columns[here]]
        b = sight.weights[rows[here], columns[here]].astype(np.float64)
        turn = np.linalg.pinv(matrix[:3, :3])
        for j, weight in enumerate((1.0 - b[:, 0] - b[:, 1], b[:, 0], b[:, 1])):
            corner = table.positions[table.verts[triangle, j]].astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
            normal = table.corners[triangle, j].astype(np.float64) @ turn
            normal *= np.where(backs[here], -1.0, 1.0)[:, None] / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
            below = np.maximum(-np.einsum("nk,nk->n", places[here] - corner, normal), 0.0)
            out[here] += (0.5 * weight * below)[:, None] * normal  # on a ball these add up to twice what it lacks
    return out


def _drawn(depth: Floats32, x: Floats32, y: Floats32, height: Floats32, reach: Floats32, falls: Floats32, texel: float, *, turned: float = 0.0, soft: float = 0.12) -> Floats32:
    """Shadows as they are drawn: their borders are as smooth as a brush of ``reach`` texels leaves them, and what is smaller than
    that is not there. A place is lit when more than half of what lies round it sees the sun; ``soft`` is how far from half that fades,
    and ``turned`` how far round, in radians, the looks begin."""
    size, flat = depth.shape[0], depth.reshape(-1)
    out = np.empty(len(x), dtype=np.float32)
    turn, far = np.arange(_LOOKS) * 2.39996 + turned, np.sqrt((np.arange(_LOOKS) + 0.5) / _LOOKS)
    ways = np.column_stack([np.cos(turn) * far, np.sin(turn) * far]).astype(np.float32)

    def part(here: slice) -> None:
        wide = np.maximum(reach[here], 1.5)
        total = np.zeros(len(wide), dtype=np.float32)
        at, up, high, fall = x[here] + np.float32(0.5), y[here] + np.float32(0.5), height[here], falls[here]
        for one, two in ways:
            across, along = one * wide, two * wide
            index = np.clip((up + along).astype(np.int32), 0, size - 1) * size + np.clip((at + across).astype(np.int32), 0, size - 1)
            total += flat[index] <= high + fall[:, 0] * across + fall[:, 1] * along + np.float32(0.12 * texel) * wide
        out[here] = _step(0.5 - soft, 0.5 + soft, total / np.float32(_LOOKS))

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
            face = weights[table.verts[triangle]].min(axis=1) > 0.5  # wholly: by halves its border would be a saw
            forward = matrix @ np.array(own.forward)
            forward /= np.linalg.norm(forward)
            up = matrix @ np.array(own.up)
            up /= np.linalg.norm(up)
            left = np.cross(up, forward)
            left /= np.linalg.norm(left)
            along, across = float(toward @ forward), float(toward @ left)
            theta = math.atan2(abs(across), along) / math.pi
            axis = 0.5 if own.sdf_mirror_u is None else own.sdf_mirror_u
            values = seen_values(sight, k, own.sdf, own.uv_map, rows, columns, triangle, mirrored=None if across > 0.0 else axis)
            if values is not None:
                on_face = _step(theta - soft, theta + soft, values[:, 0])
                if float(toward @ up) > 0.0:  # the map knows of light from the side alone, and what a jaw has under it no light from above reaches
                    on_face = np.minimum(on_face, _step(-0.62, -0.52, normals @ up))
                bright = np.where(face, on_face, bright)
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


def _shone_through(base: Floats, normals: Floats, toward: Floats, sunlit: Any, sun: Floats, filled: Floats, free: Any) -> Floats:
    """The colours of leaves and grass: the side turned from the sun glows with the light that comes through, yellower and fuller than
    what is thrown back, and in the shade is the green light of the leaves about. There too each clump is light and warm above, on the
    sun's side most, and dark and cool beneath: a crown whose shade is one tone is a dark middle in a bright outline. ``free``: how much of
    the sun the clouds and what is no leaf leave it. Where that is nothing, none comes through from leaf to leaf either, and its top is no
    lighter than the sky makes it: else the shadow of a tree on a meadow is as bright as the meadow."""
    over = toward * (0.55, 0.55, 0.0) + (0.0, 0.0, 0.85)
    turned = normals @ (over / np.linalg.norm(over))
    tone = np.clip(np.exp2(_ON_TOP * (turned - 0.35)), 0.35, 1.7)[:, None]
    # Of the sun a little comes through all of it, from leaf to leaf, or the shade of a crown is black.
    left = np.asarray(free, dtype=np.float64)[:, None]
    tone = np.minimum(tone, 1.0) + left * np.maximum(tone - 1.0, 0.0)
    filled = tone * (filled * (1.0 + turned[:, None] * (0.16, 0.05, -0.16)) + left * _WORKED_THROUGH * sun * (1.0, 1.0, 0.5))
    lit_ = np.asarray(sunlit, dtype=np.float64)
    faced = _step(0.34, 0.8, 0.5 * (normals @ toward) + 0.5)
    back, through = (faced * lit_)[:, None], ((1.0 - faced) * lit_)[:, None]
    full = np.maximum(base + 0.2 * (base - base.mean(axis=1, keepdims=True)), 0.0) * (1.0, 1.0, 0.62)
    return base * (filled * (1.16, 1.14, 0.72) * (1.0 - 0.5 * through - back) + sun * back) + 0.8 * full * sun * through


def _open_sky(normals: Floats, toward: Floats, light: Light, hard: Any = 1.0) -> Floats:
    """How much more or less light a place in the shade gets from the sky the way it faces, a colour each: from above more than from
    below, and more and warmer from the brighter side of the sky. Without it stone in the shade is one flat shape. What grows lets
    light through, and so is ``hard`` by halves."""
    if light.fill is None or light.fill_much <= 0.0:
        level = toward * (1.0, 1.0, 0.0)
        level /= max(float(np.linalg.norm(level)), 1e-6)
        side = (normals @ level) * (1.0 - 0.6 * max(float(toward[2]), 0.0))  # the higher the sun, the more alike are all sides
        return (0.72 + 0.46 * (0.5 + 0.5 * normals[:, 2]))[:, None] * (1.0 + 0.42 * side[:, None] * (1.15, 1.0, 0.75))
    # A plane turned to it is plainly light, one turned from it plainly dark, and those between are nearer to the one or the other.
    side = normals @ np.array(light.fill)
    side = 0.6 * side + 0.4 * np.tanh(3.0 * side)
    much = light.fill_much * hard
    warm, cool = np.array((1.16, 1.0, 0.76)), np.array((0.9, 1.0, 1.12))
    high = np.clip(normals[:, 2], -1.0, 1.0)
    tone = np.exp2(much * (1.6 * side + 0.3 * high) - 0.1 * much)[:, None]
    tone = tone * (1.0 + np.broadcast_to(much, side.shape)[:, None] * np.where(side[:, None] > 0.0, side[:, None] * (warm - 1.0), -side[:, None] * (cool - 1.0)))
    if light.fill_colour is None:
        return tone
    # A glow is wide, so planes a little past it still have some; what plainly faces it steps clear of what does not.
    turned = normals @ np.array(light.fill)
    lit_ = np.clip((turned + 0.25) / 1.25, 0.0, 1.0)
    lit_ = (0.55 * lit_ + 0.45 * np.clip((turned - 0.12) / 0.3, 0.0, 1.0) * np.sqrt(lit_))[:, None]
    hard_ = np.broadcast_to(hard, side.shape)[:, None]
    own = linear(np.array(light.fill_colour)) / np.maximum(linear(np.array(light.shade)), 0.02)
    return tone * (1.0 - 0.25 * hard_ * (1.0 - lit_)) + _GLOWS * light.fill_much * hard_ * lit_ * own


def _broken(sight: Sight, part: Any, places: Floats, normals: Floats, depth: Any) -> Floats:
    """The normals at places, with the chips of hewn stone in them."""
    view = sight.view
    out = normals
    for k, here in by_part(part):
        owner = cast(Any, sight.parts[k].owner)
        if owner.get(FINISHED) != "ROCK" or HEWN not in owner.data:
            continue
        if out is normals:
            out = normals.copy()
        pixel = np.asarray(depth, dtype=np.float64)[here] * view.pixel_size(1.0) if view.perspective else np.full(len(here), view.pixel_size(1.0))
        out[here] = chipped(places[here], normals[here], float(owner.data[HEWN]), pixel)
    return out


def _sheer(sight: Sight, rows: Any, columns: Any, part: Any) -> Floats | None:
    """How many metres deep the sun shines into what is seen at pixels; None if it does into nothing."""
    out: Floats | None = None
    for k, here in by_part(part):
        table = sight.table(k)
        values = table.extra.sheer
        if values is None:
            continue
        out = np.zeros(len(part)) if out is None else out
        size = abs(float(np.linalg.det(sight.parts[k].matrix[:3, :3]))) ** (1.0 / 3.0)
        out[here] = size * values[table.verts[sight.triangle[rows[here], columns[here]]]].min(axis=1)
    return out


def _is_worn(owner: Any) -> bool:
    """Whether a thing is of the kind figures wear or are made of, whose shade is kept clean."""
    return owner.get(FINISHED, "ROCK") != "ROCK"


def _underfoot(sight: Sight, stands: Bools, part: Ints, places: Floats) -> Floats32:
    """How much each place lies under what a figure is or wears, 0 to 1: the ground is darkest where a foot meets it, whatever the sun
    does. ``stands``: of each part, whether it is of a figure. How far it reaches is a share of the whole figure, not of its boot."""
    out = np.zeros(len(places), dtype=np.float32)
    left = np.flatnonzero(stands[:-1]).tolist()
    while left:
        # All that touches: a figure is a hundred things.
        whole, at = [left.pop()], 0
        while at < len(whole):
            one, at = sight.parts[whole[at]], at + 1
            touch = [k for k in left if float(np.linalg.norm(sight.parts[k].middle - one.middle)) < sight.parts[k].radius + one.radius]
            whole += touch
            left = [k for k in left if k not in touch]
        its = places[np.isin(part, whole)]
        if len(its) < 20:
            continue
        low, high = its.min(axis=0), its.max(axis=0)
        reach = _UNDERFOOT * float((high - low).max())
        near = np.flatnonzero(~stands[part] & ((places > low - 2.5 * reach) & (places < high + 2.5 * reach)).all(axis=1))
        its = its[its[:, 2] < places[near, 2].max() + 2.5 * reach] if len(near) else its[:0]
        if not len(its):
            continue
        cells = np.unique(np.round(its / (0.15 * reach)).astype(np.int64), axis=0) * (0.15 * reach)
        tree = KDTree(len(cells))
        for k, cell in enumerate(cells.tolist()):
            tree.insert(cell, k)
        tree.balance()
        away = np.array([tree.find(place)[2] for place in places[near].tolist()], dtype=np.float32)
        out[near] = np.maximum(out[near], np.exp(-((away / reach) ** 2)))
    return out


def _edged(sight: Sight, light: Light, toward: Floats, covered: Bools) -> Floats32 | None:
    """How much of the sun each pixel catches at the edge of a thing: with the sun in front of the viewer, light creeps round what stands
    before it, on the side towards the sun. A picture's edges are found in its depths: where the next place that way lies far behind, not
    where one tuft of a meadow stands before the next."""
    view = sight.view
    front = float(_step(0.05, 0.6, toward @ view.direction))
    if light.rim <= 0.0 or front <= 0.0:
        return None
    spot, deep = view.project((view.eye + toward * FAR)[None])
    down, across = np.mgrid[:view.height, :view.width].astype(np.float32)
    if view.perspective and deep[0] > 0.0:
        x, y = float(spot[0, 0]) - across, float(spot[0, 1]) - down
    else:
        turned = view.view_to_world[:3, :3].T @ toward
        x, y = np.full_like(across, turned[0]), np.full_like(down, -turned[1])
    long = np.maximum(np.hypot(x, y), 1e-3)
    x, y = x / long, y / long
    far = np.where(covered, sight.depth, np.inf).astype(np.float32)
    much = np.zeros_like(far)
    wide = view.height / 1080.0

    worn = np.array([_is_worn(part.owner) for part in sight.parts] + [False], dtype=np.bool_)[np.where(covered, sight.part, -1)]
    widest: Any = np.inf
    if light.rim_width > 1.0:
        # A band as wide as that is an outline round what stands far off: there it is a share of the thing.
        long_ = np.array([2.0 * part.radius for part in sight.parts] + [0.0], dtype=np.float32)[np.where(covered, sight.part, -1)]
        each = sight.depth * view.pixel_size(1.0) if view.perspective else np.full_like(far, view.pixel_size(1.0))
        widest = np.where(worn, np.inf, np.maximum(_BAND * long_ / np.maximum(each, 1e-9), 4.5 * wide)).astype(np.float32)
        # As wide all along it is a line drawn round the thing: light runs broad over what bulges towards it, and thin in between.
        down_, across_ = np.nonzero(covered & ~worn)
        places = place_at(view, np.column_stack([across_, down_]) + 0.5, sight.depth[down_, across_])
        uneven = noise_at(places / np.maximum(_UNEVEN * long_[down_, across_], 1e-6)[:, None], 5)
        widest[down_, across_] = np.minimum(widest[down_, across_], 4.5 * light.rim_width * max(wide, 0.6)) * (0.1 + 0.9 * _step(0.35, 0.7, uneven))

    def at(step: Any) -> Floats32:
        return far[np.clip(np.round(down + step * y).astype(np.intp), 0, view.height - 1), np.clip(np.round(across + step * x).astype(np.intp), 0, view.width - 1)]

    # A line in three steps, a band in more of them, or one would see them.
    many = 3 + round(3.0 * max(light.rim_width - 1.0, 0.0))
    shares = np.interp(np.linspace(0.0, 2.0, many), (0.0, 1.0, 2.0), (0.45, 0.35, 0.2))
    for reach, share in zip(np.linspace(1.5, 4.5 * light.rim_width, many).tolist(), (shares / shares.sum()).tolist(), strict=True):
        step: Any = np.minimum(max(reach * wide, 0.6 * reach), widest * reach / (4.5 * light.rim_width))
        # A floor that runs away from the viewer goes back as fast on this side as on that: it has no edge there. Past the border of
        # the picture there is no telling.
        back_x, back_y = across - step * x, down - step * y
        told = (back_x > -0.5) & (back_x < view.width - 0.5) & (back_y > -0.5) & (back_y < view.height - 0.5)
        with np.errstate(invalid="ignore"):
            jump = ((at(step) - far) - 2.0 * np.maximum(far - at(-step), 0.0)) / np.maximum(far, 1e-6)
        much += share * told * np.nan_to_num(_step(0.012, 0.035, jump), nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)
    # A blade of grass is all edge, and a meadow of them would be bleached: what is hardly wider than the line keeps its colour. An arm
    # is thin too, and glows from side to side.
    with np.errstate(invalid="ignore"):
        other = (at(-6.0 * np.where(worn, 1.0, max(0.5 + 0.5 * light.rim_width, 1.0)) * max(wide, 0.6)) - far) / np.maximum(far, 1e-6)
    much *= 1.0 - 0.8 * np.nan_to_num(_step(0.004, 0.012, other), nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)
    # What stands close behind hides the sun: a line round every slab of a cliff parts them like tiles. Things that are worn are smaller
    # than that, and their lines tell one lock or sleeve from the next.
    with np.errstate(invalid="ignore"):
        clear = _step(0.08, 0.3, (np.minimum(at(10.0 * max(wide, 0.6)), at(24.0 * max(wide, 0.6))) - far) / np.maximum(far, 1e-6))
    much *= np.where(worn, 1.0, _INNER_EDGE + (1.0 - _INNER_EDGE) * np.nan_to_num(clear, nan=0.0, posinf=1.0, neginf=0.0)).astype(np.float32)
    much[~covered] = 0.0
    return light.rim * front * much


def _air_colour(way: Floats, light: Light, toward: Floats, own: Sequence[float] | None) -> Floats:
    """What the air shows of itself each way (unit vectors), in linear light: the sky's colour there, brighter towards the sun."""
    colour = sky_towards(way) if own is None else None
    air = linear(np.array(own or (0.72, 0.82, 0.93))) if colour is None else linear(colour)
    toward_sun = np.clip(way @ toward, 0.0, 1.0) ** 6
    return air + (0.35 * toward_sun)[:, None] * linear(np.array(light.sun))


def _air(view: View, places: Floats, colours: Floats, light: Light, toward: Floats) -> Floats:
    """What the air between leaves of colours, and puts to them: more of it far off and low down, and most in the mists."""
    way = places - view.eye
    far = np.linalg.norm(way, axis=1)
    way /= np.maximum(far, 1e-9)[:, None]
    for layer in layers_of(light.mist):
        much = misty(view.eye, places, layer)
        here = np.flatnonzero(much > 1e-3)
        if len(here):
            white = _air_colour(way[here], light, toward, layer.colour or light.haze_colour)
            colours[here] += much[here, None] * (white - colours[here])
    if light.haze is None:
        return colours
    thick = np.exp(-np.clip(places[:, 2] - view.eye[2], 0.0, None) / (1.2 * light.haze))
    taken = 1.0 - np.exp2(-far / light.haze * thick)
    return colours + taken[:, None] * (_air_colour(way, light, toward, light.haze_colour) - colours)


def _foamy(light: Light) -> Floats:
    """The colour of white water, and of its mist: so fine, it is whiter than its light."""
    white = 0.7 * linear(np.array(light.sun)) + 0.42 * linear(np.array(light.shade))
    return 0.12 + 0.5 * white + 0.5 * float(white.mean()) * np.array((0.94, 1.0, 1.06))


def _misted(sight: Sight, top: Floats32, light: Light) -> None:
    """Let the mist of falling water stand before what lies behind it."""
    view = sight.view
    puffs: list[Floats] = []
    for entry in sight.parts:
        if (kept := entry.owner.get(MIST)) is None:
            continue
        own = np.array(kept, dtype=np.float64).reshape(-1, 5)
        placed = np.array(entry.matrix, dtype=np.float64)
        own[:, :3] = own[:, :3] @ placed[:3, :3].T + placed[:3, 3]
        own[:, 3] *= float(np.cbrt(abs(np.linalg.det(placed[:3, :3]))))
        puffs.append(own)
    if not puffs:
        return
    every = np.concatenate(puffs)
    spots, depths = view.project(every[:, :3])
    behind_ = sight.depth
    white = _foamy(light)
    for (x, y), depth, size, much in zip(spots, depths, every[:, 3], every[:, 4], strict=True):
        if not np.isfinite(x) or depth <= 0.0:
            continue
        wide = max(float(size) / view.pixel_size(float(depth)), 0.5)
        first, last = max(int(y - 3.0 * wide), 0), min(int(y + 3.0 * wide) + 2, view.height)
        left, right = max(int(x - 3.0 * wide), 0), min(int(x + 3.0 * wide) + 2, view.width)
        if first >= last or left >= right:
            continue
        down, across = np.ogrid[first:last, left:right]
        near = np.exp(-0.5 * ((across + 0.5 - x) ** 2 + (down + 0.5 - y) ** 2) / wide ** 2)
        before = np.clip(0.5 + 0.5 * (behind_[first:last, left:right] - depth) / float(size), 0.0, 1.0)
        share = (float(much) * near * before)[..., None]
        spot = top[first:last, left:right, :3]
        spot += (share * (white - spot)).astype(np.float32)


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


def _through_hair(sight: Sight, looks: Sequence[ToonSettings | None], rows: Any, columns: Any, part: Any, places: Floats, colours: Floats) -> None:
    """Show the brows and lashes of a face through the hair that falls over it, as anime is drawn: else a fringe takes its look away."""
    hair = np.array([bool(entry.owner.get(LOCK)) for entry in sight.parts])
    faces = {entry.owner.session_uid for entry, own in zip(sight.parts, looks, strict=True) if own is not None and own.face_group}
    if not faces or not hair.any() or not (over := np.flatnonzero(hair[part])).size:
        return
    under = see(sight.view, only=faces, extra=skin)
    over = over[under.part[rows[over], columns[over]] >= 0]
    if not len(over):
        return
    _part, _face, there, _normals = under.at(rows[over], columns[over])
    drawn = linear(seen_base(under, rows[over], columns[over], smooth=True))
    dark = _step(0.16, 0.05, drawn @ np.array((0.2126, 0.7152, 0.0722)))  # what is drawn on skin, and no skin
    # What lies right behind a fringe: seen from the side, the hair before an ear is far from the eye behind it.
    near = _step(0.065, 0.025, np.linalg.norm(there - places[over], axis=1))
    share = (0.5 * dark * near)[:, None]
    colours[over] = colours[over] * (1.0 - share) + drawn * share


def _over_its_bed(sight: Sight, only: Any, light: Light, toward: Floats, rows: Any, columns: Any, part: Any, places: Floats, colours: Floats,
                  foam: Floats, sunlit: Any) -> tuple[Floats, Floats]:
    """The colours of water at pixels, lit, with what lies under it: that is in the same light as the bank is, and in the same shadows. And
    how much of it is seen, 0 to 1."""
    clear = np.zeros(len(colours))
    if not (foam < 1.0).any():
        return colours, clear
    under = see(sight.view, only=under_water(sight, only), extra=whole_skin)
    # Ripples bend the look: what lies deep is seen now here, now there.
    view = sight.view
    _part, _face, below, normals = under.at(rows, columns)
    deep = np.nan_to_num(places[:, 2] - below[:, 2], nan=0.0)
    far = np.linalg.norm(places - view.eye, axis=1) if view.perspective else np.full(len(places), 1.0)
    much = 0.35 * np.clip(deep, 0.0, 1.0) / np.maximum(far * view.pixel_size(1.0), 1e-9) if view.perspective else 0.35 * np.clip(deep, 0.0, 1.0) / view.pixel_size(1.0)
    own = np.zeros(sight.part.shape, dtype=np.bool_)
    own[rows, columns] = True
    bent = [np.round(much * (noise_at(places * (1.0, 1.0, 0.0) / 0.55 + k, 21 + k) - 0.5)).astype(np.int64) for k in (0, 1)]
    down, across = np.clip(rows + bent[0], 0, view.height - 1), np.clip(columns + bent[1], 0, view.width - 1)
    past = ~own[down, across] | (under.part[down, across] < 0)
    down[past], across[past] = rows[past], columns[past]
    shows = np.flatnonzero(under.part[down, across] >= 0)
    if not len(shows):
        return colours, clear
    down, across = down[shows], across[shows]
    _part, _face, below, normals = under.at(down, across)
    normals = np.where((normals @ (0.0, 0.0, 1.0) < 0.0)[:, None], -normals, normals)
    base = linear(seen_base(under, down, across, smooth=True))
    sun, shade = linear(np.array(light.sun)) * light.strength, linear(np.array(light.shade))
    filled = shade * (0.95 + 0.17 * normals[:, [2]])
    if light.fill_much > 0.0:
        filled = filled * _open_sky(normals, toward, light, 0.5)
    bright = np.minimum(_step(0.44, 0.7, 0.5 * (normals @ toward) + 0.5), sunlit[shows])[:, None]
    out = colours.copy()
    out[shows], clear[shows] = into(sight, part[shows], places[shows], colours[shows], foam[shows], below, base * (filled + (sun - filled) * bright))
    return out, clear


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
        sheer = _sheer(sight, rows, columns, part)
        grown = np.zeros(0, dtype=np.int64) if sheer is None else np.flatnonzero(sheer > 0.0)
        facing = normals.copy() if len(grown) else normals
        facing[grown] = toward  # what lets light through is lit on its far side too
        sunlit, free = _shadowed(sight, _on_the_curve(sight, rows, columns, part, places, backs), facing, away, toward, only, sheer)
        if (given.clouds > 0.0 or given.shaded) and toward[2] > 0.0:
            clouded = _clouded(places, toward, given)
            sunlit, free = np.minimum(sunlit, clouded), np.minimum(free, clouded)
        # Of a shadow on water little is seen: most of its light is the sky's, thrown back.
        wet = np.array([WATER in entry.owner for entry in sight.parts])
        foam = foam_on(sight, part, rows, columns) if wet.any() else np.zeros(0)
        if wet.any():
            washed(sight, part, places, base, foam)
        shone = sunlit
        sunlit = np.where(wet[part], 1.0 - _ON_WATER * (1.0 - sunlit), sunlit)
        flat, normals = normals, _broken(sight, part, places, normals, sight.depth[rows, columns])
        sun = linear(np.array(given.sun)) * given.strength
        shade = linear(np.array(given.shade))
        corner = np.clip(1.6 * hollows(sight, covered, flat)[rows, columns], 0.0, 1.0)[:, None]
        # What has no look of its own: two soft tones, the shade bluer above and warmer below.
        bright = np.minimum(_step(0.44, 0.7, 0.5 * (normals @ toward) + 0.5), sunlit)[:, None]
        up = (0.5 + 0.5 * normals[:, 2])[:, None]
        filled = shade * (0.78 + 0.34 * up)
        if given.fill_much > 0.0:
            shaped = np.array([not _is_worn(entry.owner) for entry in sight.parts]) & ~wet
        else:
            shaped = np.array([HEWN in cast(Any, entry.owner).data for entry in sight.parts])
        open_ = np.ones_like(places)
        if (of_these := np.flatnonzero(shaped[part])).size:
            stone = np.array([entry.owner.get(FINISHED) == "ROCK" or HEWN in cast(Any, entry.owner).data for entry in sight.parts])
            open_[of_these] = _open_sky(normals[of_these], toward, given, np.where(stone[part[of_these]], 1.0, 0.5))
        if given.fill_much > 0.0:
            filled = filled * open_
        colours = base * (filled + (sun - filled) * bright)
        if len(grown):
            shone_ = _shone_through(base[grown], normals[grown], toward, sunlit[grown], sun, filled[grown], free[grown])
            # A bank goes over into the grass by and by.
            full = np.array([float(cast(Any, entry.owner).get(BANK, 0.0)) for entry in sight.parts])[part[grown]]
            shone_ += np.where(full > 0.0, np.clip(1.0 - cast(Floats, sheer)[grown] / np.maximum(full, 1e-9), 0.0, 1.0), 0.0)[:, None] * (colours[grown] - shone_)
            colours[grown] = shone_
            corner[grown] *= 0.5
        triangles = sight.triangle[rows, columns]
        for k, here in by_part(part):
            own = toon.settings_of(sight.parts[k].owner)
            if own is None:
                continue
            sunlit[here] = 1.0 - float(cast(Any, sight.parts[k].owner).get(CAST_ON, 1.0)) * (1.0 - sunlit[here])
            found, is_lit, face = _toon_part(sight, k, own, (rows[here], columns[here], triangles[here]), base[here], normals[here], viewer[here],
                                             toward, sunlit[here])
            if min(own.shadow_tint[:3]) > 0.999:  # it shines of itself: neither sun nor corners change it
                colours[here] = found * _foamy(given) if FALLING in cast(Any, sight.parts[k].owner) else found
                corner[here] = 0.0
                continue
            if shaped[k]:
                found *= 1.0 + (open_[here] - 1.0) * (1.0 - is_lit[:, None])
            if given.bind > 0.0:
                # Its own shade was mixed for no scene: in a dark valley a figure stands there as if cut out and laid upon it.
                tone = np.minimum(shade / linear(np.array(Light().shade)), 1.5) ** given.bind
                tone = _BOUND_DEEP ** given.bind * (float(tone.mean()) + _BOUND_HUE * (tone - float(tone.mean())))
                dull = found + _BOUND_GREY * given.bind * ((found @ _GREY)[:, None] - found)
                found += (dull * tone * (0.82 + 0.36 * up[here]) - found) * (1.0 - is_lit[:, None])
            colours[here] = found * (1.0 + (sun - 1.0) * is_lit[:, None])
            if face.any():
                # A face stays clean: its form is in its own shadow and lines. So does the forehead over it, or a gap in the fringe shows an edge.
                height = places[here] @ (sight.parts[k].matrix[:3, :3] @ np.array(own.up))
                chin, brow = float(height[face].min()), float(height[face].max())
                corner[here] *= np.where(face, 0.2, 1.0 - 0.8 * _step(chin, max(0.5 * (chin + brow), chin + 1e-6), height))[:, None]
        looks = [toon.settings_of(entry.owner) for entry in sight.parts]
        stands = np.array([own is not None and _is_worn(entry.owner) for own, entry in zip(looks, sight.parts, strict=True)] + [False], dtype=np.bool_)
        if given.bind > 0.0 and stands.any():
            corner = np.maximum(corner, given.bind * _underfoot(sight, stands, part, places)[:, None])
        corner[wet[part]] = 0.0  # a shore is no fold of the water
        colours *= 1.0 + (_CORNER - 1.0) * corner * (0.75 - 0.4 * bright)
        _through_hair(sight, looks, rows, columns, part, places, colours)
        if (rim := _edged(sight, given, toward, covered)) is not None:
            caught = np.where(wet[part], 0.0, rim[rows, columns])[:, None]
            caught[grown] *= 0.3  # it glows of itself, and a line round every leaf is a scribble
            edge = sun * (0.55 * base + 0.3)
            # Laid over white cloth, gold is white: in the scene's shade it takes the place of what is there.
            colours += caught * edge - given.bind * np.minimum(caught, 1.0) * stands[part][:, None] * colours
        # The air lies over what water mirrors too, so water comes last.
        on_water = wet[part]
        for here in (np.flatnonzero(~on_water), np.flatnonzero(on_water)):
            if not len(here):
                continue
            seen = colours[here]
            if on_water[here[0]]:
                seen, clear = _over_its_bed(sight, only, given, toward, rows[here], columns[here], part[here], places[here], seen, foam[here], shone[here])
                seen = mirrored(sight, top, rows[here], columns[here], places[here], seen, toward, sun, clear, foam[here])
            if view.perspective and (given.haze is not None or given.mist):
                seen = _air(view, places[here], seen, given, toward)
            top[rows[here], columns[here], :3] = seen
        ink = np.array([(0.0, 0.0, 0.0) if own is None else own.outline_color[:3] for own in looks])
        edge_lines(sight, top, covered, places, flat, ink, [0.0 if own is None else own.outline_width for own in looks])
        _misted(sight, top, given)
    out = top[..., :3]
    if given.beams > 0.0 and view.perspective:
        spots, deep = view.project((view.eye + toward * FAR)[None])
        if deep[0] > 0.0 and abs(spots[0, 0] / view.width - 0.5) < 1.5 and abs(spots[0, 1] / view.height - 0.5) < 1.5:
            air = np.where(covered, 1.0 - np.exp2(-sight.depth / (0.1 * (given.haze or 1200.0))), 0.45).astype(np.float32)
            out = shafts(out, ~covered, (float(spots[0, 0]), float(spots[0, 1])), 1.15 * linear(np.array(given.sun)), given.beams, air)
    if given.glow > 0.0:
        out = _glow(out, given.glow)
    if given.vivid > 0.0:
        grey = (out @ np.array((0.2126, 0.7152, 0.0722), dtype=np.float32))[..., None]
        out = np.maximum(grey + (1.0 + 0.8 * given.vivid) * (out - grey), 0.0)
    # A soft shoulder: what is brighter than the screen can show keeps its colour.
    out = np.where(out > 0.75, 0.75 + 0.25 * (1.0 - np.exp(-(out - 0.75) / 0.25)), out)
    top[..., :3] = encoded(out)
    return top


def halved(picture: Picture) -> Picture:
    """A picture at half its size, each pixel the mean of the four it covers and, for a little, of those round them.

    Of the colours as they are shown, not of their light: there half a dark line on a bright thing is nearly gone, and what is
    left of it a row of steps."""
    out = picture[:picture.shape[0] // 2 * 2, :picture.shape[1] // 2 * 2]
    for _axis in range(2):
        full = np.concatenate([out[:1], out, out[-1:]])
        out = (0.375 * (full[1:-1:2] + full[2::2]) + 0.125 * (full[:-2:2] + full[3::2])).swapaxes(0, 1)
    return np.ascontiguousarray(out).astype(np.float32, copy=False)
