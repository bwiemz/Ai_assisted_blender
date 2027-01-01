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

__all__ = ("Light", "light_of", "lit")

import dataclasses
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils.kdtree import KDTree

from .._eye import Ints, Sight, View, anywhere, by_part, kept, see, shadow_maps, steady
from .._surface import world_matrix
from ._eyes import place_at, visible
from ._lamp import thrown
from ._mist import layers_of, misty, shafts
from ._moving import adrift, now, seconds, sheen, wind_of
from ._noise import noise_at
from ._paint import in_pieces
from ._picture import (
    BACKGROUND,
    Picture,
    blurred,
    edge_lines,
    encoded,
    hollows,
    paints_of,
    seen_base,
    seen_values,
    skin,
    whole_skin,
)
from ._relief import chipped
from ._sky import FAR, behind, sky_towards
from ._sun import Light, light_of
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
from ._work import (
    CALM,
    CAST_ON,
    FINISHED,
    GRAIN,
    GROWN,
    HEWN,
    LOCK,
    SHEER,
    THROUGH,
    linear,
)

if TYPE_CHECKING:
    from ..toon import ToonSettings

Floats = npt.NDArray[np.float64]
Floats32 = npt.NDArray[np.float32]
Bools = npt.NDArray[np.bool_]

_MAP = 2048  # texels: how wide a picture of what the sun sees is
_CASCADES = 8  # parts at most, each four times as deep as the one before it: a face a metre off and a mountain behind it are six
_LOOKS = 28  # places round each, to see how much of them the sun reaches
_FINE_LOOKS = 64  # the same where the border of a shadow fades so wide that one would count them
_GLOWS = 0.45  # how strong the light of a glowing sky is at a ``fill`` of 1
_ON_WATER = 0.3  # of a shadow, how much shows on water
#: How deep into leaves the sun is asked for, in shares of how deep it shines: between these it fades.
_INTO = (0.25, 0.6, 1.0)
#: Leaves that are so many times farther up than it shines deep are no part of the same plant.
_OVERHEAD = 8.0
_ON_TOP = 1.9  # doublings: how much lighter a clump of leaves in the shade is above than at its side
_INNER_EDGE = 0.15  # of the line of light at an edge: what is left of it where the next thing stands close behind
_WORKED_THROUGH = 0.13  # of the sun: what reaches the shade of leaves through them
_MASSED = 0.3  # of how deep it shines: how wide the brush is their shade is drawn with. Leaf by leaf it would be a speckle
_ROUNDED = 0.007  # of the picture's height: how wide the brush is that shadows are drawn with
_THIN = 0.4  # of that: the brush for the shadow of what is no leaf on what grows, or a staff has none
_WIDEST = 0.035  # of the picture's height: how far the border of a shadow fades to each side, however far off what casts it is
_SKIMS = 0.5  # of the size of a hewn rock's blocks: how deep the sun shines into what stands out of a wall it only just grazes
_GRAZED = (0.2, 0.45)  # how far a wall is turned to the sun, at which it does so wholly, and no more
_BAND = 0.012  # of how far a thing reaches from end to end: how wide a band of light at its edge may be
_WORN_BAND = 0.0042  # of a whole figure, for each 1 of the width told: wider, and in a landscape the light swallows its arm, its hand and all their form
_UNEVEN = 0.05  # of the same: how long it is broad, before it gets thin again
_BOUND_HUE = 0.4  # of the hue of a scene's shade, how much a figure takes on with it: all of it, and white cloth is blue
_BOUND_DEEP = 0.66  # and what is left of its light there besides
_BOUND_WORN = 0.68  # and of that on a figure: its back to the sun is the first thing one looks at, and may not glow of itself
_BOUND_SKIN = 0.6  # of all that, how much skin is spared: light goes into it and comes out warm, and a cheek under the hair is never black
_BOUND_GREY = 0.3  # how much of its colours' strength it loses there
_UNDERFOOT = 0.05  # of a figure's height: how far round its feet the ground is darker
_ROUND = 1.5  # seconds until the picture of falling water begins again
_FALLEN = 0.5  # of the time the whole way down takes: how far it falls in that
_CLOUDS_RUN = 0.8  # of the wind's speed: how fast the shadows of clouds go over the land
_GREY = np.array((0.2126, 0.7152, 0.0722))
_GRAINS = ((1.7, 0.1), (0.6, 0.13), (0.24, 0.17), (0.09, 0.2))  # metres, and how much lighter and darker such patches are
_FULL_SUN, _PALER = 1.12, 0.5  # on a figure: how bright the sun is at most, and how much of the way its colour goes to white
_TAKES_ON = 0.42  # of their own hue, how much white cloth and pale hair lose to the colour of the light they stand in
_ROSY = np.array((1.0, 0.95, 1.08))  # skin in a golden light is peach and not yellow: blood shines through it
_GOLDEN = np.array((1.0, 0.86, 0.66))  # of the sun's colour, what is left of it in the line along the edge of a figure: white, and one saw no light there
_CREEPS = 0.7  # of the sun behind a figure, how much comes round it to what faces sideways
_THROWN_UP = 0.2  # of the sun, how much the ground throws back at a figure from below
_SHADES = (0.74, 1.2)  # the two tones of a figure's shade: what faces down and what faces the sky
_PALE_SHADE = np.array((0.70, 0.64, 0.74))  # and of that, what is left to white cloth and pale hair: any brighter, and no sun seems to shine on their edge
_GLEAMS = 1.0  # of the sun, how much comes out of the back of a lock of hair that has next to no thickness
_FADES = 2.0  # how much faster that fades with the thickness than the light itself: or a head of hair glows all over and has no side to the sun
_FEET = 0.05  # of a figure's height, what of it are its feet
_SPREAD = 0.4  # of how deep it shines into hair: how far in there it spreads to the sides
_POKES = 0.5  # of a fall's soft edge, how far rock may stand out of its sheet and still lie under it
_FOAM_SHADE = 0.42  # of white water in the sun, how light it is in the shade
_CORNER = np.array((0.42, 0.34, 0.5))  # what is left of the light in a deep corner: a warm violet, never grey


# -- Shadows --------------------------------------------------------------------------------------


def _basis(toward: Floats) -> Floats:
    """Rows: across, up and toward the sun."""
    up = np.array((0.0, 0.0, 1.0)) if abs(toward[2]) < 0.95 else np.array((0.0, 1.0, 0.0))
    right = np.cross(up, toward)
    right /= np.linalg.norm(right)
    return np.stack([right, np.cross(toward, right), toward])


def _shadowed(sight: Sight, places: Floats, normals: Floats, away: Floats, toward: Floats, only: Any,
              sheer: Floats | None = None, skims: Floats | None = None, soft: float = 0.0) -> tuple[Floats32, Floats32]:
    """How much of the sun each place gets, 0 to 1, and how much of it what is no leaf leaves to what grows. The nearer, the finer: what is
    seen is parted by how far off it is, and each part has a picture from the sun of its own. ``sheer``: how deep the sun shines into each;
    ``skims``: and into the walls it grazes, where each low swell would throw a shadow five times as long as it is high, and all of them tear the light to rags.
    ``soft``: how wide the sun is, in degrees."""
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
        if kept() is not None:
            # In a film one goes over into the next at the same distances all through it, or a whole valley changes its shadows from one picture to the next.
            nearest = 4.0 ** math.floor(math.log(nearest, 4.0))
        ranges = np.clip(np.floor(np.log(np.maximum(away / nearest, 1.0)) / math.log(4.0)), 0, _CASCADES - 1).astype(np.int8)
    chosen: list[tuple[Any, Floats, Floats, float]] = []
    for k in range(_CASCADES):
        here = np.flatnonzero(faced & (ranges == k))
        if not len(here):
            continue
        flat = places[here] @ basis.T
        low, high = flat.min(axis=0), flat.max(axis=0)
        centre, half = 0.5 * (low + high), 0.5 * float((high - low)[:2].max()) * 1.02 + 1e-4
        chosen.append((here, flat, *steady(centre, half)))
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
        if skims is not None:
            grazed = np.clip((_GRAZED[1] - slope[here]) / (_GRAZED[1] - _GRAZED[0]), 0.0, 1.0) * (skims[here] > 0.0)
            height += (grazed * skims[here]).astype(np.float32)
            reach *= 1.0 + 2.0 * grazed  # and a blade of grass at its rim draws a line down all of it
        spread, widest = math.tan(0.5 * math.radians(soft)) / texel, (reach * (_WIDEST / _ROUNDED)).astype(np.float32)
        falls = np.clip(-ways[:, :2] / np.maximum(ways[:, [2]], 0.2), -3.0, 3.0) * texel  # how much higher the surface is, a texel on
        spots = (x.astype(np.float32), y.astype(np.float32))
        fades = _fading(depth, *spots, height, spread, widest)
        out[here] = _drawn(depth, *spots, height, reach.astype(np.float32), falls.astype(np.float32), texel, fades=fades)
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
            alone = next(solid)
            fades = _fading(alone, spots[0][grown], spots[1][grown], height[grown], spread, widest[grown])
            whole = _drawn(alone, spots[0][grown], spots[1][grown], height[grown], (_THIN * reach[grown]).astype(np.float32), falls[grown].astype(np.float32), texel,
                                                fades=fades)
            # So does the crown of a tree that is far over it: grass under one is as dark as the ground it stands on.
            over = _drawn(depth, spots[0][grown], spots[1][grown], (height[grown] + _OVERHEAD * deep).astype(np.float32), wide, np.zeros((len(grown), 2), dtype=np.float32), texel, soft=0.3)
            open_[here[grown]] = np.minimum(whole, 0.2 + 0.8 * over)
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
    wind = wind_of(bpy.context.scene)
    way = slant / max(float(np.linalg.norm(slant)), 1e-9)
    flat = np.column_stack([ground - _CLOUDS_RUN * wind.speed * seconds() * np.array(wind.toward), np.full(len(ground), 0.5 * seconds())]) / light.cloud_size
    form = 0.7 * noise_at(flat, 7000 + light.cloud_seed) + 0.3 * noise_at(2.7 * flat, 7100 + light.cloud_seed)
    edge = 0.5 + 0.42 * (0.5 - light.clouds)
    if light.clouds <= 0.0:
        form = np.full(len(ground), edge - 0.3)
    dark = _step(edge - 0.035, edge + 0.035, form)
    for spots, level in ((light.shaded, 1.0), (light.sunlit, 0.0)):
        for k, (x, y, z, wide, *rest) in enumerate(spots):
            # A low sun draws them out, away from itself.
            long, along = rest[0] if rest else 1.0, np.outer(way, way)
            off = np.linalg.norm((ground - (np.array((x, y)) - z * slant)) @ (np.eye(2) + (1.0 / long - 1.0) * along), axis=1) / wide
            near = np.flatnonzero(off < 4.0)
            # No lamp's round spot: here and there its border runs out to more than twice as far.
            # Its border is drawn out less than itself, or a long one has the sides of a ruler.
            here = np.column_stack([ground[near] @ (np.eye(2) + (long ** -0.4 - 1.0) * along), np.zeros(len(near))]) / wide
            torn = 0.7 * noise_at(1.3 * here, 7200 + light.cloud_seed + k) + 0.3 * noise_at(4.0 * here, 7300 + light.cloud_seed + k)
            dark[near] += (level - dark[near]) * _step(1.45, 0.85, off[near] * (1.0 - 0.62 * np.clip((torn - 0.36) / 0.28, 0.0, 1.0)))
    return (1.0 - light.cloud_dark * dark).astype(np.float32)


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


def _fading(depth: Floats32, x: Floats32, y: Floats32, height: Floats32, spread: float, widest: Floats32) -> Floats32 | None:
    """How far to each side the border of a shadow fades at each place, in texels: the farther off what casts it stands, the farther, for the
    sun is no point. ``spread``: how many texels for each metre between them; at most ``widest``. None for a sun that is one."""
    if spread <= 0.0 or not len(x):
        return None
    out = np.empty(len(x), dtype=np.float32)
    size, most = depth.shape[0], float(widest.max())
    # What lies nearest to the sun in squares of texels, each twice as wide as those before it: near things are looked for in small ones, far things in large ones.
    squares: list[tuple[int, Floats32]] = []
    wide, high = 8, depth.reshape(size // 8, 8, size // 8, 8).max(axis=(1, 3))
    while True:
        squares.append((wide, high))
        if wide >= most or len(high) <= 8:
            break
        wide, high = 2 * wide, high.reshape(len(high) // 2, 2, len(high) // 2, 2).max(axis=(1, 3))

    def part(here: slice) -> None:
        across, up, high_, most_ = x[here] + np.float32(0.5), y[here] + np.float32(0.5), height[here], widest[here]
        total, much = np.zeros(len(across), dtype=np.float32), np.full(len(across), 1e-6, dtype=np.float32)
        for k, (wide_, squares_) in enumerate(squares):
            many = len(squares_)
            column, row = np.floor(across / wide_).astype(np.int32), np.floor(up / wide_).astype(np.int32)
            for down in (-1, 0, 1):
                for right in (-1, 0, 1):
                    r, c = row + down, column + right
                    found = squares_[np.clip(r, 0, many - 1), np.clip(c, 0, many - 1)]
                    far = np.minimum(np.where(np.isfinite(found), (found - high_) * np.float32(spread), 0.0), most_)
                    its = (far > (0.0 if k == 0 else 0.5 * wide_)) & ((far <= wide_) | (k == len(squares) - 1))
                    # How far off that square is, of how far it could be and still take some of the sun.
                    gap_x = np.maximum(np.maximum(c * wide_ - across, across - (c + 1) * wide_), 0.0)
                    gap_y = np.maximum(np.maximum(r * wide_ - up, up - (r + 1) * wide_), 0.0)
                    weight = np.where(its, np.clip(1.0 - np.hypot(gap_x, gap_y) / np.maximum(far, 1e-3), 0.0, 1.0), 0.0).astype(np.float32)
                    total += weight * far
                    much += weight
        out[here] = total / much

    _ = in_pieces(len(x), part, 60_000)
    return out


def _drawn(depth: Floats32, x: Floats32, y: Floats32, height: Floats32, reach: Floats32, falls: Floats32, texel: float, *, turned: float = 0.0, soft: float = 0.12,
           fades: Floats32 | None = None) -> Floats32:
    """Shadows as they are drawn: their borders are as smooth as a brush of ``reach`` texels leaves them, and what is smaller than
    that is not there. A place is lit when more than half of what lies round it sees the sun; ``soft`` is how far from half that fades,
    and ``turned`` how far round, in radians, the looks begin. ``fades``: how far their borders fade, in texels, where that is more."""
    size, flat = depth.shape[0], depth.reshape(-1)
    out = np.empty(len(x), dtype=np.float32)

    def looked(here: Any, wide: Floats32, much: Any, looks: int) -> Floats32:
        turn, far = np.arange(looks) * 2.39996 + turned, np.sqrt((np.arange(looks) + 0.5) / looks)
        total = np.zeros(len(wide), dtype=np.float32)
        at, up, high, fall = x[here] + np.float32(0.5), y[here] + np.float32(0.5), height[here], falls[here]
        for one, two in np.column_stack([np.cos(turn) * far, np.sin(turn) * far]).astype(np.float32):
            across, along = one * wide, two * wide
            index = np.clip((up + along).astype(np.int32), 0, size - 1) * size + np.clip((at + across).astype(np.int32), 0, size - 1)
            total += flat[index] <= high + fall[:, 0] * across + fall[:, 1] * along + np.float32(0.12 * texel) * wide
        return _step(0.5 - much, 0.5 + much, total / np.float32(looks))

    def part(here: slice) -> None:
        wide = np.maximum(reach[here], 1.5)
        if fades is None:
            out[here] = looked(here, wide, soft, _LOOKS)
            return
        ratio = fades[here] / wide
        broad = ratio > 0.4
        some = here.start + np.flatnonzero(~broad)
        out[some] = looked(some, wide[~broad], soft, _LOOKS)
        some = here.start + np.flatnonzero(broad)
        # Where it fades by itself, no brush is needed, and what is thin has a shadow that fades away and does not break off.
        out[some] = looked(some, np.maximum(wide, fades[here])[broad], soft + (0.5 - soft) * _step(0.4, 1.3, ratio[broad]), _FINE_LOOKS)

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


def _let_through(sight: Sight, part: Any, places: Floats, toward: Floats, only: Any, clouds: Light | None) -> Floats | None:
    """How much of the sun comes through hair and thin cloth to each place, 0 to 1; None where nothing is seen that lets it. The more there
    is between a place and the sun, whatever it is, the less: so what glows are thin locks, loose tips and hems, and no head. ``clouds``:
    the light whose clouds shade it; a figure has what they leave its feet, all of it, or their borders would run over its back as spots."""
    deep = np.array([max(float(cast(Any, entry.owner).get(THROUGH, 0.0)), 0.0) for entry in sight.parts])
    if not (deep[part] > 0.0).any():
        return None
    out = np.zeros(len(part))
    basis = _basis(toward)
    turn, far = np.arange(_LOOKS) * 2.39996, np.sqrt((np.arange(_LOOKS) + 0.5) / _LOOKS)
    figures = [(whole, here) for whole in _figures(sight, (deep > 0.0) | np.array([_is_worn(entry.owner) for entry in sight.parts]))
               if len(here := np.flatnonzero(np.isin(part, whole) & (deep[part] > 0.0)))]
    lefts = [1.0] * len(figures) if clouds is None else [float(_clouded(feet, toward, clouds).mean()) for feet in _feet_of(sight, [whole for whole, _here in figures], only)]
    for (_whole, here), left in zip(figures, lefts, strict=True):
        flat = places[here] @ basis.T
        low, high = flat.min(axis=0), flat.max(axis=0)
        centre, half = steady(0.5 * (low + high), 0.5 * float((high - low)[:2].max()) * 1.02 + 1e-4)
        seen, texel = shadow_maps([(basis, centre, half)], _MAP, only)[0], 2.0 * half / _MAP
        into_ = deep[part[here]]
        x, y = ((flat[:, k] - centre[k]) / texel + 0.5 * _MAP for k in (0, 1))
        total = np.zeros(len(here))
        for one, two in zip(np.cos(turn) * far, np.sin(turn) * far, strict=True):
            across = np.clip((x + one * _SPREAD * into_ / texel).astype(np.int64), 0, _MAP - 1)
            along = np.clip((y + two * _SPREAD * into_ / texel).astype(np.int64), 0, _MAP - 1)
            total += np.exp(-np.maximum(seen[along, across] - flat[:, 2], 0.0) / into_)
        out[here] = left * (total / _LOOKS) ** _FADES
    return out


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
        out[here] = chipped(places[here], normals[here], float(owner.data[HEWN]), pixel, CALM in owner.data)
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


def _figures(sight: Sight, stands: Bools) -> list[list[int]]:
    """The parts of each figure, by all that touches: a figure is a hundred things. ``stands``: of each part, whether it is of one.
    What the wind blows past it is none of them: the light of a whole figure would jump in a film as a petal comes near."""
    which = np.flatnonzero(stands[:len(sight.parts)]).tolist()
    left = [k for k in which if not adrift(sight.parts[k].owner)]
    found = [[k] for k in which if adrift(sight.parts[k].owner)]
    while left:
        whole, at = [left.pop()], 0
        while at < len(whole):
            one, at = sight.parts[whole[at]], at + 1
            touch = [k for k in left if float(np.linalg.norm(sight.parts[k].middle - one.middle)) < sight.parts[k].radius + one.radius]
            whole += touch
            left = [k for k in left if k not in touch]
        found.append(whole)
    return found


def _feet_of(sight: Sight, figures: list[list[int]], only: Any) -> list[Floats]:
    """Where each figure stands: the foot of each of its lowest things, N x 3. Of all of it and not of what the picture shows: as a camera
    draws back from a face, what is lowest in the picture is a collar, a sleeve, a skirt, and the light of the whole figure would go up and down."""
    scene = bpy.context.scene
    assert scene is not None
    worn = {obj.session_uid for obj in scene.objects if (_is_worn(obj) or float(obj.get(THROUGH, 0.0)) > 0.0) and not adrift(obj)}
    around = anywhere(worn if only is None else worn & set(only), sight.view.space)
    middles, radii = np.array([entry.middle for entry in around]).reshape(-1, 3), np.array([entry.radius for entry in around])
    out: list[Floats] = []
    for whole in figures:
        its = [sight.parts[k] for k in whole]
        if not adrift(its[0].owner):
            mine, new = np.zeros(len(around), dtype=np.bool_), its
            while new:
                touch = np.zeros(len(around), dtype=np.bool_)
                for one in new:
                    touch |= np.linalg.norm(middles - one.middle, axis=1) < radii + one.radius
                touch &= ~mine
                mine |= touch
                new = [around[k] for k in np.flatnonzero(touch).tolist()]
            its += [around[k] for k in np.flatnonzero(mine).tolist()]
        feet = np.array([entry.middle - (0.0, 0.0, 0.5 * entry.tall) for entry in its])
        high = max(float(entry.middle[2]) + 0.5 * entry.tall for entry in its)
        low = float(feet[:, 2].min())
        out.append(feet[feet[:, 2] <= low + _FEET * (high - low)])
    return out


def _underfoot(sight: Sight, stands: Bools, part: Ints, places: Floats) -> Floats32:
    """How much each place lies under what a figure is or wears, 0 to 1: the ground is darkest where a foot meets it, whatever the sun
    does. ``stands``: of each part, whether it is of a figure. How far it reaches is a share of the whole figure, not of its boot."""
    out = np.zeros(len(places), dtype=np.float32)
    for whole in _figures(sight, stands):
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

    stands = np.array([_is_worn(part.owner) for part in sight.parts] + [False], dtype=np.bool_)
    worn = stands[np.where(covered, sight.part, -1)]
    widest: Any = np.inf
    if light.rim_width > 1.0:
        # A band as wide as that is an outline round what stands far off: there it is a share of the thing.
        reaches = np.array([2.0 * part.radius for part in sight.parts] + [0.0], dtype=np.float32)
        for whole in _figures(sight, stands):  # of a figure all of it: its hand has the line its coat has
            middles, radii = np.array([sight.parts[k].middle for k in whole]), np.array([sight.parts[k].radius for k in whole])[:, None]
            reaches[whole] = float(((middles + radii).max(axis=0) - (middles - radii).min(axis=0)).max())
        long_ = reaches[np.where(covered, sight.part, -1)]
        each = sight.depth * view.pixel_size(1.0) if view.perspective else np.full_like(far, view.pixel_size(1.0))
        widest = np.maximum(np.where(worn, _WORN_BAND * light.rim_width, _BAND) * long_ / np.maximum(each, 1e-9), np.where(worn, 2.0, 4.5) * wide).astype(np.float32)
        # As wide all along it is a line drawn round the thing: light runs broad over what bulges towards it, and thin in between.
        down_, across_ = np.nonzero(covered & ~worn)
        places = place_at(view, np.column_stack([across_, down_]).astype(np.float64) + 0.5, sight.depth[down_, across_])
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


def _air_colour(way: Floats, light: Light, own: Sequence[float] | None) -> Floats:
    """What the air shows of itself each way (unit vectors), in linear light: the sky's colour there, brighter towards the sun."""
    colour = sky_towards(way) if own is None else None
    air = linear(np.array(own or (0.72, 0.82, 0.93))) if colour is None else linear(colour)
    toward_sun = np.clip(way @ (np.array(light.toward) / np.linalg.norm(light.toward)), 0.0, 1.0) ** 6
    return air + (0.35 * toward_sun)[:, None] * linear(np.array(light.sun))


def _air(view: View, places: Floats, colours: Floats, light: Light) -> Floats:
    """What the air between leaves of colours, and puts to them: more of it far off and low down, and most in the mists."""
    way = places - view.eye
    far = np.linalg.norm(way, axis=1)
    way /= np.maximum(far, 1e-9)[:, None]
    for layer in layers_of(light.mist):
        much = misty(view.eye, places, layer)
        here = np.flatnonzero(much > 1e-3)
        if len(here):
            white = _air_colour(way[here], light, layer.colour or light.haze_colour)
            colours[here] += much[here, None] * (white - colours[here])
    if light.haze is None:
        return colours
    thick = np.exp(-np.clip(places[:, 2] - view.eye[2], 0.0, None) / (1.2 * light.haze))
    taken = 1.0 - np.exp2(-far / light.haze * thick)
    return colours + taken[:, None] * (_air_colour(way, light, light.haze_colour) - colours)


def _foamy(light: Light, sunlit: Any = 1.0) -> Floats:
    """The colours of white water and of its mist, for how much of the sun each gets: so fine, they are whiter than their light. In the
    shade they are paler than all round them, but no lamps."""
    sun, shade = linear(np.array(light.sun)), linear(np.array(light.shade))
    white = 0.7 * sun + 0.42 * shade
    bright = 0.12 + 0.5 * white + 0.5 * float(white.mean()) * np.array((0.94, 1.0, 1.06))
    hue = shade / max(float(shade @ _GREY), 1e-6)
    dim = _FOAM_SHADE * float(bright.mean()) * (0.6 + 0.4 * np.minimum(hue, 2.0))
    return dim + np.asarray(sunlit, dtype=np.float64)[..., None] * (bright - dim)


def _in_sun(places: Floats, toward: Floats, only: Any, wide: float) -> Floats:
    """How much of the sun gets to places in the air, 0 to 1, with a soft edge ``wide`` metres broad: what is solid keeps it off."""
    if toward[2] <= 0.0 or not len(places):
        return np.ones(len(places))
    basis = _basis(toward)
    flat = places @ basis.T
    low, high = flat.min(axis=0) - wide, flat.max(axis=0) + wide
    centre, half = steady(0.5 * (low + high), 0.5 * float((high - low)[:2].max()) + 1e-4)
    depth = shadow_maps([(basis, centre, half)], 512, only)[0]
    out = np.zeros(len(places))
    for k in range(_LOOKS):
        off = wide * math.sqrt((k + 0.5) / _LOOKS) * np.array((math.cos(2.4 * k), math.sin(2.4 * k)))
        spots = np.clip(((flat[:, :2] + off - centre[:2]) / half * 0.5 + 0.5) * 512.0, 0, 511).astype(np.int64)
        # The rock that water runs down is no shade on it.
        out += depth[spots[:, 1], spots[:, 0]] < flat[:, 2] + 0.6 * wide
    return out / _LOOKS


@dataclass(eq=False)
class _Veil:
    """The falling water in a view, which one sees through: its pixels, their colours (linear), how much of what is behind they hide."""

    rows: Any
    columns: Any
    colours: Floats
    hides: Floats
    depth: Any

    def over(self, top: Floats32) -> None:
        """Draw it over a picture (linear)."""
        seen = top[self.rows, self.columns, :3]
        top[self.rows, self.columns, :3] = seen + self.hides[:, None] * (self.colours - seen)


def falling(only: Any) -> set[int]:
    """The falls in sight (``session_uid``). They are drawn by themselves, over all the rest."""
    return {obj.session_uid for obj in visible() if FALLING in obj and (only is None or obj.session_uid in only)}


def beside_falls(only: Any) -> Any:
    """What to see for a picture that is lit, as ``see`` wants it: everything but the falls."""
    falls, scene = falling(only), bpy.context.scene
    if not falls or scene is None:
        return only
    return ({obj.session_uid for obj in scene.objects} if only is None else set(only)) - falls


def _falls_on() -> list[tuple[Callable[[Sight], Sight], float]]:
    """The pictures of falling water that one of a moment is made of, and what share each has. Its water comes from farther up the sheet that was painted, the
    farther the longer it falls; before that is too far, it begins again, while another that is half a round behind is seen. In no film: the sheet itself."""
    if now() is None:
        return [(lambda sight: sight, 1.0)]
    out: list[tuple[Callable[[Sight], Sight], float]] = []
    for half in (0.0, 0.5):
        round_ = (seconds() / _ROUND + half) % 1.0
        share = 1.0 - abs(2.0 * round_ - 1.0)
        back = _FALLEN * (round_ - 0.5)
        kept: dict[int, Sight] = {}

        def moment(sight: Sight, back: float = back, kept: dict[int, Sight] = kept) -> Sight:
            if id(sight) not in kept:
                kept[id(sight)] = sight.with_tables(lambda table: _farther_up(table, back))
            return kept[id(sight)]

        out.append((moment, share))
    return out


def _farther_up(table: Any, back: float) -> Any:
    """A fall's mesh with its picture as it was a while before: what is there now was higher up then, by so much of the time that the whole way takes."""
    uvs = {}
    for name, found in table.extra.uvs.items():
        moved = found.copy()
        # It falls faster and faster: the way goes with the square of the time.
        moved[:, 1] = 1.0 - np.clip(np.sqrt(np.clip(1.0 - found[:, 1], 0.0, 1.0)) - back, 0.004, 0.999) ** 2
        uvs[name] = moved
    return dataclasses.replace(table, extra=dataclasses.replace(table.extra, uvs=uvs))


def _veiled(sight: Sight, only: Any, light: Light, toward: Floats) -> _Veil | None:
    if not (falls := falling(only)):
        return None
    view = sight.view
    veil = see(view, only=falls, extra=whole_skin)
    rows, columns = np.nonzero(veil.part >= 0)
    if not len(rows):
        return None
    part, _face, places, _normals = veil.at(rows, columns)
    wide = 0.04 * float(np.ptp(places, axis=0).max())
    # Rock that only just comes through a sheet of water is wet rock, and none of it shows.
    before = veil.depth[rows, columns] < sight.depth[rows, columns] + _POKES * wide
    rows, columns, part, places = rows[before], columns[before], part[before], places[before]
    if not len(rows):
        return None
    base, hides = np.zeros((len(rows), 3)), np.zeros(len(rows))
    for moment, share in _falls_on():
        own, thick = linear(seen_base(moment(veil), rows, columns, smooth=True)), np.ones(len(rows))
        for k, here in by_part(part):
            materials = cast(bpy.types.Mesh, veil.parts[k].owner.data).materials
            image = paints_of(materials[0]).image if len(materials) else None
            if image is not None and (seen := seen_values(moment(veil), k, image.name, None, rows[here], columns[here], veil.triangle[rows[here], columns[here]])) is not None:
                thick[here] = seen[:, 3]
        base += (share * thick)[:, None] * own
        hides += share * thick
    base /= np.maximum(hides, 1e-6)[:, None]
    base = base * _foamy(light, _in_sun(places, toward, beside_falls(only), wide))
    if view.perspective and (light.haze is not None or light.mist):
        base = _air(view, places, base, light)
    return _Veil(rows, columns, base, hides, veil.depth)


def _misted(sight: Sight, only: Any, top: Floats32, light: Light, toward: Floats, veil: _Veil | None) -> None:
    """Let the mist of falling water stand before what lies behind it: it billows, and is light towards the sun and above, dull beneath."""
    view = sight.view
    kept: list[Floats] = []
    for obj in visible():
        if (row := obj.get(MIST)) is None or (only is not None and obj.session_uid not in only):
            continue
        own = np.array(row, dtype=np.float64).reshape(-1, 5)
        placed = world_matrix(obj)
        own[:, :3] = own[:, :3] @ placed[:3, :3].T + placed[:3, 3]
        own[:, 3] *= float(np.cbrt(abs(np.linalg.det(placed[:3, :3]))))
        kept.append(own)
    if not kept:
        return
    hides = np.zeros(sight.depth.shape, dtype=np.float32)
    if veil is not None:
        hides[veil.rows, veil.columns] = veil.hides

    def before(spot: Any, deep: float, size: float) -> Any:
        """How much of what is seen at pixels lies behind mist of a depth: what a veil lets through lies farther back than the veil."""
        share = np.clip(0.5 + 0.5 * (sight.depth[spot] - deep) / size, 0.0, 1.0)
        return share if veil is None else share + hides[spot] * (np.clip(0.5 + 0.5 * (veil.depth[spot] - deep) / size, 0.0, 1.0) - share)

    turned = view.view_to_world[:3, :3].T @ toward
    high = np.array((turned[0], turned[1] + 0.6))  # to where it is light, in the picture: towards the sun, and up
    high /= max(float(np.linalg.norm(high)), 1e-6)
    for own in kept:
        if now() is not None:
            own[:, :3] += _billows(own)
        middle = view.project(own[:, :3].mean(axis=0)[None])
        spots, depths = view.project(own[:, :3])
        good = np.isfinite(spots).all(axis=1) & (depths > 0.0)
        if not good.any():
            continue
        own, spots, depths = own[good], spots[good], depths[good]
        lit_ = _in_sun(own[:, :3], toward, beside_falls(only), float(own[:, 3].mean()))
        # Those behind first, in slices of like depth, each before what lies behind it; the small dense ones after the wide thin ones.
        small = own[:, 3] < 0.45 * own[:, 3].max()
        for these in (np.flatnonzero(small), np.flatnonzero(~small)):
            for some in np.array_split(these[np.argsort(-depths[these])], min(max(len(these) // 12, 1), 5)):
                if len(some):
                    _puffs(view, top, before, own[some], spots[some], depths[some], lit_[some], light, high, None if now() is None else middle[0][0])


def _billows(own: Floats) -> Floats:
    """How far puffs of mist (place, size, thickness) are from where they hang at rest: each goes round slowly, in its own time."""
    each = 2.4 * np.arange(len(own))
    beat = 0.8 * seconds() / np.sqrt(np.maximum(own[:, 3], 0.05))
    return 0.45 * own[:, [3]] * np.column_stack([np.sin(beat + each), np.cos(0.8 * beat + 1.7 * each), 0.7 * np.sin(0.9 * beat + 2.9 * each)])


def _puffs(view: View, top: Floats32, before: Callable[[Any, float, float], Any], own: Floats, spots: Floats, depths: Floats, sunlit: Floats,
           light: Light, high: Floats, held: Floats | None = None) -> None:
    """Draw a few puffs of mist of about one depth. ``held``: the pixel their billows hang at, in a film; else at the first of them."""
    deep, size = float(depths.mean()), float(own[:, 3].mean())
    pixel = view.pixel_size(deep)
    wide = np.maximum(own[:, 3] / pixel, 0.5)
    first, last = np.maximum(np.floor((spots - 3.0 * wide[:, None]).min(axis=0)), 0), np.minimum(np.ceil((spots + 3.0 * wide[:, None]).max(axis=0)), (view.width, view.height))
    if (last - first < 2).any():
        return
    # Mist has no fine edges: it is worked out in cells, and drawn between them.
    each = max(float(wide.min()) / 9.0, 1.0)
    across, down = np.arange(first[0], last[0] + each, each), np.arange(first[1], last[1] + each, each)
    flat, steep = np.meshgrid(across, down)
    if held is None or not np.isfinite(held).all():
        place = np.column_stack([(flat.ravel() - spots[0, 0]) * pixel / size, (steep.ravel() - spots[0, 1]) * pixel / size, np.full(flat.size, 0.37 * deep / size)])
    else:  # they rise, and change as they do
        rises = 0.5 * seconds() / math.sqrt(max(size, 0.05))
        place = np.column_stack([(flat.ravel() - held[0]) * pixel / size, (steep.ravel() - held[1]) * pixel / size + rises, np.full(flat.size, 0.6 * rises)])
    billow = 0.6 * noise_at(place / 1.5, 51) + 0.4 * noise_at(place / 0.55 + 7.0, 52)
    billow = _step(0.28, 0.72, billow).reshape(flat.shape)

    def thick(shift: float) -> tuple[Floats, Floats]:
        total, bright = np.zeros(flat.shape), np.zeros(flat.shape)
        for (x, y), reach, much, sun in zip(spots, wide, own[:, 4], sunlit, strict=True):
            near = much * np.exp(-0.5 * (((flat + shift * reach * high[0] - x) / reach) ** 2 + ((steep - shift * reach * high[1] - y) / reach) ** 2))
            total += near
            bright += sun * near
        return total, bright

    here, bright = thick(0.0)
    share = 1.0 - np.exp(-here * (0.35 + 1.3 * billow))
    # What lies between it and the light takes some of it.
    left = (0.4 + 0.6 * np.exp(-0.7 * thick(1.1)[0])) * (0.85 + 0.25 * billow)
    colours = _foamy(light, np.clip(bright / np.maximum(here, 1e-9), 0.0, 1.0) * left) * (0.8 + 0.3 * left)[..., None]
    if view.perspective and (light.haze is not None or light.mist):
        middle = np.average(own[:, :3], axis=0, weights=own[:, 4])
        colours = _air(view, np.broadcast_to(middle, (flat.size, 3)).copy(), colours.reshape(-1, 3), light).reshape(colours.shape)
    values = np.concatenate([share[..., None], share[..., None] * colours], axis=-1).astype(np.float32)
    rows, columns = np.arange(int(first[1]), int(last[1])), np.arange(int(first[0]), int(last[0]))
    values = _between(_between(values, (rows + 0.5 - first[1]) / each, 0), (columns + 0.5 - first[0]) / each, 1)
    spot = (slice(rows[0], rows[-1] + 1), slice(columns[0], columns[-1] + 1))
    seen = top[spot][..., :3]
    seen += (before(spot, deep, size)[..., None] * (values[..., 1:] - values[..., :1] * seen)).astype(np.float32)


def _between(values: Any, at: Any, axis: int) -> Any:
    """Values between the rows (or columns) of cells."""
    low = np.clip(np.floor(at).astype(np.int64), 0, values.shape[axis] - 2)
    share = np.clip(at - low, 0.0, 1.0).astype(np.float32).reshape((-1, 1, 1) if axis == 0 else (1, -1, 1))
    return np.take(values, low, axis=axis) * (1.0 - share) + np.take(values, low + 1, axis=axis) * share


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


def _grained(sight: Sight, part: Any, places: Floats, base: Floats) -> None:
    """Give the ground near by its gravel: patches of lighter and darker, each size of them for as far as it can be told apart."""
    much = np.array([float(cast(Any, entry.owner).get(GRAIN, 0.0)) for entry in sight.parts])[part]
    view = sight.view
    wide = view.pixel_size(1.0) * (np.linalg.norm(places - view.eye, axis=1) if view.perspective else np.ones(len(places)))
    here = np.flatnonzero((much > 0.0) & (wide < 0.5 * _GRAINS[0][0]))
    if not len(here):
        return
    lighter = np.zeros(len(here))
    for k, (size, strong) in enumerate(_GRAINS):
        share = _step(2.0, 5.0, size / wide[here])
        some = np.flatnonzero(share > 0.0)
        if len(some):
            # Stones have borders: what lies between two shades is little.
            lighter[some] += strong * share[some] * (2.0 * _step(0.36, 0.64, noise_at(places[here[some]] / size, 91 + k)) - 1.0)
    base[here] *= (1.0 + much[here] * lighter)[:, None]


def _on_figure(sun: Floats) -> Floats:
    """The sunlight (linear) that a drawn figure is shown in: paler than on the land, and no brighter than leaves its colours, or a low sun turns skin yellow."""
    most = max(float(np.max(sun)), 1e-9)
    hue = sun / most
    return min(most, _FULL_SUN) * (hue + _PALER * (1.0 - hue))


def _pale(colours: Floats) -> Floats:
    """How near white each colour is, 0 to 1: silver hair and white cloth, not gold and no clear blue."""
    return np.asarray(_step(0.25, 0.65, colours @ _GREY) * _step(0.7, 0.4, 1.0 - colours.min(axis=1) / np.maximum(colours.max(axis=1), 1e-6)))


def _taken_on(colours: Floats, much: Any) -> Floats:
    """Pale things with less of their own hue: in a golden light silver hair is cream, while blue cloth stays blue and gold stays gold."""
    share = (np.asarray(much) * _pale(colours))[:, None]
    return (colours + _TAKES_ON * share * ((colours @ _GREY)[:, None] - colours)) * (1.0 - share * (0.0, 0.05, 0.0))


def _about_figure(base: Floats, normals: Floats, viewer: Floats, toward: Floats, sun: Floats) -> Floats:
    """What reaches the shade of a figure from the land it stands in: the sun from behind it, creeping round to what faces that way, and
    from below what the ground throws back, warm and dim."""
    behind_it = np.clip(-(viewer @ toward), 0.0, 1.0)
    turned = np.einsum("nk,nk->n", normals, viewer)
    across = toward - (viewer @ toward)[:, None] * viewer
    across /= np.maximum(np.linalg.norm(across, axis=1), 1e-6)[:, None]
    creeps = _CREEPS * behind_it * np.clip(1.0 - np.maximum(turned, 0.0), 0.0, 1.0) ** 1.5 * np.clip(0.25 + np.einsum("nk,nk->n", normals, across), 0.0, 1.0)
    below = _THROWN_UP * np.clip(0.15 - normals[:, 2], 0.0, 1.0)
    return (creeps[:, None] + below[:, None] * (0.9, 1.0, 0.55)) * sun * (0.75 * base + 0.06)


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
    """What a view shows, in the light of its scene, top row first. ``sight``: of all but the falls (``beside_falls``)."""
    from .. import toon

    view = sight.view
    given = light_of(bpy.context.scene)
    if light is not None:
        given = dataclasses.replace(given, toward=cast("tuple[float, float, float]", tuple(light)), cast=None)
    toward, sunward = (np.array(way, dtype=np.float64) / np.linalg.norm(way) for way in (given.comes, given.toward))
    top = np.empty((view.height, view.width, 4), dtype=np.float32)
    top[...] = (*BACKGROUND, 1.0)
    covered = sight.part >= 0
    if view.perspective:
        behind(top, view, covered)
    top[..., :3] = linear(top[..., :3].astype(np.float64))
    veil = _veiled(sight, only, given, toward)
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
        hewn = np.array([_SKIMS * float(cast(Any, entry.owner).data.get(HEWN, 0.0)) for entry in sight.parts])
        sunlit, free = _shadowed(sight, _on_the_curve(sight, rows, columns, part, places, backs), facing, away, toward, only, sheer, hewn[part] if hewn.any() else None, given.soft)
        del facing
        clouded = None
        if (given.clouds > 0.0 or given.shaded) and toward[2] > 0.0:
            clouded = _clouded(places, toward, given)
            sunlit, free = np.minimum(sunlit, clouded), np.minimum(free, clouded)
        through = _let_through(sight, part, places, toward, only, None if clouded is None else given)
        # Of a shadow on water little is seen: most of its light is the sky's, thrown back.
        wet = np.array([WATER in entry.owner for entry in sight.parts])
        foam = foam_on(sight, part, rows, columns) if wet.any() else np.zeros(0)
        if wet.any():
            washed(sight, part, places, base, foam)
        _grained(sight, part, places, base)
        if (pale := sheen([entry.owner for entry in sight.parts], part, places)) is not None:
            base = base * pale[:, None]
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
        # A large picture has millions of pixels, and each of these lists a number or three for each: they go as soon as they were of use.
        del filled, free
        triangles = sight.triangle[rows, columns]
        for k, here in by_part(part):
            own = toon.settings_of(sight.parts[k].owner)
            if own is None:
                continue
            sunlit[here] = 1.0 - float(cast(Any, sight.parts[k].owner).get(CAST_ON, 1.0)) * (1.0 - sunlit[here])
            found, is_lit, face = _toon_part(sight, k, own, (rows[here], columns[here], triangles[here]), base[here], normals[here], viewer[here],
                                             toward, sunlit[here])
            if min(own.shadow_tint[:3]) > 0.999:  # it shines of itself: neither sun nor corners change it
                colours[here] = found
                corner[here] = 0.0
                continue
            if shaped[k]:
                found *= 1.0 + (open_[here] - 1.0) * (1.0 - is_lit[:, None])
            if given.bind > 0.0:
                # Its own shade was mixed for no scene: in a dark valley a figure stands there as if cut out and laid upon it.
                tone = np.minimum(shade / linear(np.array(Light().shade)), 1.5) ** given.bind
                tone = _BOUND_DEEP ** given.bind * (float(tone.mean()) + _BOUND_HUE * (tone - float(tone.mean())))
                worn, has_skin = _is_worn(sight.parts[k].owner), own.face_group is not None  # what has a face is skin
                if worn:
                    tone *= _BOUND_WORN ** given.bind
                if has_skin:
                    tone += _BOUND_SKIN * (1.0 - tone)
                dull = found + _BOUND_GREY * given.bind * ((found @ _GREY)[:, None] - found)
                faced = 0.82 + 0.36 * up[here]
                if worn and not has_skin:  # in two tones, as it is drawn
                    faced = _SHADES[0] + (_SHADES[1] - _SHADES[0]) * (0.3 * up[here] + 0.7 * _step(0.40, 0.60, up[here]))
                    faced = faced * (1.0 + given.bind * _pale(base[here])[:, None] * (_PALE_SHADE - 1.0))
                found += (dull * tone * faced - found) * (1.0 - is_lit[:, None])
                if worn:
                    found += given.bind * _about_figure(base[here], normals[here], viewer[here], sunward, sun) * (1.0 - is_lit[:, None])
                if has_skin:
                    found *= 1.0 + given.bind * (_ROSY - 1.0) * is_lit[:, None]
                elif worn:
                    found = _taken_on(found, is_lit * given.bind)
            colours[here] = found * (1.0 + (_on_figure(sun) - 1.0) * is_lit[:, None])
            if through is not None:
                # What comes out on this side took the way through all of it: its colour is fuller than what is thrown back.
                colours[here] += _GLEAMS * (through[here] * (1.0 - is_lit))[:, None] * sun * base[here] * np.sqrt(base[here])
            if face.any():
                # A face stays clean: its form is in its own shadow and lines. So does the forehead over it, or a gap in the fringe shows an edge.
                height = places[here] @ (sight.parts[k].matrix[:3, :3] @ np.array(own.up))
                chin, brow = float(height[face].min()), float(height[face].max())
                corner[here] *= np.where(face, 0.2, 1.0 - 0.8 * _step(chin, max(0.5 * (chin + brow), chin + 1e-6), height))[:, None]
        del viewer, open_, triangles, up, through, sunlit
        looks = [toon.settings_of(entry.owner) for entry in sight.parts]
        stands = np.array([own is not None and _is_worn(entry.owner) for own, entry in zip(looks, sight.parts, strict=True)] + [False], dtype=np.bool_)
        if given.bind > 0.0 and stands.any():
            corner = np.maximum(corner, given.bind * _underfoot(sight, stands, part, places)[:, None])
        corner[wet[part]] = 0.0  # a shore is no fold of the water
        colours *= 1.0 + (_CORNER - 1.0) * corner * (0.75 - 0.4 * bright)
        if (lamplight := thrown(sight, part, places, normals, only)) is not None:
            colours += np.where(wet[part], 0.0, 1.0)[:, None] * lamplight * base
        _through_hair(sight, looks, rows, columns, part, places, colours)
        if (rim := _edged(sight, given, sunward, covered)) is not None:
            caught = np.where(wet[part], 0.0, rim[rows, columns])[:, None]
            caught[grown] *= 0.3  # it glows of itself, and a line round every leaf is a scribble
            edge = sun * (0.55 * base + 0.3)
            if given.bind > 0.0:  # on a figure it is golden on white cloth and on dark
                edge += np.where(stands[part], given.bind, 0.0)[:, None] * (sun * _GOLDEN * (0.4 * base + 0.5) - edge)
            # Laid over white cloth, gold is white: in the scene's shade it takes the place of what is there.
            colours += caught * edge - given.bind * np.minimum(caught, 1.0) * stands[part][:, None] * colours
            del caught, edge
        del rim, base, corner, bright, normals
        # The air lies over what water mirrors too, so water comes last.
        on_water, under = wet[part], None
        for here in (np.flatnonzero(~on_water), np.flatnonzero(on_water)):
            if not len(here):
                continue
            if veil is not None and on_water[here[0]]:  # it is mirrored too
                under = top[veil.rows, veil.columns, :3].copy()
                veil.over(top)
            seen = colours[here]
            if on_water[here[0]]:
                seen, clear = _over_its_bed(sight, only, given, toward, rows[here], columns[here], part[here], places[here], seen, foam[here], shone[here])
                seen = mirrored(sight, top, rows[here], columns[here], places[here], seen, sunward, sun, clear, foam[here])
            if view.perspective and (given.haze is not None or given.mist):
                seen = _air(view, places[here], seen, given)
            top[rows[here], columns[here], :3] = seen
        ink = np.array([(0.0, 0.0, 0.0) if own is None else own.outline_color[:3] for own in looks])
        if veil is not None and under is not None:  # and drawn last, over lines and all
            dry = ~np.append(wet, False)[sight.part[veil.rows, veil.columns]]
            top[veil.rows[dry], veil.columns[dry], :3] = under[dry]
        edge_lines(sight, top, covered, places, flat, ink, [0.0 if own is None else own.outline_width for own in looks])
    if veil is not None:
        veil.over(top)
    _misted(sight, only, top, given, toward, veil)
    out = top[..., :3]
    if given.beams > 0.0 and view.perspective:
        spots, deep = view.project((view.eye + sunward * FAR)[None])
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
