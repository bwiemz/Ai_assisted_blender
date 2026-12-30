# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The step of ``agent.hand.do`` that lets water fall over a cliff, as painters of backgrounds draw it.

The water follows the rock from its lip, springs off what stands out and never goes back in under it. It is no sheet but many
streams beside and over each other, thin enough that the rock shows between them and through them; they spread as they fall and tear
into clots. It is white where it bends over and where it strikes. Spray flies up where it lands, and fine mist stands over that and
drifts off over the water; both are no things but places at which a lit picture draws them (``MIST``).
"""

from __future__ import annotations

__all__ = ("fall",)

import math
from collections.abc import Sequence
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import number, shown, whole
from ._eyes import visible
from ._finish import finish
from ._paint import new_image, new_material, noise_at, paint, with_image
from ._picture import encoded
from ._pixels import write_part
from ._water import FALLING, MIST, WATER
from ._work import (
    LAID_OUT,
    Work,
    box_of,
    check_colour,
    linear,
    path_arg,
    resampled,
    smoothed,
)

Floats = npt.NDArray[np.float64]
Floats32 = npt.NDArray[np.float32]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]

_ACROSS = 14  # faces of the sheet, from side to side
_SIZE = 1024
_BESIDE = 1.25  # of the width it was given, how wide the sheet is: its outermost streams are single threads
_ROWS = 160  # of faces, from the lip to the foot of a fall that is large in the picture
_PER_STREAM = 8.0  # threads: about so many make one of the streams that a fall parts into


def fall(work: Work, *, path: object, width: object = 40, on: str | None = None, colour: object = "#ffffff", deep: object = "#7cc8e6",
         strands: int = 26, foam: float = 1.0, mist: float = 1.0, name: str = "Fall", seed: int = 0) -> dict[str, Any]:
    """Let water fall over a cliff, from the first point of ``path`` to its last."""
    points = path_arg(path, "path", least=2)
    listed = isinstance(width, (Sequence, np.ndarray)) and not isinstance(width, str)
    widths = np.array([number(entry, "width", low=1.0, high=4000.0) for entry in (cast("Sequence[object]", width) if listed else [width])])
    if not len(widths):
        raise ValueError("width: give a number of pixels, or one for each part of the way")
    many, spray = whole(strands, "strands", low=0, high=400), number(foam, "foam", low=0.0, high=4.0)
    hazy = number(mist, "mist", low=0.0, high=3.0)
    if not isinstance(cast(object, name), str) or not name:
        raise TypeError(f"name must be a name, not {shown(name)}")
    noise = np.random.default_rng(whole(seed, "seed", low=0, high=10**6))
    light, dark = _down_the_way(colour, "colour"), _down_the_way(deep, "deep")
    cliff = work.target(points, on, edit=False)

    line = smoothed(points) if len(points) > 2 else points
    length = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
    line = resampled(line, max(length / _ROWS, 1.2))[0]
    seen, spot = work.parts_of(cliff), np.round(line).astype(np.int64)
    there = seen[np.clip(spot[:, 1], 0, seen.shape[0] - 1), np.clip(spot[:, 0], 0, seen.shape[1] - 1)]
    if not there[0] and there.any() and (over := int(there.argmax())) < 0.4 * len(line):  # drawn from above the edge: it begins at it
        line = line[max(over - 1, 0):]
        work.note(f"fall: the rock's edge is at [{line[0][0]:.0f}, {line[0][1]:.0f}], and it begins there")
    rows = len(line)
    if length < 6.0 or rows < 3:
        raise ValueError("path: water falls at least 10 pixels")
    share = np.linspace(0.0, 1.0, rows)
    half = 0.5 * np.interp(share, np.linspace(0.0, 1.0, max(len(widths), 2)), widths if len(widths) > 1 else np.repeat(widths, 2))
    places, struck, breaks = _sheet(work, cliff, line, half)
    down = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(places[:, _ACROSS // 2], axis=0), axis=1))])
    wide = float(np.median(np.linalg.norm(places[:, -1] - places[:, 0], axis=1))) / _BESIDE
    u, v = np.meshgrid(np.linspace(0.0, 1.0, _ACROSS + 1), 1.0 - down / max(float(down[-1]), 1e-9))
    index = np.arange(rows * (_ACROSS + 1)).reshape(rows, -1)
    faces = np.stack([index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]], axis=-1).reshape(-1, 4)
    obj = _made(work, name, places.reshape(-1, 3), faces, np.column_stack([u.ravel(), v.ravel()]))
    image = new_image(work, obj, _SIZE, np.ones(3), alpha=True)
    texels = np.linspace(0.0, down[-1], _SIZE)
    white, over = np.interp(texels, down, struck), np.zeros((_SIZE, _SIZE))
    if breaks.any():
        across = np.linspace(0.0, 1.0, _SIZE)
        rows_ = np.array([np.interp(across, np.linspace(0.0, 1.0, breaks.shape[1]), row) for row in breaks])
        at = np.interp(texels, down, np.arange(rows, dtype=np.float64))
        low = np.minimum(at.astype(np.int64), rows - 2)
        over = rows_[low] + (at - low)[:, None] * (rows_[low + 1] - rows_[low])
    torn = max(1.0 - spray / 0.3, 0.0)
    write_part(image, 0, 0, np.round(255.0 * _picture(light, dark, white, over, torn, float(down[-1]) / (_BESIDE * wide), many, noise)).astype(np.uint8))
    material = new_material(work, name, np.ones(3))
    cast(bpy.types.Mesh, obj.data).materials.append(material)
    with_image(work, obj, 0, image, "UVMap")
    _ = finish(work, on=obj.name, kind="GLOW")
    _see_through(obj, image)
    obj[FALLING] = True
    obj.visible_shadow = False  # the sun shines through it
    if spray > 0.0:
        _churned(work, _middle(places[-1]), wide, noise)
    if hazy > 0.0 or spray > 0.0:
        obj[MIST] = _mist(_middle(places[-1]), wide, float(down[-1]), hazy, spray, -work.view.direction, noise, obj).ravel().tolist()
    work.marks.append(line)
    return {"made": obj.name, "on": cliff.name, "lip": [round(float(value), 1) for value in line[0]], "metres": [round(wide, 2), round(float(down[-1]), 2)]}


def _down_the_way(value: object, name: str) -> Floats:
    """One colour, or several from the lip down: linear, one for each texel's row, x 1 x 3."""
    several = isinstance(value, (list, tuple)) and len(value) > 0 and isinstance(value[0], (str, list, tuple))
    colours = np.array([linear(check_colour(entry, name)) for entry in (cast("Sequence[object]", value) if several else [value])])
    share = np.linspace(0.0, 1.0, _SIZE)
    return np.stack([np.interp(share, np.linspace(0.0, 1.0, max(len(colours), 2)), np.resize(colours[:, k], max(len(colours), 2))) for k in range(3)], axis=1)[:, None]


def _edge(seen: Bools, start: Floats, back: Floats, far: int) -> Floats | None:
    """How far each of a row of places is before the edge of the rock, in pixels along ``back``, below 0 when it is over it; None where the rock goes
    on behind them, so that no edge is there."""
    reach = np.arange(-far, far + 1)
    spots = np.round(start[None] + reach[:, None, None] * back[None]).astype(np.int64)
    inside = (spots >= 0).all(axis=2) & (spots[..., 0] < seen.shape[1]) & (spots[..., 1] < seen.shape[0])
    on = np.zeros(inside.shape, dtype=bool)
    on[inside] = seen[spots[inside][:, 1], spots[inside][:, 0]]
    ends = on & ~np.concatenate([on[1:], on[-1:]])  # rock here and none one pixel farther back
    if ends.any(axis=0).mean() < 0.7:
        return None
    first = np.where(ends.any(axis=0), reach[np.abs(np.where(ends, reach[:, None], 10**6)).argmin(axis=0)], 0)
    return first.astype(np.float64)


def _sheet(work: Work, cliff: bpy.types.Object, line: Floats, half: Floats) -> tuple[Floats, Floats, Floats]:
    """Where water flows: rows x across x 3; how hard it strikes something about each row; and where in it, rows x across, it breaks over an edge, as
    over each step of a stair."""
    along = np.gradient(line, axis=0)
    along /= np.maximum(np.linalg.norm(along, axis=1), 1e-9)[:, None]
    across = np.column_stack([along[:, 1], -along[:, 0]])
    if across[0, 0] < 0.0:
        across = -across
    side = np.linspace(-1.0, 1.0, _ACROSS + 1)
    half = _BESIDE * half
    # Its sides are uneven, each in its own way, but water does not wind down a cliff: what is ragged about them is its threads.
    coarse = len(line) / max(min(len(line), 60), 1)  # rows for one of the sixty that what follows was measured in
    ragged = noise_at(np.column_stack([np.tile(np.arange(len(line)) / (14.0 * coarse), 2), np.repeat((0.0, 40.0), len(line)), np.zeros(2 * len(line))]), 5).reshape(2, -1) - 0.5
    sides = 1.0 + 0.16 * np.linspace(0.4, 1.0, len(line))[:, None] * np.where(side[None] < 0.0, ragged[0][:, None], ragged[1][:, None]) * np.abs(side)
    pixels = line[:, None] + (side * half[:, None] * sides)[..., None] * across[:, None]
    # It comes over its lip where the rock is lowest first: in two or three tongues, not in a round whole.
    bent = 0.16 + 0.13 * np.sin(4.0 * side + 0.7) + 0.09 * np.sin(9.0 * side + 2.0) + 0.1 * side ** 2
    later = half[0] * np.maximum(bent, 0.0)
    if (edge := _edge(work.parts_of(cliff), pixels[0], -along[0], max(round(0.45 * float(half[0])), 3))) is not None:
        later = 0.2 * later - edge  # and where one sees the rock's own edge, that is its lip
    pixels += (later[None] * (half / half[0])[:, None] * np.linspace(1.0, 0.0, len(line))[:, None] ** 3)[..., None] * along[:, None]
    found = work.places(pixels.reshape(-1, 2), cliff)[0].reshape(len(line), -1, 3)
    good = np.isfinite(found).all(axis=2)
    if good.mean() < 0.4:
        raise ValueError(f"path: most of the way is not on {cliff.name!r}; draw it down the face of the cliff, or give the cliff as 'on'")
    # The rays through the pixels: a place is start + depth * ray.
    ray = work.on_plane(pixels.reshape(-1, 2), 2.0) - work.on_plane(pixels.reshape(-1, 2), 1.0)
    start = work.on_plane(pixels.reshape(-1, 2), 1.0) - ray
    outward = -np.median(ray, axis=0)
    outward[2] = 0.0
    if np.linalg.norm(outward) < 0.25 * np.linalg.norm(np.median(ray, axis=0)):
        raise ValueError("a fall is drawn from before the cliff, not from above it: look with stand and toward")
    outward /= np.linalg.norm(outward)
    # How far out the rock stands in each place; where it does not show, as in the row's middle.
    out = np.where(good, np.einsum("rck,k->rc", np.where(good[..., None], found, 0.0), outward), np.nan)
    rows_ = np.arange(len(line))
    level = np.array([np.nanmedian(row) if np.isfinite(row).any() else np.nan for row in out])
    known = np.isfinite(level)
    level = np.interp(rows_, rows_[known], level[known])
    pixel = work.view.pixel_size(max(float(np.median(work.view.project(found[good])[1])), 1e-3))
    lift = 0.05 * float(np.median(half)) * pixel + 1.5 * pixel
    out = np.where(np.isfinite(out), out, level[:, None])
    out = np.clip(out, level[:, None] - 0.9 * half[:, None] * pixel, level[:, None] + 0.9 * half[:, None] * pixel)
    raw = out.copy()
    for axis in (0, 1):  # over what stands out, not round it: else rock pokes through between two of its corners
        padded = np.pad(out, [(1, 1) if k == axis else (0, 0) for k in (0, 1)], mode="edge")
        out = np.maximum(np.maximum(np.take(padded, np.arange(out.shape[axis]), axis), np.take(padded, np.arange(out.shape[axis]) + 2, axis)), out)
    for _ in range(3):  # water is no wider awake to a rock's edges than this
        out[:, 1:-1] = 0.25 * out[:, :-2] + 0.5 * out[:, 1:-1] + 0.25 * out[:, 2:]
    held = np.maximum.accumulate(out, axis=0)
    struck = np.concatenate([[0.0], np.diff(held, axis=0).mean(axis=1)]) / max(lift, 1e-9)
    breaks = np.diff(np.maximum.accumulate(raw, axis=0), axis=0, prepend=raw[:1]) / max(2.0 * pixel, 1e-9)
    padded = np.pad(breaks, ((1, 1), (0, 0)))
    breaks = np.clip(0.5 * padded[:-2] + padded[1:-1] + 0.5 * padded[2:], 0.0, 1.0)
    struck *= coarse
    for _ in range(max(round(4 * coarse ** 2), 1)):
        held[1:-1] = np.maximum(0.25 * held[:-2] + 0.5 * held[1:-1] + 0.25 * held[2:], out[1:-1])
        struck[1:-1] = 0.25 * struck[:-2] + 0.5 * struck[1:-1] + 0.25 * struck[2:]
    held = held + lift * (1.0 + 0.6 * (1.0 - side ** 2))
    flat = ray @ outward
    depth = (held.ravel() - start @ outward) / np.where(np.abs(flat) < 1e-9, -1e-9, flat)
    places = (start + depth[:, None] * ray).reshape(len(line), -1, 3)
    # At its lip it comes from behind the edge.
    places[0] -= 3.0 * lift * outward
    return places, np.clip(struck, 0.0, 1.0), breaks


def _middle(foot: Floats) -> Floats:
    """The part of a fall's foot that it was drawn as wide as: beside it land single threads."""
    centre = foot.mean(axis=0)
    return centre + (foot - centre) / _BESIDE


def _mist(foot: Floats, wide: float, high: float, much: float, spray: float, toward: Floats, noise: np.random.Generator,
          obj: bpy.types.Object) -> Floats:
    """Puffs of fine water over the foot of a fall: place in the object's own space, size and thickness of each. They stand up highest in
    the middle, drift to one side, and lie low on the water far beyond where it lands. Under them is spray: small and dense ones, all along
    where the water strikes."""
    many = 56
    along = foot[-1] - foot[0]
    outward = np.cross(along, (0.0, 0.0, 1.0))
    outward *= math.copysign(1.0, float(outward @ toward)) / max(float(np.linalg.norm(outward)), 1e-9)
    low = noise.random(many) < 0.55
    beside = np.where(low, 0.95, 0.5) * noise.normal(size=many)
    up = np.where(low, 0.05, 1.0) * noise.random(many) ** 1.4
    drift = 0.35 * math.copysign(1.0, noise.random() - 0.5) * up
    size = wide * np.where(low, 0.2, 0.17) * (0.7 + 0.8 * noise.random(many))
    stands = min(1.15 * wide, 0.5 * high)
    places = foot.mean(axis=0) + 0.5 * (beside + drift)[:, None] * along
    places[:, 2] = foot[:, 2].min() + 0.45 * size + stands * up * np.exp(-0.7 * beside ** 2)
    puffs = np.column_stack([places, size, much * np.where(low, 0.3, 0.34 - 0.22 * up)])
    few = round(46 * min(spray, 3.0)) if spray > 0.0 else 0
    beside, up = np.clip(0.55 * noise.normal(size=few), -1.25, 1.25), noise.random(few) ** 1.7
    crest = np.maximum(1.0 - (np.abs(beside) / 1.3) ** 2, 0.0) * (0.7 + 0.3 * np.sin(7.0 * beside + 6.3 * noise.random()))
    size = wide * (0.03 + 0.045 * noise.random(few)) * (1.0 - 0.3 * up)
    places = foot.mean(axis=0) + 0.5 * beside[:, None] * along
    places += 0.8 * size[:, None] * outward  # it flies out from there
    places[:, 2] = foot[:, 2].min() + 0.4 * size + min(0.34 * wide, 0.2 * high) * min(spray, 2.0) ** 0.5 * up * crest
    puffs = np.concatenate([puffs[puffs[:, 4] > 0.0], np.column_stack([places, size, 0.95 - 0.5 * up])])
    puffs[:, :3] -= np.array(obj.matrix_world, dtype=np.float64)[:3, 3]  # it is new: neither turned nor scaled
    return puffs


def _churned(work: Work, foot: Floats, wide: float, noise: np.random.Generator) -> None:
    """Paint the water a fall lands in: white where it lands, and rings that run out from there."""
    middle = foot.mean(axis=0)
    into = next((obj for obj in visible() if WATER in obj and (box_of(obj)[0][:2] <= middle[:2]).all() and (box_of(obj)[1][:2] >= middle[:2]).all()), None)
    if into is None:
        return
    middle[2] = float(box_of(into)[1][2])
    across = foot[-1] - foot[0]
    across /= max(float(np.linalg.norm(across)), 1e-9)
    toward = np.cross(across, (0.0, 0.0, 1.0))
    toward *= math.copysign(1.0, float(toward @ (work.view.eye - middle)))

    def ring(reach: float, first: float, last: float) -> Floats:
        turn = np.linspace(first, last, 18)[:, None]
        return work.view.project(middle + wide * reach * (np.cos(turn) * across + 0.75 * np.sin(turn) * toward))[0]

    pixel = wide / work.view.pixel_size(max(float(work.view.project(middle[None])[1][0]), 1e-3))
    if float(np.ptp(ring(1.65, 0.0, math.pi)[:, 1])) < 5.0:  # from as low as this, nothing of it would show
        return
    seen = work.parts_of(into)

    def shows(path: Floats) -> bool:
        spots = np.round(path).astype(np.int64)
        good = (spots >= 0).all(axis=1) & (spots[:, 0] < seen.shape[1]) & (spots[:, 1] < seen.shape[0])
        return bool(good.all()) and bool(seen[spots[:, 1], spots[:, 0]].mean() > 0.6)

    for reach, amount in ((0.95, 0.35), (0.7, 0.6), (0.5, 0.9)):
        area = np.concatenate([ring(reach, 0.0, math.pi), ring(0.2 * reach, math.pi, 0.0)])
        _ = paint(work, on=into.name, area=area.tolist(), colour="#ffffff", opacity=amount, softness=max(2.0, 0.06 * pixel), grain=0.6,
                  grain_size=max(2.0, 0.1 * pixel), seed=int(noise.integers(1000)))
    for reach in (0.75, 1.0, 1.3, 1.65):
        for _ in range(3):
            first = 0.1 + 2.0 * noise.random()
            path = ring(reach * (0.95 + 0.1 * noise.random()), first, min(first + 0.35 + 0.8 * noise.random(), 3.05))
            if shows(path):
                _ = paint(work, on=into.name, path=path.tolist(), width=max(1.2, 0.022 * pixel * (1.6 - 0.5 * reach)), taper=True, colour="#ffffff",
                          opacity=1.0 - 0.35 * reach, hardness=0.8)


def _made(work: Work, name: str, places: Floats, faces: Ints, uv: Floats) -> bpy.types.Object:
    middle = 0.5 * (places.min(axis=0) + places.max(axis=0))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata((places - middle).tolist(), [], faces.tolist(), shade_flat=False)
    layer = cast(Any, mesh.uv_layers.new(name="UVMap"))
    layer.uv.foreach_set("vector", uv[faces.ravel()].astype(np.float32).ravel())
    mesh[LAID_OUT] = len(mesh.polygons)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = middle.tolist()
    collection = bpy.context.collection
    assert collection is not None
    collection.objects.link(obj)
    bpy.context.view_layer.update()
    _ = work.made(obj)
    return obj


def _eased(low: float, high: float, x: Any) -> Any:
    t = np.clip((x - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _threads(slender: float, many: int, noise: np.random.Generator) -> tuple[Floats32, Floats32]:
    """How thick water lies at each texel of a fall's picture, row 0 its lip, and how much of that is white. ``slender``: how many times
    as high as wide it is. It falls in a few streams with rock between them, each of many threads: broad thin ones, and fine ones over
    and beside these that tear into clots, round in front and thin behind."""
    across, down = (np.arange(_SIZE, dtype=np.float32) + 0.5) / _SIZE, (np.arange(_SIZE, dtype=np.float32) + 0.5) / _SIZE
    fallen = np.sqrt(down * slender)  # it falls faster and faster: what it is drawn out to grows with the time it takes
    streams = max(round(many / _PER_STREAM / max(slender / 1.8, 1.0)), 1)
    apart = np.cumsum(noise.uniform(0.45, 1.6, streams + 1))
    middles = 0.17 + 0.66 * (apart[:-1] - apart[0]) / max(float(apart[-2] - apart[0]), 1e-9) if streams > 1 else np.array([0.5])
    share = noise.uniform(0.25, 1.0, streams) ** 1.5
    reach = (0.34 if streams > 1 else 0.24) / streams * (0.35 + 0.65 * share)
    thick, white = np.zeros((_SIZE, _SIZE), dtype=np.float32), np.zeros((_SIZE, _SIZE), dtype=np.float32)

    def thread(out: float, first: float, last: float, half: float, much: float, lean: float, spreads: float) -> tuple[Floats32, Floats32]:
        one = int(noise.choice(streams, p=share / share.sum()))
        at = float(np.clip(middles[one] + noise.normal() * out * reach[one], 0.07, 0.93))
        sway = 0.009 * np.sin(6.3 * (noise.uniform(1.2, 3.0) * down + noise.random())) * np.minimum(4.0 * down, 1.0)
        way = 0.5 + (at - 0.5) * (1.0 + 0.16 * down) + lean * (down - first) + sway
        wide = half * (0.8 + spreads * np.sqrt(np.maximum(down - first, 0.0)))
        clot = np.mod(fallen * noise.uniform(1.3, 2.6) + noise.random(), 1.0)
        front = 1.0 - _eased(0.86, 1.0, clot)
        lies = much * np.sqrt(half / wide) * _eased(first - 0.01, first + 0.06, down) * (1.0 - _eased(last - 0.4, last, down))
        if spreads > 1.3:
            wide = wide * (0.45 + 0.55 * _eased(0.0, 0.3, clot) * front)
        form = np.exp(-0.5 * ((across[None] - way[:, None]) / wide[:, None]) ** 2)
        return (lies[:, None] * form).astype(np.float32), ((lies * _eased(0.0, 0.8, clot) * front)[:, None] * form * form).astype(np.float32)

    for _ in range(max(many // 2, 4)):
        last = 1.6 if noise.random() < 0.75 else noise.uniform(0.6, 1.0)
        body, crest = thread(0.45, 0.0, last, 0.022 + 0.02 * noise.random(), noise.uniform(0.35, 0.7), 0.02 * noise.normal(), 1.1)
        thick += body
        white += 0.35 * crest
    for _ in range(max(2 * many, 8)):
        first = 0.0 if noise.random() < 0.55 else noise.uniform(0.05, 0.7)
        last = 1.5 if noise.random() < 0.5 else first + noise.uniform(0.3, 0.8)
        body, crest = thread(0.95, first, last, 0.0035 + 0.01 * noise.random() ** 1.5, noise.uniform(0.4, 1.0), 0.045 * noise.normal(), 1.6)
        thick += 0.8 * body
        white += crest
    return thick, white


def _picture(light: Floats, dark: Floats, struck: Floats, breaks: Floats, torn: float, slender: float, many: int, noise: np.random.Generator) -> Floats:
    """The colours of falling water, as displayed, row 0 its foot, and how much each texel hides of what is behind it; ``struck``: how white
    each row is, from the lip down; ``breaks``: where it goes over an edge; ``torn``: how much its end is a fringe of threads."""
    thick, crest = _threads(slender, many, noise)
    x, y = np.meshgrid((np.arange(_SIZE) + 0.5) / _SIZE, (np.arange(_SIZE) + 0.5) / _SIZE)
    fallen, seed = np.sqrt(y * slender), int(noise.integers(1 << 16))

    def grain(over: float, along: float, layer: int, bent: Any = 0.0) -> Floats:
        return noise_at(np.column_stack([((x + bent) * over).ravel(), (fallen * along).ravel(), np.full(x.size, float(layer))]), seed + layer).reshape(x.shape)

    bent = 0.02 * (grain(9.0, 2.2, 3) - 0.5)
    fine = grain(64.0, 2.6, 2, bent)
    thick = thick * (0.45 + 1.1 * _eased(0.3, 0.7, grain(42.0, 1.5, 1, bent))) * (0.6 + 0.8 * fine)
    hides = (1.0 - np.exp(-1.35 * thick)) * _eased(0.0, 0.03, x) * _eased(0.0, 0.03, 1.0 - x)
    white = np.clip(struck[:, None] + _eased(0.05, 0.0, y), 0.0, 1.0)
    if breaks.any():  # white along each edge, a little to and fro, and under it thin water through which one sees the riser
        kernel = np.hanning(161)
        stepped = _eased(0.1, 0.3, np.convolve(breaks.mean(axis=1), kernel / kernel.sum(), mode="same"))[:, None]
        row = np.clip((y + 0.006 * (grain(14.0, 0.0, 5) - 0.5)) * _SIZE, 0, _SIZE - 1).astype(np.int64)
        edge = breaks[row, np.arange(_SIZE)] * _eased(0.35, 0.65, grain(22.0, 7.0, 6))
        white = np.clip(white * (1.0 - 0.7 * stepped) + 1.3 * edge * stepped, 0.0, 1.0)
        thick = thick * (1.0 + stepped * (1.5 * edge - 0.3))
        hides = (1.0 - np.exp(-1.35 * thick)) * _eased(0.0, 0.03, x) * _eased(0.0, 0.03, 1.0 - x)
    if torn > 0.0:
        ends = 1.0 - 0.3 * torn * _eased(0.25, 0.75, grain(26.0, 0.0, 7))
        hides = hides * (1.0 - torn * _eased(0.0, 1.0, (y - ends + 0.14) / 0.14))
    tone = np.clip(0.12 + 0.3 * (1.0 - np.exp(-1.2 * thick)) + 0.75 * (1.0 - np.exp(-1.1 * crest * (0.5 + fine))) + 0.3 * white * (0.4 + fine), 0.0, 1.0)
    colours = dark + tone[..., None] * (light - dark)  # row 0 is the lip here
    return np.concatenate([encoded(colours), np.clip(hides, 0.0, 1.0)[..., None]], axis=-1)[::-1]


def _see_through(obj: bpy.types.Object, image: bpy.types.Image) -> None:
    """Let what is behind a fall show in a render too, where its picture says so."""
    for slot in obj.material_slots:
        tree = None if slot.material is None else slot.material.node_tree
        output = None if tree is None else next((node for node in tree.nodes if node.type == 'OUTPUT_MATERIAL' and cast(Any, node).is_active_output), None)
        if tree is None or output is None or not output.inputs[0].is_linked:
            continue
        links = cast(Any, output.inputs[0]).links
        before = links[0].from_socket
        picture = tree.nodes.new("ShaderNodeTexImage")
        cast(Any, picture).image = image
        mix, clear = tree.nodes.new("ShaderNodeMixShader"), tree.nodes.new("ShaderNodeBsdfTransparent")
        for start, end in ((picture.outputs["Alpha"], mix.inputs[0]), (clear.outputs[0], mix.inputs[1]), (before, mix.inputs[2]), (mix.outputs[0], output.inputs[0])):
            _ = tree.links.new(start, end)
