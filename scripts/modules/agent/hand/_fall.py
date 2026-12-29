# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The step of ``agent.hand.do`` that lets water fall over a cliff, as painters of backgrounds draw it.

The water follows the rock from its lip, springs off what stands out and never goes back in under it. Over it lie strands, each
with a pointed end, which make its edges uneven; it is white where it bends over and where it strikes, and has foam at its foot,
over which fine mist stands.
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
Ints = npt.NDArray[np.int64]

_ACROSS = 14  # faces of the sheet, from side to side
_SIZE = 1024
_WHITE = 0.8  # of the picture's width, the sheet's part; beside it are the colours of strands and foam
_TONES = (0.28, 0.62, 1.0)  # of those, from left to right: how white each is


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
    light, dark = linear(check_colour(colour, "colour")), linear(check_colour(deep, "deep"))
    cliff = work.target(points, on, edit=False)

    line = smoothed(points) if len(points) > 2 else points
    length = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
    line = resampled(line, max(length / 60.0, 3.0))[0]
    seen, spot = work.parts_of(cliff), np.round(line).astype(np.int64)
    there = seen[np.clip(spot[:, 1], 0, seen.shape[0] - 1), np.clip(spot[:, 0], 0, seen.shape[1] - 1)]
    if not there[0] and there.any() and (over := int(there.argmax())) < 0.4 * len(line):  # drawn from above the edge: it begins at it
        line = line[max(over - 1, 0):]
        work.note(f"fall: the rock's edge is at [{line[0][0]:.0f}, {line[0][1]:.0f}], and it begins there")
    rows = len(line)
    if rows < 3:
        raise ValueError("path: water falls at least 10 pixels")
    share = np.linspace(0.0, 1.0, rows)
    half = 0.5 * np.interp(share, np.linspace(0.0, 1.0, max(len(widths), 2)), widths if len(widths) > 1 else np.repeat(widths, 2))
    places, struck, lift = _sheet(work, cliff, line, half)
    # One mesh: the sheet, the strands over it, and foam at its foot. Each has its own part of one picture.
    down = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(places[:, _ACROSS // 2], axis=0), axis=1))])
    wide = float(np.median(np.linalg.norm(places[:, -1] - places[:, 0], axis=1)))
    u, v = np.meshgrid(np.linspace(0.004, _WHITE - 0.012, _ACROSS + 1), 1.0 - share)
    index = np.arange(rows * (_ACROSS + 1)).reshape(rows, -1)
    parts = [(places.reshape(-1, 3), np.stack([index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]], axis=-1).reshape(-1, 4),
              np.column_stack([u.ravel(), v.ravel()]))]
    parts += [_strand(places, lift, noise) for _ in range(many)]
    if spray > 0.0:
        parts += _foam(places[-1], work.view.eye if work.view.perspective else None, wide, spray, noise)
    obj = _joined(work, name, parts)
    image = new_image(work, obj, _SIZE, np.ones(3))
    pixels = np.full((_SIZE, _SIZE, 4), 255, dtype=np.uint8)
    pixels[..., :3] = np.round(255.0 * _picture(light, dark, np.interp(np.linspace(1.0, 0.0, _SIZE), share, struck), float(down[-1]) / wide, int(noise.integers(1 << 16))))
    write_part(image, 0, 0, pixels)
    cast(bpy.types.Mesh, obj.data).materials.append(new_material(work, name, np.ones(3)))
    with_image(work, obj, 0, image, "UVMap")
    _ = finish(work, on=obj.name, kind="GLOW")
    obj[FALLING] = True
    if spray > 0.0:
        _churned(work, places[-1], wide, noise)
    if hazy > 0.0:
        obj[MIST] = _mist(places[-1], wide, hazy, noise, obj).ravel().tolist()
    work.marks.append(line)
    return {"made": obj.name, "on": cliff.name, "lip": [round(float(value), 1) for value in line[0]], "metres": [round(wide, 2), round(float(down[-1]), 2)]}


def _sheet(work: Work, cliff: bpy.types.Object, line: Floats, half: Floats) -> tuple[Floats, Floats, float]:
    """Where water flows: rows x across x 3; how hard it strikes something in each row; and how thick it lies."""
    along = np.gradient(line, axis=0)
    along /= np.maximum(np.linalg.norm(along, axis=1), 1e-9)[:, None]
    across = np.column_stack([along[:, 1], -along[:, 0]])
    if across[0, 0] < 0.0:
        across = -across
    side = np.linspace(-1.0, 1.0, _ACROSS + 1)
    # Its sides are ragged, each in its own way.
    ragged = noise_at(np.column_stack([np.tile(np.arange(len(line)) / 6.0, 2), np.repeat((0.0, 40.0), len(line)), np.zeros(2 * len(line))]), 5).reshape(2, -1) - 0.5
    sides = 1.0 + 0.55 * np.linspace(0.4, 1.0, len(line))[:, None] * np.where(side[None] < 0.0, ragged[0][:, None], ragged[1][:, None]) * np.abs(side)
    pixels = line[:, None] + (side * half[:, None] * sides)[..., None] * across[:, None]
    # It comes over its lip where the rock is lowest first: in two or three tongues, not in a round whole.
    bent = 0.16 + 0.13 * np.sin(4.0 * side + 0.7) + 0.09 * np.sin(9.0 * side + 2.0) + 0.1 * side ** 2
    pixels += (half[:, None] * np.maximum(bent, 0.0) * np.linspace(1.0, 0.0, len(line))[:, None] ** 3)[..., None] * along[:, None]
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
    for _ in range(3):  # water is no wider awake to a rock's edges than this
        out[:, 1:-1] = 0.25 * out[:, :-2] + 0.5 * out[:, 1:-1] + 0.25 * out[:, 2:]
    held = np.maximum.accumulate(out, axis=0)
    struck = np.concatenate([[0.0], np.diff(held, axis=0).mean(axis=1)]) / max(lift, 1e-9)
    for _ in range(4):
        held[1:-1] = np.maximum(0.25 * held[:-2] + 0.5 * held[1:-1] + 0.25 * held[2:], out[1:-1])
        struck[1:-1] = 0.25 * struck[:-2] + 0.5 * struck[1:-1] + 0.25 * struck[2:]
    held = held + lift * (1.0 + 0.6 * (1.0 - side ** 2))
    flat = ray @ outward
    depth = (held.ravel() - start @ outward) / np.where(np.abs(flat) < 1e-9, -1e-9, flat)
    places = (start + depth[:, None] * ray).reshape(len(line), -1, 3)
    # At its lip it comes from behind the edge.
    places[0] -= 3.0 * lift * outward
    return places, np.clip(struck, 0.0, 1.0), lift


def _tone(which: int) -> float:
    """Where in the picture's width one of the plain tones lies."""
    return _WHITE + (1.0 - _WHITE) * (which + 0.5) / len(_TONES)


def _strand(places: Floats, lift: float, noise: np.random.Generator) -> tuple[Floats, Ints, Floats]:
    """A stream over the sheet, pointed at both ends, or a little beside it: places, faces and where in the picture."""
    rows, across = places.shape[0], places.shape[1] - 1
    first = 0.04 + noise.random() ** 1.5 * 0.7 if noise.random() < 0.7 else 0.04
    last = min(1.0, first + 0.2 + 0.7 * noise.random())
    steps = 12
    t = np.linspace(first, last, steps + 1) * (rows - 1)
    edge = noise.random() < 0.45
    at = (1.0 + 0.06 * noise.random()) * (1.0 if noise.random() < 0.5 else -1.0) if edge else 1.8 * (noise.random() - 0.5)
    sway = at + 0.05 * np.sin(np.linspace(0.0, 2.0 + 3.0 * noise.random(), steps + 1) + 6.3 * noise.random())
    thin = (0.02 + 0.055 * noise.random()) * (1.3 if edge else 1.0) * np.sin(np.linspace(0.06, math.pi * 0.98, steps + 1)) ** 0.7
    row = np.clip(np.floor(t).astype(np.int64), 0, rows - 2)
    part = (t - row)[:, None]

    def spot(side: Floats) -> Floats:
        column = np.clip((side + 1.0) * 0.5, 0.0, 1.0) * across
        low = np.clip(np.floor(column).astype(np.int64), 0, across - 1)
        f = (column - low)[:, None]
        upper = places[row, low] * (1.0 - f) + places[row, low + 1] * f
        lower = places[row + 1, low] * (1.0 - f) + places[row + 1, low + 1] * f
        here = upper * (1.0 - part) + lower * part
        beyond = np.clip(np.abs(side) - 1.0, 0.0, None) * np.sign(side)
        return here + beyond[:, None] * 0.5 * (places[row, -1] - places[row, 0])

    left, right = spot(sway - thin), spot(sway + thin)
    toward = np.cross(places[-1].mean(axis=0) - places[0].mean(axis=0), places[:, -1].mean(axis=0) - places[:, 0].mean(axis=0))
    toward /= np.linalg.norm(toward)
    toward *= 1.0 if toward @ (places[-1].mean(axis=0) - places[0].mean(axis=0)) >= 0.0 else -1.0
    raised = lift * (0.5 + 1.2 * noise.random()) * toward
    k = np.arange(steps)
    faces = np.column_stack([2 * k, 2 * k + 2, 2 * k + 3, 2 * k + 1])
    tone = _tone(int(noise.choice(3, p=(0.3, 0.36, 0.34))))  # white is for the crests alone, or it is one blank strip
    spots = np.stack([left, right], axis=1).reshape(-1, 3) + raised
    return spots, faces, np.column_stack([np.full(len(spots), tone), np.repeat(1.0 - t / (rows - 1), 2) * 0.98 + 0.01])


def _foam(foot: Floats, eye: Floats | None, wide: float, spray: float, noise: np.random.Generator) -> list[tuple[Floats, Ints, Floats]]:
    """Foam at the foot of a fall: heaped up where it strikes, drops thrown out of it, and rafts that drift away from it."""
    middle, along = foot.mean(axis=0), foot[-1] - foot[0]
    along = along / max(float(np.linalg.norm(along)), 1e-9)
    toward = np.cross(along, (0.0, 0.0, 1.0))
    toward /= max(float(np.linalg.norm(toward)), 1e-9)
    if eye is not None and toward @ (eye - middle) < 0.0:
        toward = -toward
    floor = float(foot[:, 2].min())
    ball, faces = _ball()
    out: list[tuple[Floats, Ints, Floats]] = []
    grown = min(spray, 2.0) ** 0.5

    def puff(beside: float, away: float, up: float, size: float, flat: float, long: float) -> None:
        at = middle + wide * (along * beside + toward * away)
        at[2] = floor + wide * up
        spots = ball * (1.0, 1.0, flat)
        spots = spots[:, [0]] * long * along + spots[:, [1]] * toward + spots[:, [2]] * (0.0, 0.0, 1.0)
        # White, with a little blue below: a heap of many small ones shows where each begins, and none has a broad blue side.
        slant = 0.9 * (noise.random() - 0.5)
        tone = np.where(ball @ (slant, 0.0, 1.0) > (-0.45 if flat > 0.2 else -2.0), _tone(2), _tone(1))
        out.append((at + wide * size * spots, faces, np.column_stack([tone, np.full(len(ball), 0.5)])))

    def spout(beside: float, away: float, out_: float, up: float, thick: float) -> None:
        """Water thrown up and outward, which ends in a point."""
        t = np.linspace(0.0, 1.0, 7)
        way = np.column_stack([beside + out_ * t, np.full(7, away), up * (1.6 * t - 0.75 * t ** 2.0)])
        course = np.gradient(way[:, [0, 2]], axis=0)
        course /= np.maximum(np.linalg.norm(course, axis=1), 1e-9)[:, None]
        half = thick * (1.0 - t) ** 0.7
        spots = np.stack([way + sign * half[:, None] * np.column_stack([-course[:, 1], np.zeros(7), course[:, 0]]) for sign in (-1.0, 1.0)], axis=1).reshape(-1, 3)
        placed = middle + wide * (spots[:, [0]] * along + spots[:, [1]] * toward)
        placed[:, 2] = floor + wide * spots[:, 2]
        k = 2 * np.arange(6)
        out.append((placed, np.column_stack([k, k + 2, k + 3, k + 1]), np.column_stack([np.full(14, _tone(2)), np.full(14, 0.5)])))

    # The heap: billows, large ones behind and small ones before them, high in the middle and in two or three places beside it.
    first, second = 6.3 * noise.random(2)
    for _ in range(round(75 * spray)):
        beside = float(np.clip(0.34 * noise.normal(), -0.85, 0.85))
        away = abs(noise.normal()) * 0.16
        crest = max(1.0 - (abs(beside) / 0.9) ** 1.6, 0.0) * (0.75 + 0.25 * math.sin(7.0 * beside + first) + 0.2 * math.sin(15.0 * beside + second))
        size = (0.035 + 0.07 * noise.random() ** 1.4) * (1.0 - 0.45 * abs(beside)) * grown
        puff(beside, away, max(0.27 * crest * grown * noise.random() ** 0.8 * (1.0 - 1.4 * min(away, 0.5)), 0.0), size, 0.8 + 0.25 * noise.random(), 1.0 + 0.35 * noise.random())
    for _ in range(round(13 * spray)):
        beside = float(np.clip(0.3 * noise.normal(), -0.6, 0.6))
        spout(beside, 0.03 + 0.12 * noise.random(), (0.4 * beside + 0.07 * noise.normal()) * grown, (0.16 + 0.26 * noise.random()) * (1.0 - abs(beside)) * grown, 0.018 + 0.022 * noise.random())
    for _ in range(round(26 * spray)):
        puff(1.6 * (noise.random() - 0.5), 0.05 + 0.3 * noise.random(), (0.08 + 0.5 * noise.random() ** 1.7) * grown, 0.006 + 0.014 * noise.random() ** 2, 1.0, 1.0)
    for _ in range(round(22 * spray)):
        away = 0.15 + 1.5 * noise.random() ** 1.4
        puff((1.1 + 1.1 * away) * (noise.random() - 0.5) * 1.6, away, 0.006, (0.05 + 0.16 * noise.random()) / (0.7 + away), 0.05, 1.6 + 1.6 * noise.random())
    return out


def _mist(foot: Floats, wide: float, much: float, noise: np.random.Generator, obj: bpy.types.Object) -> Floats:
    """Puffs of fine water over the foot of a fall: place in the object's own space, size and thickness of each."""
    many = 22
    beside, up = 2.0 * noise.random(many) - 1.0, noise.random(many) ** 1.6
    size = wide * (0.24 + 0.34 * noise.random(many))
    places = foot.mean(axis=0) + 0.9 * beside[:, None] * (foot[-1] - foot[0])
    places[:, 2] = foot[:, 2].min() + 0.35 * size + wide * 1.1 * up * (1.0 - 0.6 * np.abs(beside))
    places -= np.array(obj.matrix_world, dtype=np.float64)[:3, 3]  # it is new: neither turned nor scaled
    return np.column_stack([places, size, much * (0.3 - 0.18 * up)])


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


def _ball() -> tuple[Floats, Ints]:
    """A ball of quads."""
    round_, high = 10, 6
    turn, up = np.meshgrid(np.arange(round_) / round_ * 2.0 * math.pi, np.linspace(-0.48, 0.48, high) * math.pi)
    places = np.column_stack([(np.cos(up) * np.cos(turn)).ravel(), (np.cos(up) * np.sin(turn)).ravel(), np.sin(up).ravel()])
    i, j = np.meshgrid(np.arange(round_), np.arange(high - 1))
    i, j = i.ravel(), j.ravel()
    after = (i + 1) % round_
    return places, np.column_stack([j * round_ + i, j * round_ + after, (j + 1) * round_ + after, (j + 1) * round_ + i])


def _joined(work: Work, name: str, parts: list[tuple[Floats, Ints, Floats]]) -> bpy.types.Object:
    offsets = np.cumsum([0, *(len(places) for places, _faces, _uv in parts)])
    places = np.concatenate([entry[0] for entry in parts])
    faces = np.concatenate([entry[1] + offset for entry, offset in zip(parts, offsets, strict=False)])
    uv = np.concatenate([entry[2] for entry in parts])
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


def _picture(light: Floats, dark: Floats, struck: Floats, slender: float, seed: int) -> Floats:
    """The colours of falling water, as displayed; ``struck``: how white each row is, from the foot up."""
    x, y = np.meshgrid((np.arange(_SIZE) + 0.5) / _SIZE, (np.arange(_SIZE) + 0.5) / _SIZE)
    across, down = np.clip(x / _WHITE, 0.0, 1.0), 1.0 - y
    spots = np.column_stack([(across * 13.0).ravel(), (down * 1.1 * slender).ravel(), np.zeros(x.size)])
    broad = noise_at(spots * (0.4, 1.0, 1.0), seed).reshape(x.shape)
    fine = noise_at(spots, seed + 1).reshape(x.shape)
    # Streams with clear edges in three tones, white where it bends over, strikes and lands.
    white = np.clip(struck[:, None] + _eased(0.07, 0.0, down) + _eased(0.8, 1.0, down + 0.12 * (fine - 0.5)), 0.0, 1.0)
    # It falls in sheets over each other: each white where it begins, in scallops, and blue where it thins out above the next.
    begins = noise_at(np.column_stack([(across * 5.0).ravel(), (down * 0.4 * slender).ravel(), np.ones(x.size)]), seed + 2).reshape(x.shape)
    sheet = np.mod(down * max(0.55 * slender, 1.6) + 1.5 * begins, 1.0)
    thin = _eased(0.12, 0.0, np.minimum(across, 1.0 - across))
    value = 0.58 * fine + 0.42 * broad + 0.34 * white + 0.24 * (0.45 - sheet) - 0.1 * thin
    tone = 0.25 * _eased(0.38, 0.4, value) + 0.33 * _eased(0.5, 0.53, value) + 0.42 * _eased(0.595, 0.625, value)
    tone = np.where(x > _WHITE, np.array(_TONES)[np.clip((x - _WHITE) / (1.0 - _WHITE) * len(_TONES), 0, len(_TONES) - 1).astype(np.int64)], tone)
    shade = dark * (0.75 + 0.25 * (1.0 - down))[..., None]
    rgb = shade + tone[..., None] * (light - shade)
    return np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * np.power(np.maximum(rgb, 1e-9), 1.0 / 2.4) - 0.055).clip(0.0, 1.0)
