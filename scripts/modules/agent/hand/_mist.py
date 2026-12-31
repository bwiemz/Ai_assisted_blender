# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Mist that lies in the low places of a land, and shafts of light round a sun that stands behind things: what parts the
depths of a landscape in the pictures of mode LIT. ``_lit`` draws both; the steps ``mist`` and ``light`` (``_light``) set them.
"""

from __future__ import annotations

__all__ = ("Layer", "layers_of", "misty", "row_of", "shafts")

import functools
from dataclasses import dataclass
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from ._moving import seconds, wind_of
from ._paint import in_pieces
from ._picture import blurred

Floats = npt.NDArray[np.float64]
Floats32 = npt.NDArray[np.float32]
Bools = npt.NDArray[np.bool_]

_TILE = 512  # texels: a pattern of patches that repeats
_ACROSS = 8.0  # patches: how many of them lie across the pattern
_LOOKS = 7  # places on the way through the mist where it is asked how thick it is
_DRIFTS = 0.3  # of the wind's speed: how fast it goes
_UNSEEN = 3.0  # times its fading height: so far above its level nothing is left of it
_BANKED = 2.6  # times its fading height: how much higher the highest bank reaches than the lowest


@dataclass(frozen=True)
class Layer:
    """One mist, heights in metres of the world."""

    name: str
    #: Up to here it is as thick as it gets; above, it thins out.
    level: float
    #: Metres above the level at which about a third of it is left.
    fade: float
    #: Metres of it that take half of a colour.
    half: float
    #: 0 even, 1 torn into banks with clear air between.
    patches: float
    size: float
    seed: int
    #: As displayed; None for the colour of the air there.
    colour: tuple[float, float, float] | None = None
    #: Metres round the viewer that stay clear: beyond them it begins, little by little.
    clear: float = 0.0


def layers_of(kept: object) -> tuple[Layer, ...]:
    """The mists a light was written down with."""
    out: list[Layer] = []
    for entry in cast("list[list[Any]]", kept or ()):
        name, level, fade, half, patches, size, seed, colour, *clear = entry
        out.append(Layer(name, level, fade, half, patches, size, seed, None if colour is None else cast(Any, tuple(colour)), *clear))
    return tuple(out)


def row_of(layer: Layer) -> tuple[object, ...]:
    """A mist as it is written down with the light."""
    return (layer.name, layer.level, layer.fade, layer.half, layer.patches, layer.size, layer.seed, layer.colour, layer.clear)


@functools.lru_cache(maxsize=4)
def _pattern(seed: int) -> Floats32:
    """Banks of mist from above, 0 to 1, as many places over as under a half: it goes on without a seam past its borders."""
    noise = np.random.default_rng(seed).normal(size=(_TILE, _TILE))
    across = np.fft.rfftfreq(_TILE, 1.0 / _TILE)
    down = np.fft.fftfreq(_TILE, 1.0 / _TILE)[:, None]
    waves = np.hypot(across, down) / _ACROSS
    form = np.fft.irfft2(np.fft.rfft2(noise) * waves / (0.05 + waves ** 2.6), s=(_TILE, _TILE))
    ranks = np.empty(form.size, dtype=np.float32)
    ranks[np.argsort(form, axis=None)] = np.linspace(0.0, 1.0, form.size, dtype=np.float32)
    return ranks.reshape(form.shape)


def _found(pattern: Floats32, x: Floats32, y: Floats32) -> Floats32:
    """Between the texels of a pattern, at places given in repeats of it."""
    x, y = x * _TILE, y * _TILE
    c, r = np.floor(x), np.floor(y)
    fx, fy = x - c, y - r
    c0, r0 = c.astype(np.int64) % _TILE, r.astype(np.int64) % _TILE
    c1, r1 = (c0 + 1) % _TILE, (r0 + 1) % _TILE
    flat = pattern.reshape(-1)
    return ((1.0 - fy) * ((1.0 - fx) * flat[r0 * _TILE + c0] + fx * flat[r0 * _TILE + c1])
            + fy * ((1.0 - fx) * flat[r1 * _TILE + c0] + fx * flat[r1 * _TILE + c1])).astype(np.float32)


def misty(eye: Floats, places: Floats, layer: Layer) -> Floats32:
    """How much of what stands at each place a mist hides from an eye, 0 to 1."""
    out = np.zeros(len(places), dtype=np.float32)
    rises = _BANKED * layer.patches * layer.fade
    # Looking along it one sees far through its last thin air: were anything left there, it would end in a line.
    top = layer.level + _UNSEEN * layer.fade + 0.5 * rises
    left = np.float32(np.exp(-_UNSEEN))
    near = np.flatnonzero((places[:, 2] < top) | (eye[2] < top))
    if not len(near):
        return out
    pattern = _pattern(layer.seed)
    start = eye.astype(np.float32)
    wide = np.float32(layer.size * _ACROSS)
    wind = wind_of(bpy.context.scene)  # it drifts, and its banks never stand quite still
    gone = [np.float32(_DRIFTS * wind.speed * way * seconds()) for way in wind.toward]

    def part(here: slice) -> None:
        own = near[here]
        way = (places[own] - eye).astype(np.float32)
        far = np.linalg.norm(way, axis=1)
        # The part of the way that lies in it.
        rise = np.where(np.abs(way[:, 2]) < 1e-4, np.float32(1e-4), way[:, 2])
        meets = np.clip((np.float32(top) - start[2]) / rise, 0.0, 1.0)
        first = np.where((start[2] > top) & (rise < 0.0), meets, 0.0)
        last = np.where((start[2] <= top) & (rise > 0.0), np.where(places[own, 2] > top, meets, 1.0), 1.0).astype(np.float32)
        thick = np.zeros(len(own), dtype=np.float32)
        for k in range(_LOOKS):
            share = first + (last - first) * np.float32((k + 0.5) / _LOOKS)
            spot = start + way * share[:, None]
            found = _found(pattern, ((spot[:, 0] - gone[0]) / wide).astype(np.float32), ((spot[:, 1] - gone[1]) / wide).astype(np.float32))
            # A bank is higher than the air between, and thicker.
            over = np.maximum(spot[:, 2] - np.float32(layer.level) - np.float32(rises) * (found - 0.5), 0.0)
            bank = 1.0 - layer.patches + 2.0 * layer.patches * found
            there = bank * np.maximum(np.exp(-over / np.float32(layer.fade)) - left, 0.0) / (1.0 - left)
            if layer.clear > 0.0:
                there *= np.clip(share * far / np.float32(layer.clear) - 1.0, 0.0, 1.0)
            thick += there
        out[own] = 1.0 - np.exp2(-thick / _LOOKS * far * (last - first) / np.float32(layer.half))

    _ = in_pieces(len(near), part, 60_000)
    return out


def shafts(picture: Floats32, open_: Bools, sun: tuple[float, float], colour: Floats, much: float, deep: Floats32) -> Floats32:
    """Light that streams from a sun in the picture past what stands before it: added to a picture in linear light. ``deep`` says how
    much air stands before each pixel to show it, 0 to 1."""
    tall, wide = open_.shape
    each = max(1, round(max(tall, wide) / 640))
    small = open_[: tall // each * each, : wide // each * each].reshape(tall // each, each, wide // each, each).mean(axis=(1, 3)).astype(np.float32)
    rows, columns = small.shape
    x, y = np.float32(sun[0] / each - 0.5), np.float32(sun[1] / each - 0.5)
    down, across = np.mgrid[0:rows, 0:columns].astype(np.float32)
    off = np.hypot(across - x, down - y) / max(rows, columns)
    light = small * np.exp(-((off / 0.22) ** 2))
    # Each turn draws it out eight times as far: a smooth streak in few looks.
    looks = 8
    for turn in (1.0 / looks ** 2, 1.0 / looks, 1.0):
        total = np.zeros_like(light)
        padded = np.pad(light, 1)
        for k in range(looks):
            share = np.float32(0.82 * turn * k / looks)
            c, r = np.clip(across + (x - across) * share, -1.0, columns) + 1.0, np.clip(down + (y - down) * share, -1.0, rows) + 1.0
            c0, r0 = np.minimum(c.astype(np.int64), columns), np.minimum(r.astype(np.int64), rows)
            fc, fr = c - c0, r - r0
            total += ((1.0 - fr) * ((1.0 - fc) * padded[r0, c0] + fc * padded[r0, c0 + 1])
                      + fr * ((1.0 - fc) * padded[r0 + 1, c0] + fc * padded[r0 + 1, c0 + 1])).astype(np.float32)
        light = total / looks
    light = blurred(light[..., None], 1)[..., 0] * np.exp(-1.6 * off)
    # Back to the size of the picture, between the texels.
    c, r = np.clip((np.arange(wide) + 0.5) / each - 0.5, 0.0, columns - 1.001), np.clip((np.arange(tall) + 0.5) / each - 0.5, 0.0, rows - 1.001)
    c0, r0 = c.astype(np.int64), r.astype(np.int64)
    fc, fr = (c - c0).astype(np.float32)[None], (r - r0).astype(np.float32)[:, None]
    full = (1.0 - fr) * ((1.0 - fc) * light[r0][:, c0] + fc * light[r0][:, c0 + 1]) + fr * ((1.0 - fc) * light[r0 + 1][:, c0] + fc * light[r0 + 1][:, c0 + 1])
    # As a screen lays it: what is bright already hardly changes.
    share = np.clip(1.5 * much * full * deep, 0.0, 0.92)[..., None]
    return (picture + share * np.maximum(colour.astype(np.float32) - 0.35 * picture, 0.0)).astype(np.float32)
