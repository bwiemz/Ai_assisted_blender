# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
A photo of a surface, made to repeat: straightened, its light evened out, its far edges cut away along the line
where what is there matches the other side best, and its relief guessed from light and dark. Rows go from the
top of the picture down.
"""

from __future__ import annotations

__all__ = ("Prepared", "images", "prepare")

import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import bpy
import numpy as np
import numpy.typing as npt

from .. import image as pictures
from .._numbers import number, shown

Floats = npt.NDArray[np.float32]

#: The smallest side of a photo, in pixels.
_LEAST = 32
#: The share of a side that is given up at most to make its ends meet, and the share they overlap by.
_GIVEN_UP, _OVERLAP = 0.45, 0.14
#: The longest side of the copy the best place to cut is looked for on.
_COARSE = 192
_LUMINANCE = np.array((0.2126, 0.7152, 0.0722), dtype=np.float32)


@dataclass(frozen=True)
class Prepared:
    """
    A photo made ready.

    :ivar colour: H x W x 3, encoded sRGB.
    :ivar height: H x W, 0 to 1.
    :ivar mean: Its mean colour, linear.
    :ivar kept: The share of the photo's width that is left.
    :ivar repeats: How well its edges meet, 0 to 1.
    :ivar notes: What is wrong with the photo, for a person.
    """

    colour: Floats
    height: Floats
    mean: tuple[float, float, float]
    kept: float
    repeats: float
    notes: tuple[str, ...]


def _linear(encoded: Floats) -> Floats:
    c = np.clip(encoded, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _encoded(linear: Floats) -> Floats:
    c = np.clip(linear, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1.0 / 2.4) - 0.055).astype(np.float32)


def _read(photo: object) -> Floats:
    """A photo's colours, linear."""
    if isinstance(photo, bpy.types.Image):
        pixels, linear = pictures.read(photo, origin="TOP"), photo.is_float
    elif isinstance(photo, str | Path) and str(photo):
        path = Path(bpy.path.abspath(str(photo)))
        pixels, linear = pictures.read(path, origin="TOP"), path.suffix.lower() in (".exr", ".hdr")
    else:
        raise TypeError(f"photo must be an image file or an image, not {shown(photo)}")
    if min(pixels.shape[:2]) < _LEAST:
        raise ValueError(f"photo: {pixels.shape[1]} x {pixels.shape[0]} pixels are too few: at least {_LEAST} a side")
    colour = pixels[..., :3]
    return np.maximum(np.nan_to_num(colour), 0.0) if linear else _linear(colour)


def _shrunk(values: Floats, count: int, axis: int) -> Floats:
    """The mean of what falls in each of ``count`` equal parts of an axis."""
    values = np.moveaxis(values, axis, 0)
    total = np.concatenate((np.zeros_like(values[:1], dtype=np.float64), np.cumsum(values, axis=0, dtype=np.float64)))
    at = np.linspace(0.0, len(values), count + 1)
    low = np.minimum(at.astype(np.int64), len(values) - 1)
    share = (at - low).reshape(-1, *(1,) * (values.ndim - 1))
    ends = total[low] * (1.0 - share) + total[low + 1] * share
    return np.moveaxis((np.diff(ends, axis=0) * (count / len(values))).astype(np.float32), 0, axis)


def _fitted(values: Floats, most: int) -> Floats:
    """The picture with its longest side at most so many pixels."""
    height, width = values.shape[:2]
    by = most / max(height, width)
    if by >= 1.0:
        return values
    return _shrunk(_shrunk(values, max(_LEAST // 2, round(height * by)), 0), max(_LEAST // 2, round(width * by)), 1)


def _sampled(values: Floats, x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]) -> Floats:
    """The picture between its pixels, at places in pixels from its top left corner."""
    height, width = values.shape[:2]
    x, y = np.clip(x - 0.5, 0.0, width - 1.0), np.clip(y - 0.5, 0.0, height - 1.0)
    x0, y0 = np.minimum(x.astype(np.int64), width - 2), np.minimum(y.astype(np.int64), height - 2)
    fx, fy = (part.astype(np.float32).reshape(*part.shape, *(1,) * (values.ndim - 2)) for part in (x - x0, y - y0))
    above = values[y0, x0] * (1 - fx) + values[y0, x0 + 1] * fx
    below = values[y0 + 1, x0] * (1 - fx) + values[y0 + 1, x0 + 1] * fx
    return (above * (1 - fy) + below * fy).astype(np.float32)


def _straight(values: Floats, corners: object, most: int) -> Floats:
    """What is between four corners, as if seen straight on."""
    if not isinstance(corners, Sequence) or isinstance(corners, str) or len(corners) != 4:
        raise ValueError("corners must be four places (x, y) on the photo, clockwise from the top left")
    places: list[tuple[float, float]] = []
    for k, corner in enumerate(cast("Sequence[Sequence[float]]", corners)):
        if not isinstance(cast(object, corner), Sequence) or len(corner) != 2:
            raise ValueError(f"corners[{k}] must be a place (x, y), not {shown(corner)}")
        places.append((number(corner[0], f"corners[{k}] x", low=0.0, high=1.0),
                       number(corner[1], f"corners[{k}] y", low=0.0, high=1.0)))
    height, width = values.shape[:2]
    quad = np.array(places) * (width, height)
    sides = np.roll(quad, -1, axis=0) - quad
    turns = sides[:, 0] * np.roll(sides, -1, axis=0)[:, 1] - sides[:, 1] * np.roll(sides, -1, axis=0)[:, 0]
    if not (turns > 1e-6 * width * height).all():
        raise ValueError("corners: go round clockwise from the top left, and leave no corner bent inwards")
    lengths = np.linalg.norm(sides, axis=1)
    across, down = max(lengths[0], lengths[2]), max(lengths[1], lengths[3])
    by = min(1.0, most / max(across, down))
    columns, rows = max(_LEAST, round(across * by)), max(_LEAST, round(down * by))
    # The map from the unit square to the four corners.
    square = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    system = np.array([row for (u, v), (x, y) in zip(square, quad, strict=True)
                       for row in ((u, v, 1, 0, 0, 0, -u * x, -v * x), (0, 0, 0, u, v, 1, -u * y, -v * y))])
    a, b, c, d, e, f, g, h = np.linalg.solve(system, quad.reshape(-1))
    if by < 0.7:  # shrink it first, so that no pixel is passed over
        less = _fitted(values, max(_LEAST, round(max(height, width) * by * 1.4)))
        scale = np.array((less.shape[1] / width, less.shape[0] / height))
        values = less
    else:
        scale = np.ones(2)
    u, v = np.meshgrid((np.arange(columns) + 0.5) / columns, (np.arange(rows) + 0.5) / rows)
    under = g * u + h * v + 1.0
    return _sampled(values, (a * u + b * v + c) / under * scale[0], (d * u + e * v + f) / under * scale[1])


def _blurred(values: Floats, sigma: float) -> Floats:
    """A Gaussian blur that goes round at the edges."""
    rows, columns = np.fft.fftfreq(values.shape[0])[:, None], np.fft.rfftfreq(values.shape[1])[None]
    keep = np.exp(-2.0 * (np.pi * sigma) ** 2 * (rows ** 2 + columns ** 2))
    return np.fft.irfft2(np.fft.rfft2(values) * keep, s=values.shape).astype(np.float32)


def _evened(colour: Floats, share: float) -> Floats:
    """The light that changes slowly across the photo taken out."""
    if share <= 0.0:
        return colour
    small = _fitted(np.log(colour @ _LUMINANCE + 0.01), 96)
    mirrored = np.concatenate((small, small[::-1]))
    mirrored = np.concatenate((mirrored, mirrored[:, ::-1]), axis=1)  # so that its edges meet
    slow = _blurred(mirrored, 0.17 * min(small.shape))[:small.shape[0], :small.shape[1]]
    height, width = colour.shape[:2]
    x, y = np.meshgrid((np.arange(width) + 0.5) * small.shape[1] / width, (np.arange(height) + 0.5) * small.shape[0]
                       / height)
    return colour * np.exp(share * (float(slow.mean()) - _sampled(slow, x, y)))[..., None]


def _period(values: Floats) -> int:
    """How many rows on the picture is most like its start again, favouring to keep more of it."""
    count = len(values)
    overlap = max(4, round(_OVERLAP * count))

    def cost(step: int, rows: Floats, wide: int) -> float:
        return float(np.mean((rows[:wide] - rows[step:step + wide]) ** 2))

    by = max(1, round(max(values.shape[:2]) / _COARSE))
    coarse = _shrunk(_shrunk(values, max(8, count // by), 0), max(8, values.shape[1] // by), 1)
    wide = max(2, round(_OVERLAP * len(coarse)))
    last = len(coarse) - wide
    steps = range(max(wide, round((1.0 - _GIVEN_UP) * last)), last + 1)
    best = min(steps, key=lambda step: cost(step, coarse, wide) * (1.0 + 0.6 * (1.0 - step / last)))
    middle = round(best * count / len(coarse))
    near = range(max(overlap, middle - by), min(count - overlap, middle + by) + 1)
    return min(near, key=lambda step: cost(step, values, overlap), default=count - overlap)


def _meet(values: Floats) -> tuple[Floats, float]:
    """The first rows laid over the last along the line where they differ least; and how well they match there."""
    step = _period(values)
    overlap = min(max(4, round(_OVERLAP * len(values))), len(values) - step)
    first, after = values[:overlap], values[step:step + overlap]
    differ = ((first - after) ** 2).sum(axis=2).T  # across x row
    columns = len(differ)
    # The line goes round, so it is looked for on three copies side by side and taken from the middle one.
    total = np.empty((3 * columns, overlap), dtype=np.float32)
    total[0] = differ[0]
    for k in range(1, 3 * columns):
        before = np.pad(total[k - 1], 1, constant_values=np.inf)
        total[k] = differ[k % columns] + np.minimum(np.minimum(before[:-2], before[1:-1]), before[2:])
    line = np.empty(3 * columns, dtype=np.int64)
    line[-1] = int(total[-1].argmin())
    for k in range(3 * columns - 2, -1, -1):
        low = max(0, line[k + 1] - 1)
        line[k] = low + int(total[k, low:line[k + 1] + 2].argmin())
    line = line[columns:2 * columns]
    soft = max(1.0, 0.05 * overlap)
    share = np.clip(0.5 + (np.arange(overlap)[:, None] - line[None]) / (2.0 * soft), 0.0,
                    1.0).astype(np.float32)[..., None]
    out = values[:step].copy()
    out[:overlap] = after * (1.0 - share) + first * share
    spread = 2.0 * float(values.var(axis=(0, 1)).sum())
    along = float(differ[np.arange(columns), line].mean())
    return out, 1.0 - min(1.0, along / spread) if spread > 1e-9 else 1.0


def _relief(colour: Floats) -> Floats:
    """Light is high and dark is low, but for changes over a large part of the picture."""
    light = np.log(colour @ _LUMINANCE + 0.02)
    side = min(light.shape)
    light = _blurred(light, 0.7)
    fine, middle, broad = (light - _blurred(light, share * side) for share in (0.01, 0.05, 0.18))
    height = 0.35 * fine + 0.65 * middle + 0.6 * broad
    low, high = np.percentile(height, (1.0, 99.0))
    if high - low < 1e-6:
        return np.full(height.shape, 0.5, dtype=np.float32)
    share = np.clip((height - low) / (high - low), 0.0, 1.0)
    return (share * share * (3.0 - 2.0 * share) * 0.5 + share * 0.5).astype(np.float32)


def prepare(photo: object, most: int, corners: object, even: float, seamless: bool) -> Prepared:
    """See ``agent.materials.from_photo``."""
    colour = _read(photo)
    colour = _fitted(colour, most) if corners is None else _straight(colour, corners, most)
    notes: list[str] = []
    burnt = float((colour.min(axis=2) > 0.97).mean())
    if burnt > 0.03:
        notes.append(f"{burnt:.0%} of the photo is burnt out to white and shows nothing: take it in softer light")
    if max(colour.shape[:2]) < min(most, 300):
        notes.append(f"It is only {colour.shape[1]} x {colour.shape[0]} pixels, so it will look soft from close by")
    colour = _evened(colour, even)
    width, repeats = colour.shape[1], 0.0
    if seamless:
        colour, down = _meet(colour)
        turned, across = _meet(colour.transpose(1, 0, 2))
        colour, repeats = np.ascontiguousarray(turned.transpose(1, 0, 2)), min(down, across)
        if repeats < 0.6:
            notes.append("Its edges match poorly, so the seam may show: a photo of an even piece of it repeats "
                         "better")
    red, green, blue = (float(v) for v in np.clip(colour, 0.0, 1.0).mean(axis=(0, 1)))
    return Prepared(_encoded(colour), _relief(colour), (red, green, blue), colour.shape[1] / width, round(repeats, 3),
                    tuple(notes))


def images(done: Prepared, name: str) -> tuple[bpy.types.Image, bpy.types.Image]:
    """The colour and the height as images packed into the file."""
    stem = bpy.path.clean_name(name)
    made: list[bpy.types.Image] = []
    with tempfile.TemporaryDirectory(prefix="agent_photo_") as folder:
        for part, pixels, depth in (("colour", done.colour, 8), ("height", done.height, 16)):
            path = pictures.write(Path(folder) / f"{stem}_{part}.png", pixels, origin="TOP", bit_depth=depth)
            image = bpy.data.images.load(str(path), check_existing=False)
            image.name = f"{name} {part.title()}"
            if part == "height":
                space = image.colorspace_settings
                assert space is not None
                space.name = 'Non-Color'  # pyright: ignore[reportAttributeAccessIssue]
            image.pack()
            image.filepath_raw = f"//textures/{path.name}"  # where it goes if it is unpacked
            made.append(image)
    return made[0], made[1]
