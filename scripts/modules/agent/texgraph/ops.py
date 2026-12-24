# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The texture graph's op library: generators, pattern ops, filters and material ops. Every op
wraps at the image's edges, so what it makes tiles; generators sample the context's domain
(shifted by its offset), so a graph evaluated on a shifted domain gives its outputs rolled.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import _agent
import numpy as np
import numpy.typing as npt

from .._numbers import as_float, finite, shown
from .graph import Context, Image, Input, op

__all__ = ()

F64 = npt.NDArray[np.float64]
_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


# --------------------------------------------------------------------------------------------
# Helpers


def _f32(array: npt.ArrayLike) -> Image:
    return np.ascontiguousarray(array, dtype=np.float32)


def _image(data: bytes, size: int, channels: int = 1) -> Image:
    shape = (size, size) if channels == 1 else (size, size, channels)
    return np.frombuffer(data, dtype=np.float32).reshape(shape).copy()


def _pair(value: Any, where: str) -> tuple[float, float]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if not finite(value):
            raise ValueError(f"{where} must be a finite number or 2 of them, not {shown(value)}")
        return float(value), float(value)
    items: list[Any] = list(value) if isinstance(value, Sequence) and not isinstance(value, str) else []
    if len(items) != 2 or not all(isinstance(v, (int, float)) and finite(v) for v in items):
        raise ValueError(f"{where} must be a number or 2 numbers, not {value!r}")
    return float(items[0]), float(items[1])


def _smoothstep(low: F64 | float, high: F64 | float, x: F64 | Image) -> F64:
    t = np.clip((np.asarray(x, dtype=np.float64) - low) / np.maximum(np.asarray(high) - low, 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _channels(image: Image) -> list[Image]:
    return [image] if image.ndim == 2 else [image[:, :, c] for c in range(image.shape[2])]


def _stack(channels: Sequence[npt.ArrayLike], like: Image) -> Image:
    return _f32(channels[0]) if like.ndim == 2 else _f32(np.stack(channels, axis=2))


def _sample(image: Image, x: F64, y: F64) -> Image:
    """Bilinear sample with wrapping at pixel coordinates (integers are pixel centres)."""
    height, width = image.shape[:2]
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
    xi, yi = x0.astype(np.int64) % width, y0.astype(np.int64) % height
    xj, yj = (xi + 1) % width, (yi + 1) % height
    if image.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    top = image[yi, xi] * (1.0 - fx) + image[yi, xj] * fx
    bottom = image[yj, xi] * (1.0 - fx) + image[yj, xj] * fx
    return _f32(top * (1.0 - fy) + bottom * fy)


def _grid(size: int) -> tuple[F64, F64]:
    index = np.arange(size, dtype=np.float64)
    x, y = np.meshgrid(index, index)
    return x, y


def _gradient(image: Image) -> tuple[Image, Image]:
    """d/du and d/dv of a grey image, per tile (a ramp from 0 to 1 across the image is 1)."""
    size = image.shape[0]
    du = (np.roll(image, -1, axis=1) - np.roll(image, 1, axis=1)) * (0.5 * size)
    dv = (np.roll(image, -1, axis=0) - np.roll(image, 1, axis=0)) * (0.5 * size)
    return _f32(du), _f32(dv)


def _blur(image: Image, sigma_px: float) -> Image:
    """Gaussian blur, periodic (in the frequency domain, so the kernel wraps exactly)."""
    if sigma_px <= 1e-6:
        return image
    height, width = image.shape[:2]
    fy = np.fft.fftfreq(height)[:, None]
    fx = np.fft.rfftfreq(width)[None, :]
    kernel = np.exp(-2.0 * math.pi ** 2 * sigma_px ** 2 * (fx * fx + fy * fy))
    out = [np.fft.irfft2(np.fft.rfft2(c.astype(np.float64)) * kernel, s=(height, width)) for c in _channels(image)]
    return _stack(out, image)


def _distance(mask: Image, size: int, threshold: float, limit_px: float) -> Image:
    return _image(_agent.tex_distance(_f32(mask), size, size, threshold=threshold, max_distance=max(limit_px, 0.0)),
                  size)


def _islands(ctx: Context, mask: Image, threshold: float, diagonal: bool, seed: int) -> dict[str, Any]:
    size = ctx.size
    found = _agent.tex_flood_fill(_f32(mask), size, size, threshold=threshold, diagonal=diagonal,
                                  seed=ctx.node_seed(seed), offset=ctx.native_offset())
    return {
        "random": _image(found["random"], size),
        "bbox_uv": _image(found["bbox_uv"], size, 2),
        "size": _image(found["size"], size),
        "inside": _f32(np.frombuffer(found["ids"], dtype=np.int32).reshape(size, size) >= 0),
    }


def _hash(x: npt.NDArray[np.int64], y: npt.NDArray[np.int64], seed: int) -> F64:
    """A hash of integer coordinates as floats in [0, 1)."""
    def mix(h: npt.NDArray[np.uint32]) -> npt.NDArray[np.uint32]:
        h = h ^ (h >> np.uint32(16))
        h = h * np.uint32(0x7FEB352D)
        h = h ^ (h >> np.uint32(15))
        h = h * np.uint32(0x846CA68B)
        return h ^ (h >> np.uint32(16))

    with np.errstate(over="ignore"):
        hx = mix(x.astype(np.uint32) + np.uint32(0x9E3779B9))
        h = mix(y.astype(np.uint32) + np.uint32(0x85EBCA6B) + hx)
        h = mix(h + np.uint32(seed & 0xFFFFFFFF))
    return (h >> np.uint32(8)).astype(np.float64) / float(1 << 24)


# --------------------------------------------------------------------------------------------
# Generators


@op("input", category="generator", fields={"name": ""})
def _input(ctx: Context, _ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """
    An image given to ``evaluate(inputs=...)`` under ``name`` (a baked curvature or AO map, a
    mask painted elsewhere), rolled with the domain's offset like any generator.
    """
    name = str(f["name"])
    if name not in ctx.inputs:
        given = ", ".join(ctx.inputs) or "none"
        raise ValueError(f"no input image named {name!r} was given to evaluate (given: {given})")
    sx, sy = ctx.shift
    return np.roll(ctx.inputs[name], (-sy, -sx), axis=(0, 1))


@op("uniform", category="generator", fields={"value": [0.5]})
def _uniform(ctx: Context, _ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """One value everywhere: ``[v]`` for grey, ``[r, g, b]`` or ``[r, g, b, a]`` for colour."""
    value = [as_float(v) for v in f["value"]]
    if len(value) not in (1, 3, 4):
        raise ValueError(f"uniform value must hold 1, 3 or 4 numbers, not {len(value)}")
    if not all(finite(v) for v in value):
        raise ValueError(f"uniform value must be finite numbers, not [{', '.join(shown(v) for v in f['value'])}]")
    if len(value) == 1:
        return np.full((ctx.size, ctx.size), value[0], dtype=np.float32)
    return np.broadcast_to(np.array(value, dtype=np.float32), (ctx.size, ctx.size, len(value))).copy()


def _native_noise(ctx: Context, f: Mapping[str, Any], kind: str) -> Image:
    offset = _pair(f["offset"], "offset")
    return _image(_agent.tex_noise(ctx.size, ctx.size, kind=kind, scale=int(f["scale"]), octaves=int(f["octaves"]),
                                   roughness=float(f["roughness"]), seed=ctx.node_seed(int(f["seed"])),
                                   offset=ctx.native_offset(offset)), ctx.size)


@op("noise", category="generator",
    fields={"scale": 4, "octaves": 4, "roughness": 0.5, "seed": 0, "offset": [0.0, 0.0]})
def _noise(ctx: Context, _ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """
    Gradient (Perlin) noise in 0..1: ``scale`` cells across the tile, ``octaves`` layers each at
    twice the frequency and ``roughness`` times the weight of the last.
    """
    return _native_noise(ctx, f, "PERLIN")


@op("cells", category="generator",
    fields={"kind": "F1", "scale": 4, "octaves": 1, "roughness": 0.5, "seed": 0, "offset": [0.0, 0.0]},
    choices={"kind": ("F1", "F2", "F2F1", "ID")})
def _cells(ctx: Context, _ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """
    Cellular (Worley) noise: ``F1`` distance to the nearest cell point (dark centres), ``F2`` to
    the second nearest, ``F2F1`` their difference (dark cracks between cells), ``ID`` one random
    grey per cell. Clipped to 0..1.
    """
    kind = {"F1": "CELLS_F1", "F2": "CELLS_F2", "F2F1": "CELLS_F2F1", "ID": "CELL_ID"}[str(f["kind"])]
    return _f32(np.clip(_native_noise(ctx, f, kind), 0.0, 1.0))


@op("bricks", category="generator",
    fields={"x_count": 4, "y_count": 8, "row_offset": 0.5, "gap": 0.01, "bevel": 0.01, "offset": [0.0, 0.0]})
def _bricks(ctx: Context, _ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """
    A brick wall mask: 1 on bricks, 0 in the mortar ``gap`` (tiles), ramping over ``bevel``
    (tiles) at each brick's edge. Odd rows shift by ``row_offset`` bricks; keep ``y_count`` even
    for it to tile.
    """
    nx, ny = int(f["x_count"]), int(f["y_count"])
    if nx < 1 or ny < 1:
        raise ValueError("bricks x_count and y_count must be at least 1")
    u, v = ctx.uv(_pair(f["offset"], "offset"))
    row = np.floor(v * ny)
    bu = u * nx + float(f["row_offset"]) * (row % 2)
    fu, fv = bu - np.floor(bu), v * ny - row
    edge = np.minimum(np.minimum(fu, 1.0 - fu) / nx, np.minimum(fv, 1.0 - fv) / ny)
    inside = edge - 0.5 * float(f["gap"])
    bevel = float(f["bevel"])
    return _f32(np.clip(inside / bevel, 0.0, 1.0) if bevel > 0.0 else (inside > 0.0))


_SHAPES = ("square", "disc", "bell", "pyramid", "ring", "blade")


def _shape(lx: F64, ly: F64, shape: str) -> F64:
    """A shape over local coordinates in -1..1 (its bounding square; y up)."""
    if shape == "blade":
        # A blade of grass: widest at the bottom, tapering to a point at the top, highest along
        # its middle, fading in over the bottom tenth.
        half_width = np.maximum(0.25 * (1.0 - ly), 1e-6)
        ridge = np.clip(1.0 - np.abs(lx) / half_width, 0.0, 1.0)
        return np.where(np.abs(ly) <= 1.0, ridge * np.clip((ly + 1.0) / 0.2, 0.0, 1.0), 0.0)
    radius = np.hypot(lx, ly)
    edge = np.maximum(np.abs(lx), np.abs(ly))
    if shape == "square":
        return (edge <= 1.0).astype(np.float64)
    if shape == "disc":
        return (radius <= 1.0).astype(np.float64)
    if shape == "bell":
        return np.where(radius <= 1.0, np.exp(-4.0 * radius * radius), 0.0)
    if shape == "pyramid":
        return np.clip(1.0 - edge, 0.0, 1.0)
    return np.clip(1.0 - np.abs(radius - 0.75) / 0.25, 0.0, 1.0)  # ring


@op("shape", category="generator",
    fields={"shape": "disc", "count": 1, "size": 0.8, "aspect": 1.0, "offset": [0.0, 0.0]},
    choices={"shape": _SHAPES})
def _shape_op(ctx: Context, _ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """
    One shape centred in each cell of a ``count`` x ``count`` grid, ``size`` of the cell tall
    and ``aspect`` times that wide. ``blade`` is a blade of grass, pointing up.
    """
    count = int(f["count"])
    size, aspect = float(f["size"]), float(f["aspect"])
    if count < 1 or size <= 0.0 or aspect <= 0.0:
        raise ValueError("shape count must be at least 1, and size and aspect above 0")
    u, v = ctx.uv(_pair(f["offset"], "offset"))
    lx = ((u * count) % 1.0 - 0.5) * 2.0 / (size * aspect)
    ly = ((v * count) % 1.0 - 0.5) * 2.0 / size
    return _f32(_shape(lx, ly, str(f["shape"])))


def _pattern(shape: str, aspect: float = 1.0, resolution: int = 64) -> Image:
    """``shape`` drawn in a ``resolution`` square, for stamping."""
    if aspect <= 0.0:
        raise ValueError("aspect must be above 0")
    x, y = _grid(resolution)
    lx = ((x + 0.5) / resolution * 2.0 - 1.0) / min(aspect, 1.0)
    ly = ((y + 0.5) / resolution * 2.0 - 1.0) * max(aspect, 1.0)
    return _f32(_shape(lx, ly, shape))


_SAMPLER_FIELDS: dict[str, Any] = {
    "x_count": 8, "y_count": 8, "scale": 1.0, "scale_random": 0.0, "rotation": 0.0, "rotation_random": 0.0,
    "row_offset": 0.0, "offset_random": 0.0, "position_random": 0.0, "mask_probability": 0.0,
    "luminance_random": 0.0, "seed": 0, "blend": "MAX", "offset": [0.0, 0.0],
}


def _sample_tiles(ctx: Context, pattern: Image, f: Mapping[str, Any]) -> Image:
    height, width = pattern.shape
    data = _agent.tex_tile_sample(
        ctx.size, ctx.size, _f32(pattern), width, height, x_count=int(f["x_count"]), y_count=int(f["y_count"]),
        scale=float(f["scale"]), scale_random=float(f["scale_random"]), rotation=math.radians(float(f["rotation"])),
        rotation_random=math.radians(float(f["rotation_random"])), row_offset=float(f["row_offset"]),
        offset_random=float(f["offset_random"]), position_random=float(f["position_random"]),
        mask_probability=float(f["mask_probability"]), luminance_random=float(f["luminance_random"]),
        seed=ctx.node_seed(int(f["seed"])), blend=str(f["blend"]),
        offset=ctx.native_offset(_pair(f["offset"], "offset")))
    return _image(data, ctx.size)


@op("tiles", category="generator", fields={"shape": "square", "aspect": 1.0, **_SAMPLER_FIELDS},
    choices={"shape": _SHAPES, "blend": ("MAX", "ADD", "ALPHA")})
def _tiles(ctx: Context, _ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """
    A grid of shapes, each randomised on its own (as ``tile_sampler``, with a built-in
    ``shape`` as the pattern, ``aspect`` times as wide as tall within its cell).
    """
    # As many pattern pixels as the stamp covers in the image (within limits), so hard shapes
    # keep hard edges at any size.
    cell = ctx.size / min(int(f["x_count"]), int(f["y_count"])) * float(f["scale"])
    resolution = int(np.clip(math.ceil(cell), 16, 1024)) if finite(cell) else 64
    return _sample_tiles(ctx, _pattern(str(f["shape"]), float(f["aspect"]), resolution), f)


@op("gradient", category="generator", fields={"axis": "U", "mirror": False, "repeat": 1, "offset": [0.0, 0.0]},
    choices={"axis": ("U", "V")})
def _gradient_op(ctx: Context, _ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """
    A ramp from 0 to 1 along U or V, ``repeat`` times across the tile; ``mirror`` makes it run
    up and back down, so it has no seam.
    """
    repeat = int(f["repeat"])
    if repeat < 1:
        raise ValueError("gradient repeat must be at least 1")
    u, v = ctx.uv(_pair(f["offset"], "offset"))
    t = ((u if f["axis"] == "U" else v) * repeat) % 1.0
    return _f32(1.0 - np.abs(2.0 * t - 1.0) if f["mirror"] else t)


@op("checker", category="generator", fields={"count": 8, "offset": [0.0, 0.0]})
def _checker(ctx: Context, _ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """A checkerboard of ``count`` x ``count`` squares (keep it even for it to tile)."""
    count = int(f["count"])
    if count < 1:
        raise ValueError("checker count must be at least 1")
    u, v = ctx.uv(_pair(f["offset"], "offset"))
    return _f32((np.floor(u * count) + np.floor(v * count)) % 2)


@op("white_noise", category="generator", fields={"seed": 0})
def _white_noise(ctx: Context, _ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """A random value per pixel."""
    x, y = ctx.pixels()
    return _f32(_hash(x, y, ctx.node_seed(int(f["seed"]))))


# --------------------------------------------------------------------------------------------
# Pattern


@op("tile_sampler", category="pattern", inputs=(Input("pattern", "pattern"),),
    fields=_SAMPLER_FIELDS, choices={"blend": ("MAX", "ADD", "ALPHA")})
def _tile_sampler(ctx: Context, ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """
    Stamp ``pattern`` once per cell of an ``x_count`` x ``y_count`` grid, each stamp scaled,
    rotated (degrees), moved, dimmed or left out at random; ``row_offset`` (cells) shifts odd
    rows. Blends overlaps by ``MAX``, ``ADD`` or ``ALPHA`` (later over earlier).
    """
    return _sample_tiles(ctx, _coerce_gray(ins["pattern"]), f)


def _coerce_gray(image: Image) -> Image:
    return image if image.ndim == 2 else _f32(image[:, :, :3] @ _LUMA)


@op("flood_fill", category="pattern", inputs=(Input("input", "gray"),),
    fields={"threshold": 0.5, "diagonal": False})
def _flood_fill(ctx: Context, ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """
    The islands of a mask (pixels above ``threshold``, joined across the tile's edges) as RGB
    data: R and G are the pixel's place in its island's bounding box (0..1), B the island's share
    of the image. Black outside every island.
    """
    found = _islands(ctx, ins["input"], float(f["threshold"]), bool(f["diagonal"]), 0)
    return _f32(np.dstack((found["bbox_uv"], found["size"])))


@op("flood_fill_random", category="pattern", inputs=(Input("input", "gray"),),
    fields={"threshold": 0.5, "diagonal": False, "seed": 0})
def _flood_fill_random(ctx: Context, ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """One random grey per island of a mask (0 outside), e.g. to vary each brick or stone."""
    return _islands(ctx, ins["input"], float(f["threshold"]), bool(f["diagonal"]), int(f["seed"]))["random"]


@op("flood_fill_gradient", category="pattern", inputs=(Input("input", "gray"),),
    fields={"threshold": 0.5, "diagonal": False, "angle": 0.0, "angle_random": 0.0, "seed": 0})
def _flood_fill_gradient(ctx: Context, ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """
    A 0..1 ramp across each island of a mask, at ``angle`` degrees plus up to ``angle_random``
    either way per island (0 outside).
    """
    found = _islands(ctx, ins["input"], float(f["threshold"]), bool(f["diagonal"]), int(f["seed"]))
    angle = np.radians(float(f["angle"]) + float(f["angle_random"]) * (2.0 * found["random"] - 1.0))
    cos, sin = np.cos(angle), np.sin(angle)
    uv = found["bbox_uv"] - 0.5
    ramp = 0.5 + (uv[:, :, 0] * cos + uv[:, :, 1] * sin) / np.maximum(np.abs(cos) + np.abs(sin), 1e-6)
    return _f32(np.where(found["inside"] > 0.0, ramp, 0.0))


# --------------------------------------------------------------------------------------------
# Filters


@op("blur", category="filter", inputs=(Input("input"),), fields={"radius": 0.01})
def _blur_op(ctx: Context, ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """Gaussian blur; ``radius`` is the standard deviation in tiles."""
    return _blur(ins["input"], float(f["radius"]) * ctx.size)


@op("slope_blur", category="filter", inputs=(Input("input"), Input("slope", "gray")),
    fields={"intensity": 0.05, "samples": 8, "mode": "BLUR"}, choices={"mode": ("BLUR", "MIN", "MAX")})
def _slope_blur(ctx: Context, ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """
    Smear ``input`` downhill on ``slope`` (each pixel gathers from uphill, ``intensity`` tiles
    per unit of gradient): ``BLUR`` averages, ``MIN`` erodes, ``MAX`` grows.
    """
    image = ins["input"]
    channels = 1 if image.ndim == 2 else image.shape[2]
    data = _agent.tex_slope_blur(_f32(image), _f32(ins["slope"]), ctx.size, ctx.size,
                                 intensity=float(f["intensity"]), samples=int(f["samples"]), mode=str(f["mode"]))
    return _image(data, ctx.size, channels)


@op("directional_blur", category="filter", inputs=(Input("input"),),
    fields={"angle": 0.0, "length": 0.02, "samples": 16})
def _directional_blur(ctx: Context, ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """Motion blur along ``angle`` (degrees), ``length`` tiles long."""
    samples = int(f["samples"])
    if samples < 1 or samples > 256:
        raise ValueError("directional_blur samples must be 1 to 256")
    angle = math.radians(float(f["angle"]))
    length = float(f["length"]) * ctx.size
    x, y = _grid(ctx.size)
    total = np.zeros_like(ins["input"], dtype=np.float64)
    for k in range(samples):
        t = ((k + 0.5) / samples - 0.5) * length
        total += _sample(ins["input"], x + t * math.cos(angle), y + t * math.sin(angle))
    return _f32(total / samples)


@op("warp", category="filter", inputs=(Input("input"), Input("gradient", "gray")), fields={"intensity": 0.02})
def _warp(ctx: Context, ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """Push ``input`` along the slope of ``gradient`` by ``intensity`` tiles per unit of gradient."""
    du, dv = _gradient(ins["gradient"])
    x, y = _grid(ctx.size)
    shift = float(f["intensity"]) * ctx.size
    return _sample(ins["input"], x + shift * du, y + shift * dv)


@op("directional_warp", category="filter", inputs=(Input("input"), Input("intensity_map", "gray")),
    fields={"angle": 0.0, "intensity": 0.05})
def _directional_warp(ctx: Context, ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """Push ``input`` along ``angle`` (degrees) by ``intensity`` tiles times ``intensity_map``."""
    angle = math.radians(float(f["angle"]))
    shift = float(f["intensity"]) * ctx.size * ins["intensity_map"].astype(np.float64)
    x, y = _grid(ctx.size)
    return _sample(ins["input"], x + shift * math.cos(angle), y + shift * math.sin(angle))


@op("transform", category="filter", inputs=(Input("input"),),
    fields={"tiling": [1.0, 1.0], "rotation": 0.0, "translate": [0.0, 0.0]})
def _transform(ctx: Context, ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """
    Repeat ``input`` ``tiling`` times across (x, y), rotate it ``rotation`` degrees about the
    tile's centre and move it ``translate`` tiles. Whole tilings and quarter turns keep it tiling.
    """
    tile_x, tile_y = _pair(f["tiling"], "transform tiling")
    if tile_x == 0.0 or tile_y == 0.0:
        raise ValueError("transform tiling must not be 0")
    move_x, move_y = _pair(f["translate"], "transform translate")
    angle = math.radians(float(f["rotation"]))
    cos, sin = math.cos(angle), math.sin(angle)
    size = ctx.size
    sx, sy = ctx.shift
    x, y = ctx.pixels()
    # Work in the shifted domain's coordinates (tiles) so the result rolls with the offset.
    px = (x + 0.5) / size - 0.5 - move_x
    py = (y + 0.5) / size - 0.5 - move_y
    qx = (cos * px - sin * py) * tile_x + 0.5
    qy = (sin * px + cos * py) * tile_y + 0.5
    return _sample(ins["input"], qx * size - 0.5 - sx, qy * size - 0.5 - sy)


@op("levels", category="filter", inputs=(Input("input"),),
    fields={"in_low": 0.0, "in_high": 1.0, "gamma": 1.0, "out_low": 0.0, "out_high": 1.0})
def _levels(_ctx: Context, ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """Map ``in_low``..``in_high`` to ``out_low``..``out_high`` through ``gamma`` (clipped)."""
    low, high = float(f["in_low"]), float(f["in_high"])
    gamma = float(f["gamma"])
    if high == low or gamma <= 0.0:
        raise ValueError("levels needs in_high different from in_low and gamma above 0")
    t = np.clip((ins["input"].astype(np.float64) - low) / (high - low), 0.0, 1.0) ** (1.0 / gamma)
    return _f32(float(f["out_low"]) + t * (float(f["out_high"]) - float(f["out_low"])))


@op("curve", category="filter", inputs=(Input("input"),), fields={"points": [[0.0, 0.0], [1.0, 1.0]]})
def _curve(_ctx: Context, ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """Remap values through straight segments between ``points`` ([x, y] pairs; x sorted)."""
    points = np.array(f["points"], dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("curve points must be at least 2 [x, y] pairs of finite numbers")
    if (np.diff(points[:, 0]) < 0.0).any():
        raise ValueError("curve points must be sorted by x")
    return _f32(np.interp(ins["input"], points[:, 0], points[:, 1]))


@op("invert", category="filter", inputs=(Input("input"),))
def _invert(_ctx: Context, ins: Mapping[str, Image], _f: Mapping[str, Any]) -> Image:
    """1 - the value."""
    return _f32(1.0 - ins["input"])


@op("clamp", category="filter", inputs=(Input("input"),), fields={"low": 0.0, "high": 1.0})
def _clamp(_ctx: Context, ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """Clip values to ``low``..``high``."""
    return _f32(np.clip(ins["input"], float(f["low"]), float(f["high"])))


@op("histogram_scan", category="filter", inputs=(Input("input", "gray"),),
    fields={"position": 0.5, "contrast": 0.5})
def _histogram_scan(_ctx: Context, ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """
    A mask from a grey image: ``position`` 0 keeps nothing, 1 everything (it moves the
    threshold down from 1); ``contrast`` 1 is a hard edge, 0 a full ramp.
    """
    threshold = 1.0 - float(f["position"])
    width = max(1.0 - float(f["contrast"]), 1e-4)
    return _f32(_smoothstep(threshold - 0.5 * width, threshold + 0.5 * width, ins["input"]))


@op("histogram_range", category="filter", inputs=(Input("input"),), fields={"range": 0.5, "position": 0.5})
def _histogram_range(_ctx: Context, ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """Squeeze values into a band ``range`` wide, placed at ``position``."""
    spread = float(f["range"])
    return _f32(ins["input"] * spread + (1.0 - spread) * float(f["position"]))


def _signed_edge_distance(ctx: Context, image: Image, threshold: float, limit_px: float) -> tuple[Image, Image]:
    """Distance (pixels) of inside pixels to the outside, and of outside pixels to the inside."""
    gray = _coerce_gray(image)
    inside = _f32(gray > threshold)
    to_outside = _distance(1.0 - inside, ctx.size, 0.5, limit_px)
    to_inside = _distance(inside, ctx.size, 0.5, limit_px)
    return to_outside, to_inside


@op("edge_detect", category="filter", inputs=(Input("input"),), fields={"threshold": 0.5, "width": 0.005})
def _edge_detect(ctx: Context, ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """A line ``width`` tiles either side of where the input crosses ``threshold``."""
    width = float(f["width"]) * ctx.size
    if width <= 0.0:
        raise ValueError("edge_detect width must be above 0")
    to_outside, to_inside = _signed_edge_distance(ctx, ins["input"], float(f["threshold"]), width + 2.0)
    # A pixel's distance to the edge is half a pixel less than to the nearest pixel across it.
    nearest = np.maximum(_blur(_f32(np.where(to_outside > 0.0, to_outside, to_inside)), 1.0) - 0.5, 0.0)
    return _f32(np.clip(1.0 - nearest / width, 0.0, 1.0))


@op("distance", category="filter", inputs=(Input("input"),), fields={"threshold": 0.5, "max_distance": 0.1})
def _distance_op(ctx: Context, ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """Distance to the nearest pixel above ``threshold``, as a share of ``max_distance`` tiles (0..1)."""
    limit = float(f["max_distance"]) * ctx.size
    if limit <= 0.0:
        raise ValueError("distance max_distance must be above 0")
    return _f32(_distance(_coerce_gray(ins["input"]), ctx.size, float(f["threshold"]), limit) / limit)


@op("bevel", category="filter", inputs=(Input("input"),), fields={"threshold": 0.5, "width": 0.02, "smooth": True})
def _bevel(ctx: Context, ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """
    A height from a mask: 0 at the shapes' edges rising to 1 ``width`` tiles in (rounded if
    ``smooth``); 0 outside.
    """
    width = float(f["width"]) * ctx.size
    if width <= 0.0:
        raise ValueError("bevel width must be above 0")
    inside = _f32(_coerce_gray(ins["input"]) > float(f["threshold"]))
    to_outside = _distance(1.0 - inside, ctx.size, 0.5, width + 2.0)
    # A distance field from a hard mask steps along diagonal edges; a normal map would show the
    # steps as dashes, so soften it by about a pixel first.
    t = np.clip((_blur(to_outside, 1.0) - 0.5) / width, 0.0, 1.0)
    return _f32(t * t * (3.0 - 2.0 * t) if f["smooth"] else t)


_BLENDS = ("copy", "add", "subtract", "multiply", "screen", "overlay", "min", "max", "switch")


@op("blend", category="filter", inputs=(Input("a"), Input("b"), Input("mask", "gray", required=False)),
    fields={"mode": "copy", "opacity": 1.0}, choices={"mode": _BLENDS})
def _blend(_ctx: Context, ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """
    Combine ``b`` onto ``a`` by ``mode``, weighted by ``opacity`` times ``mask`` (where given).
    ``switch`` takes ``b`` where that weight is at least 0.5, else ``a``. A grey image meeting a
    colour one is spread to its channels.
    """
    a, b = ins["a"].astype(np.float64), ins["b"].astype(np.float64)
    if a.ndim != b.ndim:
        a = a if a.ndim == 3 else np.repeat(a[:, :, None], b.shape[2], axis=2)
        b = b if b.ndim == 3 else np.repeat(b[:, :, None], a.shape[2], axis=2)
    if a.ndim == 3 and a.shape[2] != b.shape[2]:
        channels = min(a.shape[2], b.shape[2])
        a, b = a[:, :, :channels], b[:, :, :channels]
    weight: F64 | float = float(f["opacity"])
    if "mask" in ins:
        weight = ins["mask"].astype(np.float64) * float(f["opacity"])
        if a.ndim == 3:
            weight = weight[:, :, None]
    mode = str(f["mode"])
    if mode == "switch":
        return _f32(np.where(np.asarray(weight) >= 0.5, b, a))
    result = {
        "copy": lambda: b,
        "add": lambda: a + b,
        "subtract": lambda: a - b,
        "multiply": lambda: a * b,
        "screen": lambda: 1.0 - (1.0 - a) * (1.0 - b),
        "overlay": lambda: np.where(a < 0.5, 2.0 * a * b, 1.0 - 2.0 * (1.0 - a) * (1.0 - b)),
        "min": lambda: np.minimum(a, b),
        "max": lambda: np.maximum(a, b),
    }[mode]()
    return _f32(a + (result - a) * weight)


@op("gradient_map", category="filter", inputs=(Input("input", "gray"),),
    fields={"stops": [[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]})
def _gradient_map(_ctx: Context, ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """Colour a grey image: ``stops`` are [position, r, g, b] (sorted by position), blended between."""
    stops = np.array(f["stops"], dtype=np.float64)
    if stops.ndim != 2 or stops.shape[1] != 4 or len(stops) < 1 or not np.isfinite(stops).all():
        raise ValueError("gradient_map stops must be [position, r, g, b] lists of finite numbers")
    if (np.diff(stops[:, 0]) < 0.0).any():
        raise ValueError("gradient_map stops must be sorted by position")
    gray = ins["input"]
    return _f32(np.dstack([np.interp(gray, stops[:, 0], stops[:, c]) for c in (1, 2, 3)]))


def _rgb_to_hsl(rgb: F64) -> tuple[F64, F64, F64]:
    high, low = rgb.max(axis=2), rgb.min(axis=2)
    lightness = 0.5 * (high + low)
    delta = high - low
    safe = np.where(delta > 1e-9, delta, 1.0)
    saturation = np.where(delta > 1e-9, delta / np.maximum(1.0 - np.abs(2.0 * lightness - 1.0), 1e-9), 0.0)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    hue = np.where(high == r, ((g - b) / safe) % 6.0, np.where(high == g, (b - r) / safe + 2.0, (r - g) / safe + 4.0))
    return np.where(delta > 1e-9, hue / 6.0, 0.0), np.clip(saturation, 0.0, 1.0), lightness


def _hsl_to_rgb(hue: F64, saturation: F64, lightness: F64) -> F64:
    chroma = (1.0 - np.abs(2.0 * lightness - 1.0)) * saturation
    h6 = (hue % 1.0) * 6.0
    x = chroma * (1.0 - np.abs(h6 % 2.0 - 1.0))
    zero = np.zeros_like(hue)
    sector = np.floor(h6).astype(np.int64) % 6
    r = np.choose(sector, [chroma, x, zero, zero, x, chroma])
    g = np.choose(sector, [x, chroma, chroma, x, zero, zero])
    b = np.choose(sector, [zero, zero, x, chroma, chroma, x])
    m = lightness - 0.5 * chroma
    return np.dstack((r + m, g + m, b + m))


@op("hsl", category="filter", inputs=(Input("input", "color"),),
    fields={"hue": 0.0, "saturation": 0.0, "lightness": 0.0})
def _hsl(_ctx: Context, ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """Shift hue (in turns), and saturation and lightness (added, -1..1, then clipped)."""
    image = ins["input"]
    hue, saturation, lightness = _rgb_to_hsl(np.clip(image[:, :, :3].astype(np.float64), 0.0, 1.0))
    rgb = _hsl_to_rgb(hue + float(f["hue"]), np.clip(saturation + float(f["saturation"]), 0.0, 1.0),
                      np.clip(lightness + float(f["lightness"]), 0.0, 1.0))
    if image.shape[2] == 4:
        rgb = np.dstack((rgb, image[:, :, 3]))
    return _f32(rgb)


@op("grayscale", category="filter", inputs=(Input("input", "gray"),))
def _grayscale(_ctx: Context, ins: Mapping[str, Image], _f: Mapping[str, Any]) -> Image:
    """A colour image's luminance (Rec. 709 weights)."""
    return ins["input"]


@op("channel", category="filter", inputs=(Input("input"),), fields={"channel": "R"},
    choices={"channel": ("R", "G", "B", "A")})
def _channel(_ctx: Context, ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """One channel of an image (a grey image is its own every channel)."""
    image = ins["input"]
    if image.ndim == 2:
        return image
    index = "RGBA".index(str(f["channel"]))
    if index >= image.shape[2]:
        raise ValueError(f"the image has {image.shape[2]} channels, so no {f['channel']}")
    return _f32(image[:, :, index])


@op("merge", category="filter",
    inputs=(Input("r", "gray"), Input("g", "gray"), Input("b", "gray"), Input("a", "gray", required=False)))
def _merge(_ctx: Context, ins: Mapping[str, Image], _f: Mapping[str, Any]) -> Image:
    """An RGB (or RGBA, with ``a``) image from grey ones."""
    return _f32(np.dstack([ins[c] for c in "rgba" if c in ins]))


# --------------------------------------------------------------------------------------------
# Material


@op("height_to_normal", category="material", inputs=(Input("input", "gray"),),
    fields={"depth": 0.02, "format": "OPENGL"}, choices={"format": ("OPENGL", "DIRECTX")})
def _height_to_normal(_ctx: Context, ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """
    A tangent-space normal map from a height map whose 0..1 spans ``depth`` tiles of relief.
    ``OPENGL`` (Blender, Godot, Unity) has green up; ``DIRECTX`` (Unreal) has it down.
    """
    du, dv = _gradient(ins["input"])
    depth = float(f["depth"])
    normal = np.dstack((-depth * du.astype(np.float64), -depth * dv.astype(np.float64), np.ones(du.shape)))
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    if f["format"] == "DIRECTX":
        normal[:, :, 1] *= -1.0
    return _f32(normal * 0.5 + 0.5)


@op("height_to_ao", category="material", inputs=(Input("input", "gray"),),
    fields={"depth": 0.05, "radius": 0.05, "strength": 1.0})
def _height_to_ao(ctx: Context, ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """
    Ambient occlusion from a height map (0..1 spans ``depth`` tiles): how far the surroundings,
    out to ``radius`` tiles, rise above each point, summed over four scales. 1 is open, darker
    is occluded.
    """
    height = ins["input"].astype(np.float64)
    depth, radius = float(f["depth"]), float(f["radius"])
    if radius <= 0.0:
        raise ValueError("height_to_ao radius must be above 0")
    occlusion = np.zeros_like(height)
    scales = 4
    for k in range(scales):
        r = radius / (2 ** k)
        rise = np.maximum(_blur(_f32(height), 0.5 * r * ctx.size).astype(np.float64) - height, 0.0) * depth
        occlusion += np.arctan2(rise, r) / (0.5 * math.pi)
    return _f32(np.clip(1.0 - float(f["strength"]) * occlusion, 0.0, 1.0))


#: Divergence per tile times this goes into tanh: 1/64 matches 8 per pixel at 512 pixels.
_CURVATURE_GAIN = 1.0 / 64.0


@op("normal_to_curvature", category="material", inputs=(Input("input", "normal"),),
    fields={"format": "OPENGL", "strength": 1.0}, choices={"format": ("OPENGL", "DIRECTX")})
def _normal_to_curvature(_ctx: Context, ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """
    Curvature from a normal map: 0.5 flat, brighter on ridges (convex), darker in creases. It
    is measured per tile, so the same relief gives the same map at any size; at ``strength`` 1
    an edge whose normal turns 45 degrees within 1/64 of the tile is near white (or black).
    """
    normal = ins["input"][:, :, :3].astype(np.float64) * 2.0 - 1.0
    if f["format"] == "DIRECTX":
        normal[:, :, 1] *= -1.0
    du, _ = _gradient(_f32(normal[:, :, 0]))
    _, dv = _gradient(_f32(normal[:, :, 1]))
    divergence = du.astype(np.float64) + dv.astype(np.float64)  # per tile
    return _f32(0.5 + 0.5 * np.tanh(float(f["strength"]) * _CURVATURE_GAIN * divergence))


@op("height_blend", category="material", inputs=(Input("a", "gray"), Input("b", "gray")),
    fields={"offset": 0.5, "contrast": 0.9, "output": "height"}, choices={"output": ("height", "mask")})
def _height_blend(_ctx: Context, ins: Mapping[str, Image], f: Mapping[str, Any]) -> Image:
    """
    Lay height ``b`` (raised by ``offset`` - 0.5) over height ``a`` where it stands higher, with
    a transition sharp as ``contrast`` (0..1). ``output`` the combined ``height`` or the ``mask``
    of where ``b`` wins (to blend colours the same way).
    """
    a = ins["a"].astype(np.float64)
    b = ins["b"].astype(np.float64) + float(f["offset"]) - 0.5
    half = 0.5 * max(1.0 - float(f["contrast"]), 1e-3)
    mask = _smoothstep(-half, half, b - a)
    return _f32(mask if f["output"] == "mask" else a + (b - a) * mask)
