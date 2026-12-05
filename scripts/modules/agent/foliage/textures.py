# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Painted leaf atlases for ``build_tree``'s leaf cards: per cell, one cluster of leaves on a twig
whose stalk meets the cell's bottom, painted as stylized games paint them (flat colour running
from the base colour at the stalk to the tip colour at the top, a shaded half on each leaf, a
darker midrib and rim) with anti-aliased alpha.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import cast

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import number, shown, whole
from ..texture._png import write_png
from .mesh import _ATLAS_PADDING  # pyright: ignore[reportPrivateUsage] (the cards' UV inset, one value for both)

__all__ = (
    "ATLAS_KINDS",
    "leaf_atlas",
)

#: Leaf clusters ``leaf_atlas`` paints.
ATLAS_KINDS: tuple[str, ...] = ("ROUND", "MAPLE", "NEEDLE", "BLOSSOM")
_COVERAGE = 0.5  # the share of a cell's area the leaves cover (alpha over 0.5)
_TRIAL = 48  # pixels a side of the trial renders that size the leaves to _COVERAGE
_STALK = 0.012  # stalk and twig half-width, in cell heights
_MARGIN = 0.03  # leaves stay this far (cell heights) inside the clear edge: fitted, never cut by it
_PALE = 0.65  # blossom petals: the tip colour this far toward white

Floats = npt.NDArray[np.float64]


@dataclass(frozen=True)
class _Shape:
    """One painted shape, in cell coordinates (x across from the middle, y up from the bottom, as
    shares of the cell's width and height: the cards stretch a cell over the leaf's quad whatever
    its shape): ``kind`` ``twig`` (a capsule), ``leaf`` (pointed oval), ``maple`` (five lobes),
    ``needle`` (a thin capsule), ``petal`` or ``dot`` (discs)."""

    kind: str
    anchor: tuple[float, float]
    direction: tuple[float, float]  # unit
    length: float
    width: float
    tone: float  # brightness, about 1


def _heading(angle: float) -> tuple[float, float]:
    """The unit direction ``angle`` radians from straight up, positive to the right."""
    return math.sin(angle), math.cos(angle)


def _along(start: tuple[float, float], direction: tuple[float, float], distance: float) -> tuple[float, float]:
    return start[0] + direction[0] * distance, start[1] + direction[1] * distance


def _cluster(kind: str, rng: np.random.Generator) -> list[_Shape]:
    """A cluster's shapes, back to front, its stalk from the bottom middle of the cell."""
    bottom = _ATLAS_PADDING
    sway = float(rng.uniform(-0.05, 0.05))
    reach = 0.6 if kind in ("ROUND", "MAPLE") else 0.82
    top = (sway, bottom + reach)
    twig_length = math.hypot(sway, reach)
    twig_dir = (sway / twig_length, reach / twig_length)
    shapes = [_Shape("twig", (0.0, bottom), twig_dir, twig_length, 2.0 * _STALK, 0.6)]

    def on_twig(share: float, length: float = twig_length) -> tuple[float, float]:
        return _along((0.0, bottom), twig_dir, share * length)

    def tone() -> float:
        return float(rng.uniform(0.92, 1.06))

    if kind == "ROUND":
        count = int(rng.integers(5, 9))
        for i in range(count):
            share = 0.25 + 0.75 * i / count
            side = 1.0 if i % 2 else -1.0
            angle = side * math.radians(float(rng.uniform(35.0, 65.0))) * (1.0 - 0.6 * share)
            shapes.append(_Shape("leaf", on_twig(share), _heading(angle), float(rng.uniform(0.3, 0.4)),
                                 float(rng.uniform(0.15, 0.19)), tone()))
        shapes.append(_Shape("leaf", top, _heading(float(rng.uniform(-0.2, 0.2))), 0.32, 0.16, tone()))
    elif kind == "MAPLE":
        for share, angle in ((0.35, -50.0), (0.45, 50.0), (1.0, 0.0)):
            heading = _heading(math.radians(angle + float(rng.uniform(-10.0, 10.0))))
            start = on_twig(share)
            stem = 0.08
            shapes.append(_Shape("twig", start, heading, stem, 1.4 * _STALK, 0.6))
            shapes.append(_Shape("maple", _along(start, heading, stem), heading, float(rng.uniform(0.34, 0.4)), 0.0,
                                 tone()))
    elif kind == "NEEDLE":
        count = int(rng.integers(50, 72))
        for i in range(count):
            share = 0.12 + 0.88 * i / count
            side = 1.0 if i % 2 else -1.0
            angle = side * math.radians(float(rng.uniform(30.0, 60.0))) * (1.0 - 0.5 * share)
            shapes.append(_Shape("needle", on_twig(share), _heading(angle), float(rng.uniform(0.18, 0.26)), 0.03,
                                 tone()))
    else:  # BLOSSOM: two leaves low on the twig, a clump of small flowers on short stems above
        for share, angle in ((0.22, -55.0), (0.32, 55.0)):
            shapes.append(_Shape("leaf", on_twig(share), _heading(math.radians(angle)), 0.26, 0.13, tone()))
        flowers = int(rng.integers(14, 21))
        for i in range(flowers):
            share = 0.45 + 0.55 * i / (flowers - 1)
            side = 1.0 if i % 2 else -1.0
            stem = _heading(side * math.radians(float(rng.uniform(25.0, 75.0))) * (1.0 - 0.6 * share))
            start = on_twig(share)
            stem_length = float(rng.uniform(0.03, 0.14))
            shapes.append(_Shape("twig", start, stem, stem_length, 1.2 * _STALK, 0.6))
            centre = _along(start, stem, stem_length)
            turn = float(rng.uniform(0.0, 2.0 * math.pi))
            flower_tone = tone()
            for petal in range(5):
                heading = _heading(turn + petal * 2.0 * math.pi / 5.0)
                shapes.append(_Shape("petal", centre, heading, 0.035, 0.05, flower_tone))
            shapes.append(_Shape("dot", centre, (0.0, 1.0), 0.0, 0.025, 0.75))
    return shapes


def _distance(shape: _Shape, x: Floats, y: Floats) -> tuple[Floats, Floats]:
    """The shape's signed distance (cell heights, negative inside) at points (x, y), and which
    side of its axis each point is (+1, -1)."""
    dx, dy = shape.direction
    length, width = shape.length, shape.width
    px, py = x - shape.anchor[0], y - shape.anchor[1]
    s = px * dx + py * dy  # along the axis
    b = px * dy - py * dx  # across it, positive to the axis's right
    side = np.where(b >= 0.0, 1.0, -1.0)
    if shape.kind in ("twig", "needle"):
        t = np.clip(s, 0.0, length)
        return np.hypot(s - t, b) - 0.5 * width, side
    if shape.kind == "leaf":
        share = np.clip(s / max(length, 1e-9), 0.0, 1.0)
        half = 0.5 * width * np.sin(math.pi * share) ** 0.75
        return np.maximum(np.maximum(np.abs(b) - half, -s), s - length), side
    if shape.kind == "maple":
        radius = 0.5 * length
        cx, cy = s - 0.3 * radius, b  # about the leaf's centre (its notch on the stem), angle 0 along the axis
        angle = np.arctan2(cy, cx)
        # Five pointed lobes (a triangle wave in angle: corners at the tips), the back ones smaller.
        lobe = 1.0 - (2.0 / math.pi) * np.arccos(np.clip(np.abs(np.cos(2.5 * angle)), 0.0, 1.0))
        edge = radius * (0.42 + 0.58 * lobe ** 1.5) * (1.0 - 0.3 * np.abs(angle) / math.pi)
        return np.hypot(cx, cy) - edge, side
    if shape.kind == "petal":
        cx, cy = s - length, b
        return np.hypot(cx, cy) - 0.5 * width, side
    return np.hypot(px, py) - 0.5 * width, side  # dot


def _extents(shapes: Sequence[_Shape]) -> Floats:
    """Each shape's extent about its anchor (x low, x high, y low, y high, cell heights) at its own
    size, sampled finely; a twig's only above its start (the stalk meets the cell's bottom on
    purpose); NaN for one with no area. Leaves, needles and flowers grow about their anchors, so a
    grown shape's extent is this times the growth."""
    step = 0.125 / _TRIAL  # fine: a grown extent carries the growth times this error
    extents = np.full((len(shapes), 4), np.nan)
    for index, shape in enumerate(shapes):
        reach = shape.length + shape.width + step
        dx, dy = (np.asarray(grid, dtype=np.float64) for grid in np.meshgrid(
            np.arange(-reach, reach + step, step), np.arange(-reach, reach + step, step)))
        signed, _side = _distance(shape, shape.anchor[0] + dx, shape.anchor[1] + dy)
        inside = signed < 0.0
        if shape.kind == "twig":
            inside &= dy >= 0.0
        if inside.any():
            extents[index] = (dx[inside].min(), dx[inside].max(), dy[inside].min(), dy[inside].max())
    return extents


def _placed(shapes: Sequence[_Shape], extents: Floats, scale: float) -> list[_Shape]:
    """The cluster with its leaves, needles and flowers grown by ``scale``, then all of it shrunk
    about the stalk's root and lifted on a longer stalk just enough to stay ``_MARGIN`` inside the
    cell's clear edge (so it is fitted, never cut straight by the edge); twigs keep their
    thickness. ``extents`` is ``_extents(shapes)``; heights below are measured up from the root."""
    grow = np.array([1.0 if shape.kind == "twig" else scale for shape in shapes])
    anchors = np.array([shape.anchor for shape in shapes], dtype=np.float64)
    known = ~np.isnan(extents[:, 0])
    reach = extents[known] * grow[known, None]
    low_x, high_x = float((anchors[known, 0] + reach[:, 0]).min()), float((anchors[known, 0] + reach[:, 1]).max())
    low_y, high_y = float((anchors[known, 1] + reach[:, 2]).min()), float((anchors[known, 1] + reach[:, 3]).max())
    root = _ATLAS_PADDING
    half = 0.5 - _ATLAS_PADDING - _MARGIN
    room = 1.0 - _ATLAS_PADDING - _MARGIN - root
    lowest, highest = low_y - root, high_y - root
    k = min(1.0, half / max(-low_x, high_x, 1e-9), (room - _MARGIN) / max(highest - min(lowest, _MARGIN), 1e-9))
    lift = max(0.0, _MARGIN - k * lowest)  # leaves hanging below the root: a longer stalk
    placed = [replace(shape, anchor=(k * shape.anchor[0], root + lift + k * (shape.anchor[1] - root)),
                      length=shape.length * g * k, width=shape.width * (1.0 if shape.kind == "twig" else g * k))
              for shape, g in zip(shapes, grow.tolist(), strict=True)]
    if lift > 0.0:
        placed.insert(0, _Shape("twig", (0.0, root), (0.0, 1.0), lift, 2.0 * _STALK, 0.6))
    return placed


def _footprint(signed: Floats, dx: float, dy: float) -> Floats:
    """How much ``signed`` changes across one pixel (``dx`` x ``dy`` of the cell): the width of its
    edge on screen, as a shader's fwidth, so a stretched cell's edges stay sharp both ways."""
    return np.maximum(np.hypot(_step(signed, 1), _step(signed, 0)), min(dx, dy))


def _step(values: Floats, axis: int) -> Floats:
    """The larger change to a neighbour along ``axis`` at each pixel: a central difference would
    halve it on a thin shape's middle line, where the distance turns between two pixels."""
    if values.shape[axis] < 2:
        return np.zeros_like(values)
    change = np.abs(np.diff(values, axis=axis))
    before = np.concatenate((np.take(change, [0], axis=axis), change), axis=axis)
    after = np.concatenate((change, np.take(change, [-1], axis=axis)), axis=axis)
    return np.maximum(before, after)


def _render(shapes: Sequence[_Shape], width: int, height: int, base: Floats, tip: Floats,
            colour: bool) -> npt.NDArray[np.float32]:
    """The cluster drawn into a cell of ``width`` x ``height`` pixels, bottom row first: RGBA, or
    (``colour`` false) only its alpha in channel 3."""
    dx, dy = 1.0 / width, 1.0 / height  # a pixel, in shares of the cell
    out = np.zeros((height, width, 4), dtype=np.float64)
    columns = (np.arange(width) + 0.5) * dx - 0.5
    rows = (np.arange(height) + 0.5) * dy
    low_x, high_x = -0.5 + _ATLAS_PADDING, 0.5 - _ATLAS_PADDING
    low_y, high_y = _ATLAS_PADDING, 1.0 - _ATLAS_PADDING
    for shape in shapes:
        reach = shape.length + shape.width
        x0, y0 = shape.anchor
        span_x = np.flatnonzero(np.abs(columns - x0) <= reach + 2.0 * dx)
        span_y = np.flatnonzero(np.abs(rows - y0) <= reach + 2.0 * dy)
        if not len(span_x) or not len(span_y):
            continue
        x, y = (np.asarray(grid, dtype=np.float64) for grid in np.meshgrid(columns[span_x], rows[span_y]))
        signed, side = _distance(shape, x, y)
        edge = _footprint(signed, dx, dy)
        # The clear edge stays clear (a guard: _placed keeps the leaves inside it), in pixels.
        inside = np.minimum(np.minimum(x - low_x, high_x - x) / dx, np.minimum(y - low_y, high_y - y) / dy)
        alpha = np.clip(0.5 - signed / edge, 0.0, 1.0) * np.clip(0.5 + inside, 0.0, 1.0)
        window = out[span_y[0]:span_y[-1] + 1, span_x[0]:span_x[-1] + 1]
        if colour:
            t = np.clip(y, 0.0, 1.0)[..., None]
            paint = (base + (tip - base) * t) * shape.tone
            if shape.kind == "petal":  # a pale flower, one tone (a darker half would read as a pie)
                paint = np.broadcast_to((tip + (1.0 - tip) * _PALE) * shape.tone, paint.shape)
            if shape.kind in ("leaf", "maple", "needle"):
                paint = paint * np.where(side > 0.0, 0.84, 1.0)[..., None]  # the half away from the light
            if shape.kind in ("leaf", "maple"):
                ax, ay = shape.direction
                across = math.hypot(ay * dx, ax * dy)  # a pixel's width across the leaf's axis
                rib = np.abs((x - x0) * ay - (y - y0) * ax) < 0.8 * across + 0.004
                paint = paint * np.where(rib, 0.82, 1.0)[..., None]
            rim = (signed > -1.5 * edge)[..., None]
            paint = np.where(rim, paint * 0.8, paint)
            window[..., :3] = paint * alpha[..., None] + window[..., :3] * (1.0 - alpha[..., None])
        window[..., 3] = alpha + window[..., 3] * (1.0 - alpha)
    if colour:
        # Straight colour; under no leaf, the gradient (so mipmaps do not bleed black into edges).
        covered = out[..., 3:4]
        behind = base + (tip - base) * np.clip(rows, 0.0, 1.0)[:, None, None]
        out[..., :3] = np.where(covered > 0.0, out[..., :3] / np.maximum(covered, 1e-9), behind)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _sized(shapes: Sequence[_Shape]) -> list[_Shape]:
    """The cluster placed (``_placed``) at the leaf scale that covers ``_COVERAGE`` of the cell,
    bisected on small square renders (shares of a cell's area survive its stretch), or the
    largest tried, 3, if none does."""
    extents = _extents(shapes)
    low, high = 0.2, 3.0
    zero = np.zeros(3)
    for _ in range(14):
        middle = 0.5 * (low + high)
        alpha = _render(_placed(shapes, extents, middle), _TRIAL, _TRIAL, zero, zero, False)[..., 3]
        if float((alpha > 0.5).mean()) < _COVERAGE:
            low = middle
        else:
            high = middle
    return _placed(shapes, extents, 0.5 * (low + high))


def _colour(value: object, arg: str) -> Floats:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence) or len(value) != 3:
        raise ValueError(f"{arg} must be 3 numbers from 0 to 1 (RGB), not {shown(value)}")
    return np.array([number(v, arg, low=0.0, high=1.0) for v in value], dtype=np.float64)


def leaf_atlas(kind: str = "ROUND", cells: Sequence[int] = (2, 2), size: int = 1024, *,
               base: Sequence[float] = (0.18, 0.42, 0.16), tip: Sequence[float] = (0.55, 0.75, 0.3), seed: int = 0,
               filepath: str | None = None) -> npt.NDArray[np.float32]:
    """
    A painted leaf atlas: ``cells`` (columns, rows) cells, each one cluster of leaves on a twig
    whose stalk meets the cell's bottom middle, laid out as ``build_tree``'s ``leaf_atlas`` maps
    its cards (cell i at column i % columns, row i // columns from the bottom; 2 % of a cell
    left clear at each edge). The leaves are sized to cover about half of each cell, and each
    cluster is shrunk about its stalk's root as far as it needs to keep 3 % of a cell inside that
    clear edge (fitted, never cut straight by it). A cluster spans its cell's own width and
    height, whatever the cell's shape: the cards stretch a cell over a quad of the leaf's shape,
    so every layout shows the same cluster on them.

    Colour runs from ``base`` at the stalk to ``tip`` at the cell's top; each leaf has a darker
    half away from the light (the left), a darker rim and, for ``ROUND`` and ``MAPLE``, a midrib.
    ``BLOSSOM``'s petals are ``tip`` taken 65 % of the way to white (pale flowers on any palette).
    Colours are written as given (display values, as a PNG holds them); under no leaf the colour
    is the gradient's, so mipmaps do not darken the leaves' edges.

    :param kind: ``ROUND`` (oval leaves along a twig), ``MAPLE`` (three five-lobed leaves),
        ``NEEDLE`` (a sprig of needles) or ``BLOSSOM`` (a clump of small pale five-petalled
        flowers over two leaves).
    :param cells: Columns and rows, 1 to 16 each (as ``build_tree``'s ``leaf_atlas``); each cell
        at least 8 pixels a side.
    :param size: The square atlas's side in pixels, 16 to 8192.
    :param base: The colour at the stalk (RGB, 0 to 1).
    :param tip: The colour at the top.
    :param seed: Random seed, 0 or more: each cell's cluster differs, the same seed paints the
        same atlas.
    :param filepath: Also write it here as an 8-bit RGBA PNG.
    :return: The atlas, ``size`` x ``size`` x 4 float32 RGBA in 0..1, bottom row first.
    :raises ValueError: For an unknown kind, cells or size out of range, a colour that is not 3
        numbers from 0 to 1, a negative seed or an empty filepath.
    """
    if not isinstance(cast(object, kind), str) or kind.upper() not in ATLAS_KINDS:
        raise ValueError(f"kind must be one of {', '.join(ATLAS_KINDS)}, not {shown(kind)}")
    shape_kind = kind.upper()
    if isinstance(cells, str | bytes) or not isinstance(cast(object, cells), Sequence) or len(cells) != 2:
        raise ValueError(f"cells must be 2 whole numbers (columns, rows), not {shown(cells)}")
    columns, rows = (whole(c, "cells", low=1, high=16) for c in cells)
    side = whole(size, "size", low=16, high=8192)
    if side // columns < 8 or side // rows < 8:
        raise ValueError(f"cells {columns} x {rows} of a {side}-pixel atlas are under 8 pixels: fewer cells or a "
                         "larger size")
    low, high = _colour(base, "base"), _colour(tip, "tip")
    start = whole(seed, "seed", low=0)
    if filepath is not None and (not isinstance(cast(object, filepath), str) or not filepath.strip()):
        raise ValueError(f"filepath must name a PNG file, not {shown(filepath)}")
    atlas = np.zeros((side, side, 4), dtype=np.float32)
    edges_x = [round(c * side / columns) for c in range(columns + 1)]
    edges_y = [round(r * side / rows) for r in range(rows + 1)]
    for cell in range(columns * rows):
        cx, cy = cell % columns, cell // columns
        width, height = edges_x[cx + 1] - edges_x[cx], edges_y[cy + 1] - edges_y[cy]
        rng = np.random.default_rng((start, cell))
        shapes = _cluster(shape_kind, rng)
        placed = _sized(shapes)
        atlas[edges_y[cy]:edges_y[cy + 1], edges_x[cx]:edges_x[cx + 1]] = _render(placed, width, height, low, high,
                                                                                   True)
    if filepath is not None:
        _ = write_png(bpy.path.abspath(filepath), atlas, bit_depth=8)
    return atlas
