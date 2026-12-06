# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false

"""
Matching a model to its concept turnaround: split the turnaround sheet into its views, render the
model's silhouette in each, and measure how the shapes differ; ``align`` also finds how far the
model is turned from the concept's camera.

Shape only: both silhouettes are scaled to the same height, so the model's absolute size is not
judged (``height_m`` reports it). Views are world-space, as in ``agent.snapshot``: "front" looks
along +Y, "right" (alias "side") along -X. Masks are boolean arrays whose row order is stated by
``origin`` (``"TOP"``: row 0 is the top of the picture).
"""

from __future__ import annotations

__all__ = (
    "align",
    "match",
    "silhouette",
    "split_sheet",
)

import math
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Vector

from ._numbers import number, whole
from ._result import returns
from .image import ORIGINS
from .image import grid as _image_grid
from .image import read as _image_read
from .image import write as _image_write
from .schema import suggest
from .snapshot import (
    VIEWS,
    GBuffer,
    _check_size,  # pyright: ignore[reportPrivateUsage]
    _draw_gbuffer,  # pyright: ignore[reportPrivateUsage]
    _look,  # pyright: ignore[reportPrivateUsage]
    _render,  # pyright: ignore[reportPrivateUsage]
    _resolve,  # pyright: ignore[reportPrivateUsage]
    _world_bounds,  # pyright: ignore[reportPrivateUsage]
)

Mask = npt.NDArray[np.bool_]
Ints = npt.NDArray[np.int64]

#: View names this module also accepts.
ALIASES = {"side": "right"}
#: Panels are separated by background gaps at least this fraction of the sheet's width.
_GAP = 0.02
#: Both silhouettes are scaled to this many rows before they are compared.
_ROWS = 256
# Views drawn facing either way on a sheet: only these are tried mirrored. Front and back views are compared as
# drawn, since a figure's left and right differ less than a generated model differs from its concept (Task 83).
_FACING = ("right", "left", "three_quarter")
_COLORS = {
    "background": (0.08, 0.08, 0.08, 1.0),
    "reference": (0.9, 0.15, 0.15, 1.0),
    "model": (0.1, 0.85, 0.9, 1.0),
    "both": (0.95, 0.95, 0.95, 1.0),
}

_sheet_counter = 0


def _check_origin(origin: object) -> str:
    if origin not in ORIGINS:
        raise ValueError(f"origin must be 'TOP' or 'BOTTOM', not {origin!r}")
    return cast("str", origin)


def _view_name(view: object) -> str:
    name = ALIASES.get(str(view), str(view))
    if not isinstance(view, str) or name not in VIEWS:
        raise ValueError(f"unknown view {view!r}{suggest(str(view), [*VIEWS, *ALIASES])}; views: {', '.join(VIEWS)}")
    return name


def _views(views: Sequence[str]) -> list[str]:
    if isinstance(views, str) or not views:
        raise ValueError(f"views must be a non-empty list of view names, not {views!r}")
    names = [_view_name(view) for view in views]
    if len(set(names)) != len(names):
        raise ValueError(f"views repeat a view: {list(views)}")
    return names


def _pixels(image: str | Path | npt.ArrayLike, origin: str) -> npt.NDArray[np.float32]:
    """An image (a file, always top row first, or an array in ``origin`` order) as RGBA, top row first."""
    if isinstance(image, (str, Path)):
        return _image_read(image, origin="TOP")
    array = np.asarray(image, dtype=np.float32)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError(f"image must be H x W, H x W x 3 or H x W x 4, not shape {array.shape}")
    if array.shape[2] == 3:
        array = np.concatenate((array, np.ones((*array.shape[:2], 1), dtype=np.float32)), axis=2)
    return array if origin == "TOP" else array[::-1]


def _border(channel: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    return np.concatenate((channel[0], channel[-1], channel[:, 0], channel[:, -1]))


def _foreground(pixels: npt.NDArray[np.float32], background: str | Sequence[float], tolerance: float) -> Mask:
    """
    Pixels that differ from the background colour by more than ``tolerance`` in a channel; on a
    transparent background (``"AUTO"``, the border mostly clear), the opaque pixels.
    """
    rgb, alpha = pixels[..., :3], pixels[..., 3]
    if not 0.0 <= tolerance < 1.0:
        raise ValueError(f"tolerance must be from 0 to 1, not {tolerance}")
    if isinstance(background, str):
        if background != "AUTO":
            raise ValueError(f"background must be 'AUTO' or an RGB colour, not {background!r}")
        if float(np.median(_border(alpha))) < 0.5:
            # A clear background stores any colour (often black or white): only alpha is the figure.
            return alpha >= 0.5
        border = _border(rgb)
        colour = np.median(border, axis=0)
    else:
        colour = np.asarray(background, dtype=np.float32)[:3]
        if colour.shape != (3,):
            raise ValueError(f"background must be 'AUTO' or an RGB colour, not {background!r}")
    return (np.abs(rgb - colour).max(axis=2) > tolerance) & (alpha >= 0.5)


def _panel_runs(foreground: Mask) -> list[tuple[int, int]]:
    """Column ranges ``[start, end)`` of the panels: foreground columns, with smaller gaps bridged."""
    width = foreground.shape[1]
    columns = foreground.any(axis=0)
    runs: list[list[int]] = []
    for x in np.flatnonzero(columns).tolist():
        if runs and x - runs[-1][1] < max(1, round(_GAP * width)):
            runs[-1][1] = x + 1
        else:
            runs.append([x, x + 1])
    return [(start, end) for start, end in runs]


@returns(dynamic=True)
def split_sheet(image: str | Path | npt.ArrayLike, *, views: Sequence[str] = ("front", "right", "back"),
                origin: str, background: str | Sequence[float] = "AUTO", tolerance: float = 0.08
                ) -> dict[str, Mask]:
    """
    Split a turnaround sheet (the views side by side, left to right) into a mask per view.

    The background colour is the median of the border pixels (``"AUTO"``) or ``background``; a
    pixel is the figure where a channel differs from it by more than ``tolerance``, and alpha
    below 0.5 is background. With ``"AUTO"`` on a transparent sheet (the border mostly clear),
    alpha alone decides, whatever colour the clear pixels store. Panels are the runs of figure columns, separated by background gaps
    at least 2 % of the sheet's width.

    :param image: A file (its rows are top first) or an array (H x W, x 3 or x 4) in ``origin`` order.
    :param views: The views in the sheet, left to right ("side" means "right").
    :param origin: The row order of an array ``image`` and of the returned masks.
    :return: ``{view: mask}``: boolean, the sheet's height by the panel's width.
    :raises ValueError: The sheet holds a different number of panels than ``views`` (both counts
        and the panels' columns are named), a bad view, background or tolerance.
    """
    order = _check_origin(origin)
    names = _views(views)
    top = _pixels(image, order)
    limit = number(tolerance, "tolerance")
    figure = _foreground(top, background, limit)
    runs = _panel_runs(figure)
    if len(runs) != len(names):
        found = ", ".join(f"{start}-{end - 1}" for start, end in runs) or "none"
        raise ValueError(f"the sheet has {len(runs)} panels (figures separated by background), at columns {found}, "
                         f"but {len(names)} views were given ({', '.join(names)}); a figure broken by a gap, or "
                         f"background taken for figure, changes the count: check background ({background!r}) "
                         f"and tolerance ({limit:g})")
    masks = {name: figure[:, start:end] for name, (start, end) in zip(names, runs, strict=True)}
    return {name: np.ascontiguousarray(mask if order == "TOP" else mask[::-1]) for name, mask in masks.items()}


def _objects(objects: Iterable[bpy.types.Object | str]) -> list[bpy.types.Object]:
    if isinstance(objects, (str, bpy.types.Object)):
        objects = [objects]
    found: list[bpy.types.Object] = []
    for item in objects:
        if isinstance(item, bpy.types.Object):
            found.append(item)
            continue
        obj = bpy.data.objects.get(item)
        if obj is None:
            raise ValueError(f"no object {item!r}{suggest(item, bpy.data.objects.keys())}")
        found.append(obj)
    if not found:
        raise ValueError("objects is empty")
    return found


def silhouette(objects: Iterable[bpy.types.Object | str], view: str, *, origin: str, size: int = 512) -> Mask:
    """
    The pixels the objects cover in a view (``snapshot``'s framing, depth tested): a boolean
    ``size`` x ``size`` mask in ``origin`` row order (``size`` at least 32).
    """
    order = _check_origin(origin)
    size = _check_size(size)
    depth = np.full(size * size, np.inf, dtype=np.float32)
    _ = _render(_objects(objects), _view_name(view), "DEPTH", size=size, wire=False, attribute=None, uv_map=None,
                depth_out=depth)
    bottom = np.isfinite(depth).reshape(size, size)
    return np.ascontiguousarray(bottom if order == "BOTTOM" else bottom[::-1])


def _crop(mask: Mask, what: str) -> Mask:
    rows, columns = np.nonzero(mask)
    if len(rows) == 0:
        raise ValueError(f"{what} is empty: nothing to compare")
    return mask[rows.min():rows.max() + 1, columns.min():columns.max() + 1]


def _fill_holes(mask: Mask) -> Mask:
    """
    ``mask`` with the background it encloses filled: the background the border's cannot reach
    (4-connected), found by joining each row's runs of background to the overlapping runs above.
    """
    background = np.pad(~mask, 1, constant_values=True)  # the frame joins all the outside
    change = np.diff(background.astype(np.int8), axis=1, prepend=0, append=0)
    run_rows, starts = np.nonzero(change == 1)
    ends = np.nonzero(change == -1)[1]
    parent = list(range(len(starts)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    rows = mask.shape[0] + 2  # with the frame
    first = cast("list[int]", np.searchsorted(run_rows, np.arange(rows + 1, dtype=np.int64)).tolist())
    begin, finish = starts.tolist(), ends.tolist()
    for row in range(1, rows):
        i, i_end, j, j_end = first[row - 1], first[row], first[row], first[row + 1]
        while i < i_end and j < j_end:
            if begin[i] < finish[j] and begin[j] < finish[i]:
                parent[root(i)] = root(j)
            if finish[i] < finish[j]:
                i += 1
            else:
                j += 1
    outside = root(0)  # the frame's top row is one run
    hole = np.array([root(i) != outside for i in range(len(starts))], dtype=np.bool_)
    if not hole.any():
        return mask
    fill = np.zeros((rows, mask.shape[1] + 3), dtype=np.int32)
    np.add.at(fill, (run_rows[hole], starts[hole]), 1)
    np.add.at(fill, (run_rows[hole], ends[hole]), -1)
    return mask | (np.cumsum(fill, axis=1)[1:-1, 1:-2] > 0)


def _to_rows(mask: Mask, rows: int) -> Mask:
    """
    ``mask`` scaled to ``rows`` rows, its aspect kept: a pixel is set where at least half its
    block is (nearest neighbour when enlarging).
    """
    height, width = mask.shape
    columns = max(1, round(width * rows / height))

    def blocks(source: int, target: int) -> tuple[Ints, Ints]:
        first = np.minimum((np.arange(target) * source // target).astype(np.int64), source - 1)
        sizes = np.diff(np.append(first, source))
        return first, np.maximum(sizes, 1)  # repeated starts (enlarging) take one row or column

    row_first, row_sizes = blocks(height, rows)
    column_first, column_sizes = blocks(width, columns)
    covered = np.add.reduceat(np.add.reduceat(mask.astype(np.float32), row_first, axis=0), column_first, axis=1)
    return covered >= 0.5 * row_sizes[:, None] * column_sizes[None, :]


def _scaled(mask: Mask, what: str) -> tuple[Mask, tuple[int, int]]:
    """``mask`` filled, cropped and scaled to ``_ROWS`` rows, and its cropped size."""
    cropped = _crop(_fill_holes(mask), what)
    scaled = _to_rows(cropped, _ROWS)
    if not scaled.any():
        raise ValueError(f"{what} thins away when scaled to {_ROWS} rows: its strokes are too thin; give "
                         f"filled figures or closed outlines")
    return scaled, (cropped.shape[0], cropped.shape[1])


def _compare(model: Mask, reference: Mask, bands: int, view: str
             ) -> tuple[dict[str, Any], npt.NDArray[np.float32]]:
    """
    Shape numbers for two top-first masks, and their overlay (top row first); in a view in
    ``_FACING``, the reference mirrored when that matches better (sheets draw such views facing
    either way).
    """
    a, model_size = _scaled(model, f"the model's {view} silhouette")
    b, reference_size = _scaled(reference, f"the {view} reference")
    numbers, overlay = _align(a, b, bands)
    flip = False
    if view in _FACING:
        mirrored, mirrored_overlay = _align(a, np.ascontiguousarray(b[:, ::-1]), bands)
        flip = mirrored["iou"] > numbers["iou"]
        if flip:
            numbers, overlay = mirrored, mirrored_overlay
    return {"iou": numbers["iou"],
            "height_to_width": [round(model_size[0] / model_size[1], 4), round(reference_size[0] / reference_size[1], 4)],
            "band_width_error": numbers["band_width_error"], "worst_bands": numbers["worst_bands"],
            "mirrored": flip}, overlay


def _align(a: Mask, b: Mask, bands: int) -> tuple[dict[str, Any], npt.NDArray[np.float32]]:
    """IoU and band widths of two masks of ``_ROWS`` rows, centred on their centroids across."""
    shift = round(float(np.nonzero(b)[1].mean()) - float(np.nonzero(a)[1].mean()))
    left = min(0, shift)
    width = max(b.shape[1], shift + a.shape[1]) - left
    model_canvas = np.zeros((_ROWS, width), dtype=np.bool_)
    reference_canvas = np.zeros((_ROWS, width), dtype=np.bool_)
    model_canvas[:, shift - left:shift - left + a.shape[1]] = a
    reference_canvas[:, -left:-left + b.shape[1]] = b
    both = model_canvas & reference_canvas
    union = int((model_canvas | reference_canvas).sum())
    errors: list[float] = []
    for rows in np.array_split(np.arange(_ROWS), bands):
        model_width = float(model_canvas[rows].sum(axis=1).mean())
        reference_width = float(reference_canvas[rows].sum(axis=1).mean())
        if reference_width > 0.0:
            errors.append(abs(model_width - reference_width) / reference_width)
        else:
            errors.append(0.0 if model_width == 0.0 else 1.0)
    worst = sorted((i for i, error in enumerate(errors) if error > 0.0), key=lambda i: -errors[i])[:3]
    numbers = {
        "iou": round(int(both.sum()) / union, 4) if union else 0.0,
        "band_width_error": round(float(np.mean(errors)), 4),
        "worst_bands": worst,
    }
    overlay = np.empty((_ROWS, width, 4), dtype=np.float32)
    overlay[...] = _COLORS["background"]
    overlay[reference_canvas & ~model_canvas] = _COLORS["reference"]
    overlay[model_canvas & ~reference_canvas] = _COLORS["model"]
    overlay[both] = _COLORS["both"]
    return numbers, overlay


def _mask_of(value: object, what: str, origin: str | None) -> Mask:
    """
    A mask, top row first: a file's figure, or an array in ``origin`` order (a boolean mask, or an
    image whose figure is taken).
    """
    if isinstance(value, (str, Path)):
        return _foreground(_image_read(value, origin="TOP"), "AUTO", 0.08)
    if origin is None:
        raise ValueError(f"origin is required when {what} is an array: 'TOP' or 'BOTTOM'")
    order = _check_origin(origin)
    array = np.asarray(value)
    if array.dtype == np.bool_:
        if array.ndim != 2:
            raise ValueError(f"{what} must be an H x W mask, not shape {array.shape}")
        return array if order == "TOP" else array[::-1]
    return _foreground(_pixels(array, order), "AUTO", 0.08)  # _pixels gives rows top first


def _reference_masks(reference: object, names: list[str], origin: str | None) -> dict[str, Mask]:
    """The reference as top-first masks for ``names``."""
    if isinstance(reference, Mapping):
        given: dict[str, object] = {}
        keys: dict[str, object] = {}
        for key, value in cast("Mapping[str, object]", reference).items():
            name = _view_name(key)
            if name in given:
                raise ValueError(f"the reference gives the {name} view twice, as {keys[name]!r} and {key!r} "
                                 f"('side' means 'right')")
            given[name], keys[name] = value, key
        missing = [name for name in names if name not in given]
        if missing:
            raise ValueError(f"the reference has no {', '.join(missing)} view (it has {', '.join(given)})")
        return {name: _mask_of(given[name], f"the reference's {name} view", origin) for name in names}
    if isinstance(reference, (str, Path)):
        return split_sheet(reference, views=names, origin="TOP")
    if origin is None:
        raise ValueError("origin is required when the reference is an array: 'TOP' or 'BOTTOM'")
    order = _check_origin(origin)
    split = split_sheet(cast("npt.ArrayLike", reference), views=names, origin=order)
    return {name: mask if order == "TOP" else mask[::-1] for name, mask in split.items()}


def _height_m(objects: Sequence[bpy.types.Object]) -> float:
    """The world height of the objects drawn (those with geometry: not a rig, empty or light)."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    drawn = [obj.evaluated_get(depsgraph) for obj in _resolve(objects)]
    heights = [(obj.matrix_world @ Vector(corner)).z for obj in drawn for corner in obj.bound_box]
    return round(max(heights) - min(heights), 4)


@returns("views", "mean_iou", "height_m", "filepath",
         nested={"views": ("*",), "views.*": ("iou", "height_to_width", "band_width_error", "worst_bands",
                                                     "mirrored")})
def match(objects: Iterable[bpy.types.Object | str], reference: str | Path | npt.ArrayLike | Mapping[str, Any], *,
          views: Sequence[str] = ("front", "right", "back"), size: int = 512, bands: int = 16,
          origin: str | None = None, filepath: str | None = None) -> dict[str, Any]:
    """
    How well the objects' silhouettes match a concept turnaround, view by view.

    In each view both silhouettes have their enclosed background filled (a closed line-art
    outline counts as its figure), are cropped to their bounds, scaled to the same height (aspect
    kept) and centred on their centroids across. In side and three-quarter views the reference is
    also tried mirrored, and the better match kept (sheets draw those facing either way). Front,
    back, top and bottom views are compared as drawn: a figure's left and right differ less than a
    generated model differs from its concept, so a mirrored match there would be noise. Then:

    - ``iou``: shared area over combined area (1 is a perfect match);
    - ``height_to_width``: [model, reference] proportions of the silhouettes' bounds;
    - ``band_width_error``: over ``bands`` horizontal bands, the mean of |model width - reference
      width| / reference width (0.3: 30 % too wide or narrow on average);
    - ``worst_bands``: up to three bands that differ most, worst first (0 is the top band); bands
      that match exactly are not listed;
    - ``mirrored``: the reference matched better mirrored left to right: a side or three-quarter
      view drawn facing the other way. Always false in other views; a model whose left and right
      are swapped shows there as a lower ``iou``, and in colour on a turnaround of it.

    :param objects: Objects (or names) drawn together.
    :param reference: A turnaround sheet (a file, or an array in ``origin`` order) holding
        ``views`` left to right, or ``{view: mask or image}`` (files, or arrays in ``origin``
        order).
    :param views: The views to compare ("side" means "right").
    :param size: Pixels per side of the model's silhouette render.
    :param origin: Row order of arrays in ``reference``; required when it holds any.
    :param filepath: Where to write the overlay sheet (reference only red, model only cyan, both
        white); default ``<bpy.app.tempdir>/agent_reference_<n>.png``.
    :return: {"views": {view: {...}}, "mean_iou", "height_m": the objects' world height, "filepath"}.
    """
    global _sheet_counter
    objs = _objects(objects)
    names = _views(views)
    if isinstance(bands, bool) or not isinstance(bands, int) or not 1 <= bands <= _ROWS:  # pyright: ignore[reportUnnecessaryIsInstance] (callers send any JSON)
        raise ValueError(f"bands must be an int from 1 to {_ROWS}, not {bands!r}")
    references = _reference_masks(reference, names, origin)
    results: dict[str, dict[str, Any]] = {}
    cells: list[npt.NDArray[np.float32]] = []
    labels: list[str] = []
    for name in names:
        numbers, overlay = _compare(silhouette(objs, name, origin="TOP", size=size), references[name], bands,
                                    name)
        results[name] = numbers
        cells.append(overlay)
        labels.append(f"{name}  IoU {numbers['iou']:.2f}" + ("  mirrored" if numbers["mirrored"] else ""))
    if filepath is None:
        _sheet_counter += 1
        filepath = os.path.join(bpy.app.tempdir or "/tmp", f"agent_reference_{_sheet_counter}.png")
    sheet = _image_grid(cells, columns=len(cells), origin="TOP", labels=labels, background=(0.15, 0.15, 0.15, 1.0))
    written = _image_write(filepath, sheet, origin="TOP")
    mean_iou = round(float(np.mean([numbers["iou"] for numbers in results.values()])), 4)
    return {"views": results, "mean_iou": mean_iou, "height_m": _height_m(objs), "filepath": str(written)}



# ---------------------------------------------------------------------------------------------
# Lining the model up with a concept view


def _turned(view: str, yaw: float) -> tuple[Vector, Vector]:
    """
    ``view``'s direction to the camera and its up, with the model turned ``yaw`` degrees about +Z
    (counter-clockwise seen from above): the camera turned the other way.
    """
    direction, up = VIEWS[view]
    turn = Matrix.Rotation(math.radians(-yaw), 3, 'Z')
    return turn @ Vector(direction), turn @ Vector(up)


def _buffer(objects: Sequence[bpy.types.Object], view: str, yaw: float, size: int,
            attributes: Sequence[str] = ()) -> GBuffer:
    """
    The visibility buffer of ``view`` in ``snapshot``'s framing, with the objects turned ``yaw``
    degrees about +Z through the centre of their bounds (the camera is turned: the scene is not
    changed).
    """
    drawn = _resolve(objects)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    centre, radius = _world_bounds(drawn, depsgraph)
    direction, up = _turned(view, yaw)
    view_matrix, projection = _look(direction, up, centre, radius)
    return _draw_gbuffer(drawn, depsgraph, view_matrix, projection, size, attributes)


@dataclass(frozen=True)
class _Framed:
    """Masks cropped to the whole silhouette's bounds and scaled to ``_ROWS`` rows, and where that crop sat."""

    masks: dict[str, Mask]
    top: int
    left: int
    height: int


def _framed(masks: Mapping[str, Mask], what: str) -> _Framed:
    """
    ``masks`` framed by the whole silhouette (``"all"``) as ``match`` frames one: its enclosed
    background filled, cropped to its bounds and scaled to ``_ROWS`` rows. The other masks (its
    regions, the same shape) get the same crop and scale, unfilled.
    """
    filled = _fill_holes(masks["all"])
    rows, columns = np.nonzero(filled)
    if len(rows) == 0:
        raise ValueError(f"{what} is empty: nothing to compare")
    top, bottom, left, right = int(rows.min()), int(rows.max()) + 1, int(columns.min()), int(columns.max()) + 1
    framed = {"all": _to_rows(filled[top:bottom, left:right], _ROWS)}
    if not framed["all"].any():
        raise ValueError(f"{what} thins away when scaled to {_ROWS} rows: its strokes are too thin; give "
                         f"filled figures or closed outlines")
    for name, mask in masks.items():
        if name != "all":
            framed[name] = _to_rows(mask[top:bottom, left:right], _ROWS)
    return _Framed(framed, top, left, bottom - top)


def _concept_frames(concept: Mapping[str, Mask], view: str) -> list[tuple[bool, _Framed]]:
    """The concept's masks framed as drawn and, in a view in ``_FACING``, mirrored left to right."""
    tries = (False, True) if view in _FACING else (False,)
    return [(mirrored, _framed({name: np.ascontiguousarray(mask[:, ::-1]) if mirrored else mask
                                for name, mask in concept.items()}, f"the {view} concept")) for mirrored in tries]


def _overlap(model: _Framed, concept: _Framed) -> tuple[dict[str, float | None], int]:
    """
    Each concept region's IoU with the model's (None where both are empty), the two placed as
    ``_align`` places whole silhouettes: centred across on the whole silhouettes' centroids. Also
    how many framed columns the model is shifted right on the concept.
    """
    a, b = model.masks["all"], concept.masks["all"]
    shift = round(float(np.nonzero(b)[1].mean()) - float(np.nonzero(a)[1].mean()))
    left = min(0, shift)
    width = max(b.shape[1], shift + a.shape[1]) - left
    ious: dict[str, float | None] = {}
    for name, theirs in concept.masks.items():
        ours = np.zeros((_ROWS, width), dtype=np.bool_)
        drawn = np.zeros((_ROWS, width), dtype=np.bool_)
        ours[:, shift - left:shift - left + a.shape[1]] = model.masks[name]
        drawn[:, -left:-left + b.shape[1]] = theirs
        union = int((ours | drawn).sum())
        ious[name] = round(int((ours & drawn).sum()) / union, 4) if union else None
    return ious, shift


def _fit(model: Mapping[str, Mask], concept: Sequence[tuple[bool, _Framed]], view: str
         ) -> tuple[dict[str, float | None], bool, float, list[float]]:
    """
    Each concept region's IoU with the model's, both framed by their whole silhouettes (the
    concept mirrored when that matches the whole better); whether it was mirrored; and where the
    model's mask lands on the concept's: pixel (x, y) at ``scale * (x, y) + offset``.
    """
    ours = _framed(model, f"the model's {view} silhouette")
    best: tuple[dict[str, float | None], bool, _Framed, int] | None = None
    for mirrored, theirs in concept:
        ious, shift = _overlap(ours, theirs)
        if best is None or (ious["all"] or 0.0) > (best[0]["all"] or 0.0):
            best = (ious, mirrored, theirs, shift)
    assert best is not None
    ious, mirrored, theirs, shift = best
    scale = theirs.height / ours.height
    offset = [theirs.left - scale * ours.left + shift * theirs.height / _ROWS, theirs.top - scale * ours.top]
    return ious, mirrored, scale, offset


@returns("yaw", "scale", "offset", "iou", "mirrored")
def align(objects: Iterable[bpy.types.Object | str], mask: str | Path | npt.ArrayLike, view: str, *,
          yaw_range: float = 15.0, steps: int = 31, size: int = 512, origin: str | None = None) -> dict[str, Any]:
    """
    Line the model's camera up with a concept view: turn the model about its up axis (+Z, through
    the centre of its bounds) over ``-yaw_range`` to ``yaw_range`` degrees in ``steps`` even
    steps, frame each silhouette on the concept's as ``match`` does (enclosed background filled,
    cropped, scaled to the same height, centred across on the centroids; in side and
    three-quarter views the concept is also tried mirrored), and keep the turn whose silhouette
    matches best (the least turn among equals). The scene is not changed: the camera turns.

    :param objects: Objects (or names) drawn together.
    :param mask: The concept's silhouette in ``view``: a file (its figure), or an array in
        ``origin`` order (a boolean mask, or an image whose figure is taken).
    :param view: The view the concept shows ("side" means "right").
    :param yaw_range: The most the model is turned either way, in degrees (0 to 180).
    :param steps: How many turns are tried (1 to 721): one tries no turn; an odd count includes it.
    :param size: Pixels per side of each silhouette render.
    :param origin: Row order of ``mask`` when it is an array: 'TOP' or 'BOTTOM'.
    :return: ``yaw``: the degrees the model is turned (counter-clockwise seen from above) to match
        best; ``scale`` and ``offset`` ([x, y]): where that silhouette render (``size`` pixels,
        top row first) lands on the concept: its pixel (x, y) at ``scale * (x, y) + offset`` (on
        the concept mirrored left to right, when ``mirrored``); ``iou``; ``mirrored``.
    """
    objs = _objects(objects)
    name = _view_name(view)
    turn = number(yaw_range, "yaw_range", low=0.0, high=180.0)
    count = whole(steps, "steps", low=1, high=721)
    pixels = _check_size(size)
    concept = _concept_frames({"all": _mask_of(mask, "mask", origin)}, name)
    yaws: list[float] = np.linspace(-turn, turn, count).tolist() if count > 1 else [0.0]
    best: tuple[float, float, bool, float, list[float]] | None = None
    for yaw in sorted(yaws, key=abs):
        drawn = np.ascontiguousarray((_buffer(objs, name, yaw, pixels).tri >= 0)[::-1])
        ious, mirrored, scale, offset = _fit({"all": drawn}, concept, name)
        iou = ious["all"] or 0.0
        if best is None or iou > best[1]:
            best = (yaw, iou, mirrored, scale, offset)
    assert best is not None
    yaw, iou, mirrored, scale, offset = best
    # + 0.0 turns a -0.0 turn into 0.0.
    return {"yaw": round(yaw, 4) + 0.0, "scale": round(scale, 4), "offset": [round(v, 2) for v in offset],
            "iou": iou, "mirrored": mirrored}
