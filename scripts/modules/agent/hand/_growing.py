# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""What the steps of ``agent.hand.do`` that grow plants share: where they stand, a plant as arrays, its wood, and the object made of it."""

from __future__ import annotations

__all__ = ("FAR", "NEAR", "STOPS", "TALL", "UP", "Floats", "Grown", "Ints", "Spot", "dot", "four_colours", "planted", "stand", "sticks", "unit")

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import shown, whole
from ._coat import filled, let_through
from ._make import per_point
from ._paint import with_vertices
from ._picture import Paints
from ._work import GROWN, Work, check_colour, path_arg

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]

TALL = 12.0  # metres: a plant is worked out so high, and then made as high as it is to be
UP = np.array((0.0, 0.0, 1.0))
STOPS = np.array((0.0, 0.45, 0.8, 1.0))  # how light a leaf is where it has each of a plant's four colours
#: From how many pixels high on a plant is made in full, and from how many in half.
NEAR, FAR = 340.0, 110.0
_MOST = 60  # plants in one step


@dataclass(frozen=True)
class Spot:
    """Where a plant stands, how many metres high it is, and how finely it is made (2 near, 1, 0 far)."""

    place: Floats
    height: float
    detail: int


def stand(work: Work, at: object, tall: object, detail: object, name: object, on: str | None) -> list[Spot]:
    """What a step was told of its plants."""
    feet = path_arg(at, "at")[:, :2]
    if len(feet) > _MOST:
        raise ValueError(f"at: {len(feet)} are more than {_MOST} in one step: make a few, and 'scatter' those")
    if isinstance(tall, Sequence) and not isinstance(tall, str) and len(tall) != len(feet):
        raise ValueError(f"tall: one height for all, or one for each of the {len(feet)} points, not {len(tall)}")
    high = per_point(tall, "tall", len(feet), 300.0, low=4.0, high=8000.0)
    if isinstance(detail, str) and detail.upper() != "AUTO" or isinstance(detail, bool):
        raise ValueError(f"detail must be AUTO, 0 (far), 1 or 2 (near), not {shown(detail)}")
    if not isinstance(name, str) or not name:
        raise TypeError(f"name must be a name, not {shown(name)}")
    host = None if on is None else work.named(on)
    places, _normals = work.places(feet, host)
    lost = np.flatnonzero(~np.isfinite(places).all(axis=1))
    if len(lost):
        # Beside the picture's edge the ground goes on, and what stands there reaches in.
        places[lost] = work.beyond(feet[lost], host)
        lost = np.flatnonzero(~np.isfinite(places).all(axis=1))
    if len(lost):
        spot, view = feet[lost[0]], work.view
        beside = "" if 0 <= spot[0] < view.width and 0 <= spot[1] < view.height else f", which is outside the picture of {view.width} x {view.height},"
        raise ValueError(f"at: there is nothing at [{spot[0]:g}, {spot[1]:g}]{beside} to stand on" + ("" if host is None else f" of {host.name!r}"))
    depths = work.view.project(places)[1]
    return [Spot(place, float(high[k]) * work.view.pixel_size(float(depths[k])),
                 whole(detail, "detail", low=0, high=2) if not isinstance(detail, str) else 2 if high[k] >= NEAR else 1 if high[k] >= FAR else 0)
            for k, place in enumerate(places)]


def four_colours(value: object, named: Mapping[str, tuple[str, str, str, str]] | None = None) -> Floats:
    """The colours from the dark within to the light tips, as given or by the name of a set."""
    if isinstance(value, str) and named is not None:
        found = named.get(value.upper())
        if found is None:
            raise ValueError(f"colours must be four, from the dark within to the light tips, or one of {', '.join(named)}, not {shown(value)}")
        value = found
    given = list(cast(Any, value)) if isinstance(value, (list, tuple)) else []
    if len(given) != len(STOPS):
        raise ValueError(f"colours must be four, from the dark within to the light tips, not {shown(value)}")
    return np.array([check_colour(entry, "colours") for entry in given])


@dataclass(eq=False)
class Grown:
    """A tree as arrays: faces are given by their corners, one after the other."""

    places: list[Floats] = field(default_factory=list[Floats])
    corners: list[Ints] = field(default_factory=list[Ints])
    sizes: list[Ints] = field(default_factory=list[Ints])
    #: How light each vertex is along the tree's colours; below 0 it is wood, as deep in its furrows as it is below that.
    light: list[Floats] = field(default_factory=list[Floats])
    #: What the colour is multiplied by.
    shade: list[Floats] = field(default_factory=list[Floats])
    normals: list[Floats] = field(default_factory=list[Floats])
    through: list[Floats] = field(default_factory=list[Floats])
    #: Colours of their own, for plants whose colours are not of one set.
    own: list[Floats] = field(default_factory=list[Floats])
    count: int = 0

    def put(self, places: Floats, faces: Ints, light: Floats | float, shade: Floats | float, normals: Floats, through: Floats | float) -> None:
        flat = places.reshape(-1, 3)
        self.places.append(flat)
        self.corners.append((faces + self.count).ravel())
        self.sizes.append(np.full(faces.size // faces.shape[-1], faces.shape[-1]))
        self.light.append(np.broadcast_to(light, places.shape[:-1]).ravel())
        self.shade.append(np.broadcast_to(shade, places.shape[:-1]).ravel())
        self.normals.append(normals.reshape(-1, 3))
        self.through.append(np.broadcast_to(through, places.shape[:-1]).ravel())
        self.count += len(flat)


def unit(ways: Floats) -> Floats:
    return ways / np.maximum(np.linalg.norm(ways, axis=-1, keepdims=True), 1e-9)


def dot(a: Floats, b: Floats) -> Floats:
    return np.einsum("...k,...k->...", a, b)


def sticks(tree: Grown, start: Floats, end: Floats, thick: Floats, sag: float, steps: int, *, thin: float = 0.85) -> None:
    """Three-sided wood that thins and sags towards its end."""
    way = unit(end - start)
    one = unit(np.cross(way, UP) + 1e-6)
    two, long = np.cross(one, way), np.linalg.norm(end - start, axis=1)
    along = np.linspace(0.0, 1.0, steps + 1)[None, :, None, None]
    round_ = np.radians((0.0, 120.0, 240.0))
    off = one[:, None] * np.cos(round_)[None, :, None] + two[:, None] * np.sin(round_)[None, :, None]
    line = start[:, None, None] + (end - start)[:, None, None] * along - UP * sag * long[:, None, None, None] * along ** 2
    places = line + off[:, None] * thick[:, None, None, None] * (1.0 - thin * along)
    table = np.array([[3 * i + a, 3 * i + (a + 1) % 3, 3 * i + 3 + (a + 1) % 3, 3 * i + 3 + a] for i in range(steps) for a in range(3)])
    faces = (np.arange(len(start)) * 3 * (steps + 1))[:, None, None] + table
    tree.put(places, faces, np.array(-0.3), 1.0, np.broadcast_to(off[:, None], places.shape), 0.0)


def planted(work: Work, name: str, tree: Grown, scale: float, place: Floats, ramp: Floats | None, wood: Floats) -> bpy.types.Object:
    """The object of a plant; ``ramp``: its four colours, or None where it has its own."""
    points, sizes, light = np.concatenate(tree.places) * scale, np.concatenate(tree.sizes), np.concatenate(tree.light)
    starts = np.cumsum(sizes) - sizes
    mesh = filled(name, points, np.concatenate(tree.corners), starts, np.ones(len(sizes), dtype=np.bool_), np.zeros(len(sizes), dtype=np.int64))
    mesh.normals_split_custom_set_from_vertices(cast(Any, np.concatenate(tree.normals).astype(np.float32)))
    let_through(mesh, np.concatenate(tree.through) * scale)
    cast(Any, mesh)[GROWN] = 1
    obj = bpy.data.objects.new(name, mesh)
    obj.location = place.tolist()
    collection = bpy.context.collection
    assert collection is not None
    collection.objects.link(obj)
    bpy.context.view_layer.update()
    _ = work.made(obj)
    if ramp is None:
        colours = np.concatenate(tree.own)
    else:
        colours = np.column_stack([np.interp(light, STOPS, ramp[:, k]) for k in range(3)]) * np.concatenate(tree.shade)[:, None]
        colours = np.where((light < 0.0)[:, None], wood * (1.0 + np.minimum(light, 0.0)[:, None] * np.array((0.9, 0.9, 0.75))), colours)
    named = with_vertices(work, obj, [Paints(colour=colours.mean(axis=0))])
    values = np.ones((len(points), 4), dtype=np.float32)
    values[:, :3] = np.clip(colours, 0.0, 1.0)
    cast(Any, mesh.color_attributes[named]).data.foreach_set("color_srgb", values.ravel())
    return obj
