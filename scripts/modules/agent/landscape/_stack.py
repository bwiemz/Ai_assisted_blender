# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
How a landscape's ground keeps its layers (``layering``): the height of each vertex without them, and how far
each layer moves it, as attributes of the terrain's own mesh, so they are saved, copied and undone with it.

The ground shown is worked out from those anew each time, never from what was shown before: with every layer
off, it is the ground there was, to the last bit. Where the mesh stands otherwise than that, someone sculpted it.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from ..terrain import Heightfield, _bilinear  # pyright: ignore[reportPrivateUsage]
from ._make import LANDSCAPE, on_grid, set_attribute
from ._own import LAYERS, kept_list
from .assemble import sculpted, shape_of
from .ground import COLOUR
from .seasons import WARMTH

__all__ = ("Stack", "follow", "looks_of", "read_floats")

F32 = npt.NDArray[np.float32]
Floats = npt.NDArray[np.float64]
Mask = npt.NDArray[np.bool_]

_HEIGHT = "agent_base"
#: The ground's colour and warmth without its layers, under these names.
_LOOKS = {COLOUR: "agent_base_colour", WARMTH: "agent_base_warmth"}


def _of(layer: Mapping[str, Any]) -> str:
    return f"agent_layer_{layer['id']}"


def read_floats(mesh: bpy.types.Mesh, name: str) -> F32 | None:
    """An attribute with a number or a colour for each vertex; None if there is no such."""
    attribute: Any = mesh.attributes.get(name)
    if attribute is None or attribute.domain != 'POINT' or attribute.data_type not in ('FLOAT', 'FLOAT_COLOR'):
        return None
    colour = attribute.data_type == 'FLOAT_COLOR'
    values = np.empty((len(mesh.vertices), 4) if colour else len(mesh.vertices), dtype=np.float32)
    attribute.data.foreach_get("color" if colour else "value", values.ravel())
    return values


def looks_of(mesh: bpy.types.Mesh, kept: bool = False) -> dict[str, F32]:
    """The colour and the warmth a ground's mesh shows, by attribute, or what it ``kept`` of them without its layers;
    without those that someone took away, or painted another way."""
    found: dict[str, F32] = {}
    for name, under in _LOOKS.items():
        values = read_floats(mesh, under) if kept else None
        values = read_floats(mesh, name) if values is None else values
        if values is not None and values.ndim == (2 if name == COLOUR else 1):
            found[name] = values
    return found


def follow(plants: Mapping[bpy.types.Object, Floats], hf: Heightfield, moved: F32) -> None:
    """Move plants up and down with the ground they stand on. ``moved``: how much higher each cell is."""
    for obj, points in plants.items():
        column, row = (points[:, k] / hf.cell_size + 0.5 * (n - 1) for k, n in enumerate((hf.width, hf.height)))
        up = _bilinear(moved, np.clip(column, 0.0, hf.width - 1.0), np.clip(row, 0.0, hf.height - 1.0))
        if not up.any():
            continue
        if cast(bpy.types.Mesh, obj.data).users > 1:
            obj.data = cast(bpy.types.Mesh, obj.data).copy()
        mesh = cast(bpy.types.Mesh, obj.data)
        co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        co[2::3] += up.astype(np.float32)
        mesh.vertices.foreach_set("co", co)
        mesh.update()


@dataclass
class Stack:
    """A ground's layers, read from its mesh: ``z`` is where each vertex stands now, ``base`` where it stands without
    them, ``deltas`` how far each layer moves it at its full strength, by the layer's id."""

    home: bpy.types.Collection
    terrain: bpy.types.Object
    layers: list[dict[str, Any]]
    z: F32
    base: F32
    deltas: dict[int, F32]

    @classmethod
    def read(cls, home: bpy.types.Collection, terrain: bpy.types.Object) -> Stack:
        mesh = cast(bpy.types.Mesh, terrain.data)
        co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        z = co[2::3].copy()
        layers = kept_list(home, LAYERS)
        base = read_floats(mesh, _HEIGHT) if layers else None
        found = {int(each["id"]): read_floats(mesh, _of(each)) for each in layers}
        return cls(home, terrain, layers, z, z.copy() if base is None else base,
                   {key: np.zeros(len(z), np.float32) if delta is None else delta for key, delta in found.items()})

    @classmethod
    def open(cls, home: bpy.types.Collection, terrain: bpy.types.Object) -> tuple[Stack, Floats, bool]:
        """
        The layers with what was sculpted since taken in; how far the plants have risen with them so far; and whether the
        ground under them is as it was built. In the file nothing changes yet.
        """
        stack = cls.read(home, terrain)
        stood = stack.rise()
        clean = not sculpted(home)
        if stack.by_hand().any():
            co = np.empty(3 * len(stack.z), dtype=np.float32)
            stack.mesh.vertices.foreach_get("co", co)
            co[2::3] = stack.shown()
            clean = shape_of(co) == home[LANDSCAPE].get("shape")
            clean = stack.take() is not None and clean
        return stack, stood, clean

    @property
    def mesh(self) -> bpy.types.Mesh:
        return cast(bpy.types.Mesh, self.terrain.data)

    def named(self, name: object) -> dict[str, Any]:
        """The layer of a name."""
        found = next((each for each in self.layers if each["name"] == name), None)
        if found is None:
            there = ", ".join(repr(each["name"]) for each in self.layers) or "none"
            raise ValueError(f"{self.home.name!r} has no layer {name!r} (it has {there})")
        return found

    def rise(self, without: Iterable[int] = ()) -> Floats:
        """How far the layers that are on move each vertex."""
        total = np.zeros(len(self.z), dtype=np.float64)
        for each in self.layers:
            if each["on"] and each["id"] not in without:
                total += float(each["strength"]) * self.deltas[each["id"]].astype(np.float64)
        return total

    def shown(self) -> F32:
        """Where each vertex stands with them."""
        return (self.base + self.rise()).astype(np.float32)

    def on_grid(self, values: npt.NDArray[Any], hf: Heightfield) -> F32:
        """A number of each vertex as a grid of the ground's cells."""
        return on_grid(self.mesh, hf.width, hf.height, hf.cell_size, values.astype(np.float32))

    def by_hand(self) -> Mask:
        """The vertices that stand elsewhere than the layers have them: sculpted since."""
        return self.z != self.shown()

    def active(self) -> dict[str, Any] | None:
        """The layer that what is sculpted goes to, if it is on."""
        return next((each for each in self.layers if each["active"] and each["on"] and abs(each["strength"]) > 1e-3), None)

    def take(self) -> dict[str, Any] | None:
        """Take in what was sculpted since: into the active layer, or the ground under them all. The layer it went to."""
        there = self.by_hand()
        if not there.any():
            return None
        step = self.z.astype(np.float64) - self.shown()
        into = self.active()
        if into is None:
            self.base[there] = (self.base + step)[there]
        else:
            delta = self.deltas[into["id"]]
            delta[there] = (delta + step / float(into["strength"]))[there]
        return into

    def rebase(self, z: F32) -> F32:
        """Put the ground under the layers where they have it at ``z``, wherever that is not where it was. Where the
        vertices stand then: at ``z``, to a rounding."""
        moved = z != self.z
        self.base[moved] = (z - self.rise())[moved]
        self.z = np.where(moved, self.shown(), z)
        return self.z

    def looks(self) -> dict[str, F32]:
        """The ground's colour and warmth without the layers."""
        return looks_of(self.mesh, kept=True)

    def write(self, looks: Mapping[str, F32]) -> None:
        """Keep it all in the file, but for what the mesh shows."""
        mesh = self.mesh
        kept = {_HEIGHT: self.base, **{_LOOKS[name]: values for name, values in looks.items()},
                **{_of(each): self.deltas[each["id"]] for each in self.layers}} if self.layers else {}
        for name in [a.name for a in mesh.attributes if a.name.startswith(("agent_base", "agent_layer_"))]:
            if name not in kept:
                mesh.attributes.remove(mesh.attributes[name])
        for name, values in kept.items():
            set_attribute(mesh, name, values)
        if self.layers:
            self.home[LAYERS] = json.dumps(self.layers)
        elif LAYERS in self.home:
            del self.home[LAYERS]
