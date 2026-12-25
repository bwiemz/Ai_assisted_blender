# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportPrivateUsage=false
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""A landscape as a rock formation finds it: the ground it comes out of, what is taken, and the plants in its way."""

from __future__ import annotations

import math
from typing import cast, final

import bpy
import numpy as np
import numpy.typing as npt

from ..landscape._make import all_or_nothing
from ..landscape._own import landscapes, terrain_of
from ..landscape._there import (
    ROOTED,
    _away,
    _covered,
    _Land,
    footing,
    read_floats,
    read_land,
    standing,
)
from ..landscape.ground import COLOUR
from ..landscape.plants import KINDS as PLANTS
from ..landscape.plants import RECORD as PLANTED
from ..landscape.plants import replant
from ..landscape.regions import _swap, locks
from ..landscape.seasons import WARMTH
from ..terrain import _bilinear
from ._rock import Floats
from .build import STANDING, Under

__all__ = ("Mask", "Site", "clear", "ground_of", "in_the_way")

Mask = npt.NDArray[np.bool_]


@final
class Site:
    """A landscape, and what of it is taken."""

    def __init__(self, home: bpy.types.Collection) -> None:
        self.home = home
        #: The plants to take away, by their object.
        self.gone: dict[bpy.types.Object, Mask] = {}
        bpy.context.view_layer.update()
        self.land: _Land = read_land(home)
        self.hf = self.land.hf
        self.side = min(self.hf.extent)
        mesh = cast(bpy.types.Mesh, self.land.terrain.data)
        colour, warmth = read_floats(mesh, COLOUR), read_floats(mesh, WARMTH)
        at = np.empty(3 * len(mesh.vertices), dtype=np.float32)
        mesh.vertices.foreach_get("co", at)
        shape = self.hf.data.shape
        row, column = self.land.cells(at.reshape(-1, 3).astype(np.float64))
        self.colour = np.full((*shape, 4), (0.12, 0.13, 0.06, 0.0), dtype=np.float32)
        self.warmth = np.full(shape, 10.0, dtype=np.float32)
        if colour is not None:
            self.colour[row, column] = colour
        if warmth is not None:
            self.warmth[row, column] = warmth
        bare = self.colour[..., 3] > 0.6
        self.rock: tuple[float, float, float] | None = None
        if int(bare.sum()) > 30:
            red, green, blue = (float(v) for v in np.median(self.colour[bare][:, :3], axis=0))
            self.rock = red, green, blue
        # Built on, or locked, or taken by something else; and what is too wet to build on.
        land = self.land
        self.taken: Mask = standing(land, [], 0).clear | land.shared
        for points in land.bridges.values():
            self.taken |= land.over(points, 2.0 * self.hf.cell_size)
        held = [shape for area in locks(home) for shape in area["shapes"]]
        if held:
            self.taken |= _covered(held, self.hf)
        for name, x, y in land.others:
            obj = bpy.data.objects.get(name)
            if obj is not None and obj.type == 'MESH' and obj.get(ROOTED) != land.terrain:
                self.taken |= land.over(np.array([[x, y, 0.0]]), 0.6 * max(obj.dimensions[:2]))
        self.wet: Mask = land.waters.kind > 0
        # Falls, the mouths of caves and the like hold the ground too: what is held but not by water.
        self.taken |= land.held & (_away(self.wet, 5) >= 4.0)

    def cells(self, x: Floats, y: Floats) -> tuple[Floats, Floats]:
        """Places as fractional columns and rows."""
        hf = self.hf
        return (np.clip(x / hf.cell_size + 0.5 * (hf.width - 1), 0.0, hf.width - 1.001),
                np.clip(y / hf.cell_size + 0.5 * (hf.height - 1), 0.0, hf.height - 1.001))

    def under(self, x: float, y: float, z: float, heading: float) -> Under:
        """The ground about a place, seen from a formation standing there turned by ``heading`` radians."""
        cosine, sine = math.cos(heading), math.sin(heading)

        def there(places: Floats) -> tuple[Floats, Floats]:
            return self.cells(x + places[:, 0] * cosine - places[:, 1] * sine, y + places[:, 0] * sine + places[:, 1] * cosine)

        def height(places: Floats) -> Floats:
            return _bilinear(self.hf.data, *there(places)).astype(np.float64) - z

        def colour(places: Floats) -> Floats:
            column, row = there(places)
            return np.stack([_bilinear(self.colour[..., k], column, row) for k in range(3)], axis=1).astype(np.float64)

        column, row = self.cells(np.array([x]), np.array([y]))
        return Under(height, colour, float(self.warmth[int(row[0]), int(column[0])]), self.rock)


def ground_of(obj: bpy.types.Object | None) -> Under | None:
    """The ground a formation comes out of: the one it is being made in now, or that of the landscape ``obj`` stands in."""
    now = STANDING.get()
    terrain = None if obj is None else obj.get(ROOTED)
    if now is not None or obj is None or not isinstance(terrain, bpy.types.Object):
        return now
    home = next((c for c in landscapes() if terrain_of(c) == terrain), None)
    if home is None:  # taken out of its landscape
        return None
    site = Site(home)
    frame = terrain.matrix_world.inverted() @ obj.matrix_world
    x, y, z = frame.translation
    return site.under(x, y, z, frame.to_euler().z)


def in_the_way(site: Site, obj: bpy.types.Object) -> int:
    """Note the cells a formation stands on, and which plants of the landscape are in its way: those on them, and trees whose
    crowns would be in the rock. How many more these are than were noted."""
    land, cell = site.land, site.hf.cell_size
    mine = footing(land, obj)
    site.taken |= mine
    more = 0
    for each, points in land.plants.items():
        crown = 0.3 * min(PLANTS[each[PLANTED]["kind"]].tall, 12.0)
        near = _away(mine, math.ceil(crown / cell) + 1) * cell < crown if crown > cell else mine
        gone = near[land.cells(points)] & ~site.gone.get(each, np.zeros(len(points), dtype=np.bool_))
        if gone.any():
            site.gone[each] = site.gone[each] | gone if each in site.gone else gone
            more += int(gone.sum())
    return more


def clear(site: Site) -> None:
    """Take the plants away that were noted: all their new meshes are made before the first is given one."""
    with all_or_nothing():
        meshes = {each: replant(each, mask) for each, mask in site.gone.items()}
    for each, mesh in meshes.items():
        _swap(each, mesh)
    site.gone.clear()
