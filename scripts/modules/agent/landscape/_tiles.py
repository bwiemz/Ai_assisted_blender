# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Which landscapes lie edge to edge: by where they are now, not by what anyone wrote down when they were made.

Two do when their grounds are of the same size and detail, neither turned nor scaled, at the same height and just
one land's breadth apart.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import bpy
import numpy as np
import numpy.typing as npt

from ._own import landscapes, terrain_of

__all__ = ("OPPOSITE", "SIDES", "Frame", "all_joined", "frame_of", "joined", "shared", "strip")

#: The sides of a land, and how many lands east and north of it the one on each is.
SIDES: Mapping[str, tuple[int, int]] = {"EAST": (1, 0), "WEST": (-1, 0), "NORTH": (0, 1), "SOUTH": (0, -1)}
OPPOSITE = {"EAST": "WEST", "WEST": "EAST", "NORTH": "SOUTH", "SOUTH": "NORTH"}


@dataclass(frozen=True)
class Frame:
    """Where a land is: its middle, how many vertices it has a side, and the metres between them."""

    place: tuple[float, float, float]
    width: int
    height: int
    cell: float

    @property
    def extent(self) -> tuple[float, float]:
        return (self.width - 1) * self.cell, (self.height - 1) * self.cell

    def step_to(self, other: Frame) -> tuple[int, int] | None:
        """How many lands east and north of this one another is; None if it does not fit in with it."""
        if (other.width, other.height) != (self.width, self.height) or abs(other.cell - self.cell) > 1e-5 * self.cell \
                or abs(other.place[2] - self.place[2]) > 0.01 * self.cell:
            return None
        found = [round((other.place[k] - self.place[k]) / self.extent[k]) for k in (0, 1)]
        if any(abs(other.place[k] - self.place[k] - found[k] * self.extent[k]) > 0.05 * self.cell for k in (0, 1)):
            return None
        return found[0], found[1]

    def beside(self, side: str) -> Frame:
        """The place of a land on one side of this one."""
        i, j = SIDES[side]
        x, y, z = self.place
        return Frame((x + i * self.extent[0], y + j * self.extent[1], z), self.width, self.height, self.cell)


def frame_of(home: bpy.types.Collection) -> Frame | None:
    """Where a landscape's ground is; None if it has none, or one that is turned or scaled."""
    terrain = terrain_of(home)
    record = None if terrain is None else terrain.get("agent_field")
    if terrain is None or record is None:
        return None
    matrix = np.array(terrain.matrix_world)
    if np.abs(matrix[:3, :3] - np.eye(3)).max() > 1e-5:
        return None
    x, y, z = (float(v) for v in matrix[:3, 3])
    return Frame((x, y, z), int(record["width"]), int(record["height"]), float(record["cell_size"]))


def joined(frame: Frame, without: bpy.types.Collection | None = None) -> dict[tuple[int, int], bpy.types.Collection]:
    """The landscapes of the scene that lie edge to edge with a land at a place, or with one of those: by how many lands
    east and north of it each is. ``without``: one that does not count, as the land is to take its place."""
    scene = bpy.context.scene
    there: dict[tuple[int, int], bpy.types.Collection] = {}
    for home in landscapes():
        other = frame_of(home)
        terrain = terrain_of(home)
        if home == without or other is None or terrain is None or scene not in terrain.users_scene:
            continue
        step = frame.step_to(other)
        if step is not None and step != (0, 0):
            _ = there.setdefault(step, home)
    found: dict[tuple[int, int], bpy.types.Collection] = {}
    edge = [(0, 0)]
    while edge:
        i, j = edge.pop()
        for di, dj in SIDES.values():
            at = (i + di, j + dj)
            if at in there and at not in found:
                found[at] = there[at]
                edge.append(at)
    return found


def all_joined(home: bpy.types.Collection) -> dict[tuple[int, int], bpy.types.Collection]:
    """A landscape, at (0, 0), and those that lie edge to edge with it or with one of those."""
    frame = frame_of(home)
    return {(0, 0): home} if frame is None else {(0, 0): home, **joined(frame, home)}


def strip(grid: npt.NDArray[Any], side: str) -> npt.NDArray[Any]:
    """A grid as seen from one of its sides, not a copy: the first axis goes in from that side, the second along it, east
    or north."""
    if side in ("EAST", "WEST"):
        return (grid if side == "WEST" else grid[:, ::-1]).swapaxes(0, 1)
    return grid if side == "SOUTH" else grid[::-1]


def shared(home: bpy.types.Collection, shape: tuple[int, int], cells: int = 2) -> npt.NDArray[np.bool_]:
    """The cells of a landscape along the edges that another lies at, as far in as another's slope there goes by them."""
    out = np.zeros(shape, dtype=np.bool_)
    there = all_joined(home)
    for side, at in SIDES.items():
        if at in there:
            strip(out, side)[:cells] = True
    return out
