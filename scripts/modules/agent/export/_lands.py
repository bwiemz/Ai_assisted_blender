# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
A landscape's ground as an Unreal landscape: a heightmap, a picture of its colours, and the frame (size, scale and
place) the landscape is made in. The frame stays as it is while the heights change within it, so Unreal can take new
heights into the landscape it has and keep what was sculpted on it there.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from ._gathered import Land

__all__ = ("COLOURS", "HEIGHTS", "colours_of", "span", "write_land")

HEIGHTS = "heightmap.png"
COLOURS = "colour.png"
#: The most vertices a side: ``LandscapeEditorSubsystem`` makes at most 16 components a side in a partitioned level.
_MOST = 2017
#: (sections a side per component, quads a side per section) for the sizes up to ``_MOST``, as
#: ``tools/agent/unreal/world.py`` takes them.
_LAYOUTS = ((1, 63), (2, 63))
_MOST_COMPONENTS = 16
#: The attribute the ground's colour is in (``agent.landscape.ground``).
_COLOUR = "ground_colour"
#: Room left over the heights and under them, as a share of their range, for them to change in.
_ROOM = 0.25


def span(low: float, high: float, before: Sequence[float] | None) -> tuple[float, float]:
    """
    The heights (m) the heightmap's lowest and highest level stand for: ``before``'s while they hold ``low`` to
    ``high`` and are not four times as much, else some with room to spare, on whole metres.
    """
    relief = max(high - low, 1.0)
    if before is not None and before[0] <= low and before[1] >= high and before[1] - before[0] <= 4.0 * relief:
        return float(before[0]), float(before[1])
    return float(math.floor(low - _ROOM * relief)), float(math.ceil(high + _ROOM * relief))


def _components(width: int, height: int) -> tuple[int, int, list[int]]:
    """The sections, quads a section and components a side of a landscape of so many vertices."""
    for sections, quads in _LAYOUTS:
        across = sections * quads
        if (width - 1) % across == 0 and (height - 1) % across == 0:
            count = [(width - 1) // across, (height - 1) // across]
            if max(count) <= _MOST_COMPONENTS:
                return sections, quads, count
    raise ValueError(f"no landscape of {width} x {height} vertices")


def _colours(terrain: bpy.types.Object, size: tuple[int, int]) -> npt.NDArray[np.float32] | None:
    """The ground's colours as display values, south row first; None if it has none."""
    from ..ingest._colors import to_display  # ``agent.ingest`` imports this package
    from ..landscape._make import on_grid  # loaded when there is a landscape to read
    from ..terrain import _resample  # pyright: ignore[reportPrivateUsage]

    mesh = cast(bpy.types.Mesh, terrain.data)
    held: Any = mesh.attributes.get(_COLOUR)
    if held is None or held.domain != 'POINT' or held.data_type not in ('FLOAT_COLOR', 'BYTE_COLOR'):
        return None
    values = np.empty(4 * len(mesh.vertices), dtype=np.float32)
    held.data.foreach_get("color", values)
    field = terrain["agent_field"]
    grid = on_grid(mesh, int(field["width"]), int(field["height"]), float(field["cell_size"]), values.reshape(-1, 4))
    planes = [_resample(grid[:, :, channel].astype(np.float32), *size) for channel in range(3)]
    return np.clip(to_display(np.stack(planes, axis=2)), 0.0, 1.0).astype(np.float32)


def colours_of(terrain: bpy.types.Object, most: int) -> npt.NDArray[np.float32] | None:
    """The ground's colours as a picture of display values, south row first and at most ``most`` wide or high, that is
    laid once over all of the landscape; None if it has none."""
    field = terrain["agent_field"]
    return _colours(terrain, (min(int(field["width"]), most), min(int(field["height"]), most)))


def write_land(land: Land, folder: Path, before: Mapping[str, Any] | None) -> dict[str, Any]:
    """
    ``land``'s files into ``folder``; ``before``: what this returned for it last time.

    :return: ``frame`` (``centre`` and ``scale`` in Unreal's axes and centimetres, ``resolution``, ``components``,
        ``sections``, ``quads``), ``span`` (m), ``size`` (cm) and ``colours_written`` (whether there are any).
    """
    from ..landscape import read  # loaded when there is a landscape to read
    from ..terrain import (  # it imports this package
        UE_LANDSCAPE_SIZES,
        export_heightmap,
    )
    from ..texture._png import write_png

    heights = read(land.terrain)
    was: Any = None if before is None else before.get("span")
    room = span(float(heights.data.min()), float(heights.data.max()), was)
    most = max(each for each in UE_LANDSCAPE_SIZES if each <= _MOST)
    made = export_heightmap(heights, folder / HEIGHTS, engine="UE5", span=room,
                            resample_to=(min(heights.width, most), min(heights.height, most)))
    width, height = int(made["width"]), int(made["height"])
    sections, quads, components = _components(width, height)
    colours = _colours(land.terrain, (width, height))
    if colours is not None:
        _ = write_png(folder / COLOURS, colours, bit_depth=8)
    x, y, z = land.place
    settings: Any = made["ue"]
    return {
        "frame": {"centre": [round(x * 100.0, 2), round(-y * 100.0, 2),
                             round(float(settings["location"][2]) + z * 100.0, 4)],
                  "scale": [round(float(each), 6) for each in settings["scale"]], "resolution": [width, height],
                  "components": components, "sections": sections, "quads": quads},
        "span": list(room), "size": [100.0 * float(each) for each in made["extent_m"]],
        "colours_written": colours is not None,
    }
