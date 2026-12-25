# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The operators that rebuild a part from its smooth sides (``_sides``), registered in
``agent.polish.OPERATORS`` on import. Each moves only the vertices that the part's own faces use.

- ``refit_sides`` puts every vertex back on the smooth surface of its side, and those between two
  sides onto their crease: lumps go, while edges, corners and designed roundness stay (a smoothing
  filter rounds the edges off as it takes the lumps, and bulges flat faces towards them);
- ``recut_edges`` finds the crease that a rounded, melted edge had: it extends the sound middle of
  the sides either way until they meet, moves the rounded band between them onto that and marks
  it sharp, so a smooth-shaded part shows it.

Neither can bring back a shape that is gone: a low-poly part whose few vertices all moved shows
nowhere what its sides were, and is better generated again.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import bpy
import numpy as np

from ._core import Operator, Param, Region, register
from ._sides import Patches, Shape, basins, bending, divide, filtered, settle, split
from .surface import _bools, _set_bools  # pyright: ignore[reportPrivateUsage]

__all__ = ()

#: How far a vertex may move at most, as a fraction of the part's size.
_LIMIT = 0.03
#: A side whose sound faces are less than this share of the part's area is its neighbours'.
_LEAST = 0.0005
#: ``recut_edges``'s patches: their radius over the part's size, and how far they turn (degrees).
_RECUT_RADIUS, _RECUT_TURN = 0.08, 20.0


def _shape(region: Region, op: str) -> Shape:
    shape = Shape.of(region.co, region.face_sizes, region.corner_verts, region.corner_edges, region.in_part)
    if not len(shape.joins) or shape.size <= 0.0:
        raise ValueError(f"{op}: part {region.part!r} has no two faces that meet at an edge")
    return shape


def _refit_sides(_obj: bpy.types.Object, region: Region, params: Mapping[str, Any]) -> None:
    shape = _shape(region, "refit_sides")
    crease = float(params["crease"])
    side = split(shape, filtered(shape, spread=10.0), crease)
    every = np.ones(len(shape.faces), dtype=np.bool_)
    patches = Patches(shape, side, every, radius=float(params["reach"]) * shape.size, turn=crease)
    settled = settle(shape, side, patches, region.movable, limit=_LIMIT * shape.size)
    region.co += float(params["strength"]) * (settled - region.co)
    region.write()


def _recut_edges(obj: bpy.types.Object, region: Region, params: Mapping[str, Any]) -> None:
    shape = _shape(region, "recut_edges")
    side, core = basins(shape, bending(shape, int(params["evened"])), crease=float(params["crease"]),
                        flat=float(params["flat"]), least=_LEAST)
    if not core.any() or len(np.unique(side[core])) < 2:
        raise ValueError(f"recut_edges: part {region.part!r} shows no two sides to extend to an edge (its faces bend "
                         f"everywhere, or nowhere by {params['crease']:g} degrees)")
    patches = Patches(shape, side, core, radius=_RECUT_RADIUS * shape.size, turn=_RECUT_TURN)
    side = divide(shape, side, patches, core)
    band = np.zeros(len(region.co), dtype=np.bool_)
    band[shape.corner_verts[~core[shape.corner_faces]]] = True
    region.co = settle(shape, side, patches, region.movable & band, limit=float(params["depth"]) * shape.size,
                       facing=False)
    region.write()
    shape.move(region.co)
    edge, first, second = shape.joins.T
    cut = (side[first] != side[second]) & (shape.bends() > float(params["crease"]))
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    sharp = _bools(mesh, "sharp_edge", 'EDGE', len(mesh.edges))
    sharp[edge[cut]] = True
    _set_bools(mesh, "sharp_edge", 'EDGE', sharp)


register(Operator("refit_sides", ("lumpy",), (
    Param("crease", 5.0, 45.0, 25.0, "deg", stronger="none"),
    Param("reach", 0.03, 0.25, 0.1, "size", stronger="none"),
    Param("strength", 0.0, 1.0, 1.0, "factor", stronger="none"),
), "GEOMETRY", _refit_sides))
register(Operator("recut_edges", ("melted_edges",), (
    Param("flat", 0.5, 10.0, 2.0, "deg", stronger="none"),
    Param("evened", 0, 4, 2, "count", stronger="none"),
    Param("crease", 10.0, 45.0, 30.0, "deg", stronger="none"),
    Param("depth", 0.005, 0.08, 0.06, "size", stronger="none"),
), "GEOMETRY", _recut_edges))
