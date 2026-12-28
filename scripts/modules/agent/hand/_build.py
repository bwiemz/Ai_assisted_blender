# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""A mesh being put together: vertices, faces and UVs, before they are an object."""

from __future__ import annotations

__all__ = ("Build",)

import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]


class Build:
    """Vertices, faces and UVs being put together."""

    def __init__(self) -> None:
        self.verts: list[Floats] = []
        self.faces: list[list[int]] = []
        self.uvs: list[tuple[float, float]] = []
        self.count: int = 0
        #: How hair runs (see ``FLOW``), by the first of the vertices it is of.
        self.flow: dict[int, Floats] = {}

    def add(self, verts: Floats, flow: Floats | None = None) -> int:
        """Add vertices; the index of the first."""
        self.verts.append(np.asarray(verts, dtype=np.float64).reshape(-1, 3))
        first, self.count = self.count, self.count + len(self.verts[-1])
        if flow is not None:
            self.flow[first] = flow
        return first

    def face(self, corners: Sequence[int], uvs: Sequence[tuple[float, float]]) -> None:
        self.faces.append(list(corners))
        self.uvs.extend(uvs)

    def grid(self, index: Ints, box: tuple[float, float, float, float], *, across: Floats | None = None, along: Floats | None = None) -> None:
        """Quads over a table of vertices (rows x columns), their UVs filling a box (left, bottom, right, top)."""
        rows, columns = index.shape
        u = np.linspace(0.0, 1.0, columns) if across is None else across
        v = np.linspace(0.0, 1.0, rows) if along is None else along
        u, v = box[0] + u * (box[2] - box[0]), box[1] + v * (box[3] - box[1])
        for r in range(rows - 1):
            for c in range(columns - 1):
                corners = [index[r, c], index[r, c + 1], index[r + 1, c + 1], index[r + 1, c]]
                places = [(u[c], v[r]), (u[c + 1], v[r]), (u[c + 1], v[r + 1]), (u[c], v[r + 1])]
                kept = [k for k in range(4) if corners[k] != corners[k - 1]]
                if len({int(corners[k]) for k in kept}) >= 3:
                    self.face([int(corners[k]) for k in kept], [places[k] for k in kept])

    def fan(self, ring: Sequence[int], centre: int | None, box: tuple[float, float, float, float]) -> None:
        """Close a ring: one face, or triangles to a centre."""
        turn = np.linspace(0.0, 2.0 * math.pi, len(ring), endpoint=False)
        mid = (0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3]))
        spots = [(mid[0] + 0.5 * (box[2] - box[0]) * math.cos(a), mid[1] + 0.5 * (box[3] - box[1]) * math.sin(a)) for a in turn]
        if centre is None:
            self.face(list(ring), spots)
            return
        for k in range(len(ring)):
            self.face([ring[k - 1], ring[k], centre], [spots[k - 1], spots[k], mid])

    def points(self) -> Floats:
        return np.concatenate(self.verts) if self.verts else np.zeros((0, 3))
