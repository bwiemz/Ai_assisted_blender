# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The small forms of hewn stone: chips a hand to a stride wide, each a plane of its own, that a mesh of a cliff is too coarse
to hold. They turn a surface's normals, so the light breaks on them, and are left out where one would be smaller than a pixel.
"""

from __future__ import annotations

__all__ = ("chipped",)

import numpy as np
import numpy.typing as npt

from ._paint import in_pieces, noise_at

Floats = npt.NDArray[np.float64]

#: The sizes of chips, as shares of a rock's blocks, and how steep their sides are.
_CHIPS = ((0.5, 0.42), (0.2, 0.42), (0.08, 0.34), (0.03, 0.22))
#: And how steep each size is on a wall that is one mass: its broad planes are to be seen, and no mosaic over them.
_CALM = (0.3, 0.35, 0.25, 0.5)


def facets(places: Floats, heights: npt.NDArray[np.float32]) -> tuple[Floats, Floats]:
    """A height, which way it grows and how fast, that is given at the corners of a grid 1 wide and runs in planes between them: every cube
    of it is cut into six tetrahedra, so all of it hangs together, in facets that meet in creases."""
    first = np.floor(places).astype(np.int64)
    order = np.argsort(first - places, axis=1)  # the longest way first
    lines = np.arange(len(places))
    prime = np.array((73856093, 19349663, 83492791), dtype=np.int64)
    of = first * prime
    many = len(heights) - 1

    def at(corner: npt.NDArray[np.int64]) -> npt.NDArray[np.float32]:
        return heights[(corner[:, 0] ^ corner[:, 1] ^ corner[:, 2]) & many]

    out = np.empty((len(places), 3))
    here = low = at(of)
    for k in range(3):
        axis = order[:, k]
        of[lines, axis] = (first[lines, axis] + 1) * prime[axis]
        there = at(of)
        out[lines, axis] = there - here
        here = there
    return low + np.einsum("nk,nk->n", places - first, out), out


def chipped(places: Floats, normals: Floats, slab: float, pixel: Floats, calm: bool = False) -> Floats:
    """The normals of stone at places, turned the way its chips lie. ``slab`` is how large its blocks are and ``pixel`` how wide one
    pixel is at each place, all in metres; ``calm`` stone has much less of the larger ones."""
    out = normals.copy()
    dice = np.random.default_rng(211)
    heights = (np.maximum(dice.random((len(_CHIPS), 4096)) - 0.35, 0.0) / 0.65).astype(np.float32)
    turns = [np.linalg.qr(dice.normal(size=(3, 3)))[0] for _ in _CHIPS]

    def turn(piece: slice) -> None:
        here, own = places[piece], normals[piece]
        slope = np.zeros_like(own)
        # Whole stretches of a face stay plain, others are broken all over.
        worked = np.clip(3.0 * noise_at(here / (0.8 * slab), 91) - 0.8, 0.25, 1.0)
        for k, (share, steep) in enumerate(_CHIPS):
            size = share * slab
            seen = np.clip((size / pixel[piece] - 2.0) / 4.0, 0.0, 1.0)
            some = np.flatnonzero(seen > 0.0)
            if not len(some):
                continue
            spots = here[some]
            bent = np.stack([noise_at(spots / (0.9 * size), 101 + 7 * k + j) - 0.5 for j in range(3)], axis=1)
            grows = facets((spots + 0.8 * size * bent) @ turns[k].T / size, heights[k])[1] @ turns[k]
            slope[some] += (steep * (_CALM[k] if calm else 1.0) * seen[some] * worked[some])[:, None] * grows
        slope -= np.einsum("nk,nk->n", slope, own)[:, None] * own
        faced = own - slope
        out[piece] = faced / np.linalg.norm(faced, axis=1)[:, None]

    _ = in_pieces(len(places), turn)
    return out
