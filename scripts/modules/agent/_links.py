# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Searches over items linked in pairs, such as a mesh's vertices by its edges: shortest paths and connected parts."""

from __future__ import annotations

__all__ = ("by_label", "components", "joined", "shortest")

from collections.abc import Sequence

import _agent
import numpy as np
import numpy.typing as npt

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Pairs = npt.NDArray[np.int64] | npt.NDArray[np.int32]
Bools = npt.NDArray[np.bool_]


def shortest(count: int, pairs: Pairs, lengths: Floats, sources: Ints | Sequence[int], *,
             allowed: Bools | None = None, goal: int = -1) -> tuple[Floats, Ints]:
    """
    Dijkstra from ``sources`` over the ``allowed`` ``pairs`` of ``count`` items: per item its
    distance (inf when none reaches it) and the pair leading to its parent (-1 for none). Ties go
    by item index, not the pairs' order (which can differ for the same mesh). ``goal``: stop once
    that item is reached (the items further away then have no final distance).
    """
    chosen = np.flatnonzero(allowed) if allowed is not None else None
    if chosen is not None:
        pairs, lengths = pairs[chosen], lengths[chosen]
    distances, parents = _agent.edge_paths(count, np.ascontiguousarray(pairs, dtype=np.int32),
                                           np.ascontiguousarray(lengths, dtype=np.float64),
                                           np.ascontiguousarray(sources, dtype=np.int32), goal=goal)
    parent = np.frombuffer(parents, dtype=np.int32).astype(np.int64)
    if chosen is not None:
        reached = parent >= 0
        parent[reached] = chosen[parent[reached]]
    return np.frombuffer(distances, dtype=np.float64), parent


def joined(count: int, pairs: Pairs) -> tuple[Ints, Bools]:
    """
    ``count`` items linked by ``pairs``, in their order: each item's label (the lowest item it is
    linked to), and which pairs joined two parts that nothing before them did.
    """
    labels, links = _agent.edge_components(count, np.ascontiguousarray(pairs, dtype=np.int32))
    return np.frombuffer(labels, dtype=np.int32).astype(np.int64), np.frombuffer(links, dtype=np.uint8) != 0


def components(count: int, pairs: Pairs) -> Ints:
    """Each of ``count`` items' label: the lowest item it is linked to through ``pairs``."""
    return joined(count, pairs)[0]


def by_label(labels: Ints, items: Ints | None = None) -> list[Ints]:
    """
    ``items`` (default: their indices) parted by their ``labels``, lowest label first, each part
    in the items' order.
    """
    if not len(labels):
        return []
    order = np.argsort(labels, kind="stable")
    ends = np.flatnonzero(np.diff(labels[order])) + 1
    return np.split(order if items is None else items[order], ends)
