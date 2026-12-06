# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Polish operators: bounded edits of one part of an asset (``agent.parts``), each aimed at a
defect a critique names (``agent.critique.DEFECTS``), for the refinement loop to try and keep
or roll back.

``apply(obj, op, part, **params)`` runs operator ``op`` from ``OPERATORS`` on ``part`` as one
transaction. Every parameter is bounded (``Operator.params``); the operator moves only the
part's own vertices, never those it shares with other parts, so no seam opens; and it is undone,
raising, when it fails or leaves the mesh with new non-manifold or inconsistently wound edges, or
with any face outside the part changed (``PolishFailed``).

The shape operators (``shape``): ``adjust_proportion_lattice``, ``part_translate``,
``part_rotate``, ``part_scale``, ``smooth_lumps``, ``sharpen_creases``, ``inflate``,
``relax_topology`` and ``symmetrize_part``. Lengths are fractions of the part's size ``s`` (the
largest side of its bounding box) unless a parameter's unit says otherwise.

Typical use::

    agent.polish.apply(hero, "smooth_lumps", "torso", iterations=6, strength=0.8)
    agent.polish.apply(crate, "sharpen_creases", "lid", angle=30.0)
    agent.polish.OPERATORS["part_scale"].params    # each parameter's bounds and default

``register`` adds an operator of one's own: a ``run(obj, region, params)`` that changes the
``Region``'s ``co`` and calls its ``write``.
"""

from __future__ import annotations

from . import shape
from ._core import (
    DOMAINS,
    OPERATORS,
    STRONGER,
    UNITS,
    Operator,
    Param,
    PolishFailed,
    Region,
    apply,
    register,
)

__all__ = (
    "DOMAINS",
    "OPERATORS",
    "STRONGER",
    "UNITS",
    "Operator",
    "Param",
    "PolishFailed",
    "Region",
    "apply",
    "register",
    "shape",
)
