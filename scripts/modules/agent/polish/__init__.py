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
``relax_topology`` and ``symmetrize_part``. The side operators (``sides``): ``refit_sides`` and
``recut_edges``, which rebuild a part from the smooth sides it is made of. The surface and topology operators (``surface``):
``bevel_hard_edges``, ``transfer_normal_cage``, ``recalc_weighted_normals``, ``fix_normals``,
``weld_seams``, ``fill_holes``, ``place_seams``, ``bake_masks`` and ``clean_part_topology``.
The material operators (``material``): ``edge_wear``, ``shadow_tint_from_ao``,
``roughness_breakup`` and ``top_down_gradient``, which write strengths on the part's corners
(``MASK_ATTRIBUTE``, ``GRADIENT_ATTRIBUTE``) that a toon or Principled material, and an engine's
toon material instance, shade with; each records its parameters in ``RECORD_KEY``. Lengths are fractions of the part's size ``s`` (the largest side of its bounding box) unless a
parameter's unit says otherwise.

Typical use::

    agent.polish.apply(hero, "smooth_lumps", "torso", iterations=6, strength=0.8)
    agent.polish.apply(crate, "refit_sides", "lid")
    agent.polish.apply(crate, "sharpen_creases", "lid", angle=30.0)
    agent.polish.apply(crate, "clean_part_topology", "lid", distance=1e-4)
    agent.polish.apply(crate, "edge_wear", "lid", amount=0.4, width=0.2)
    agent.polish.OPERATORS["part_scale"].params    # each parameter's bounds and default

``router`` maps a critique's defect to the operators to try and their parameters
(``router.route``). ``register`` adds an operator of one's own: a ``run(obj, region, params)`` that changes the
``Region``'s ``co`` and calls its ``write``.
"""

from __future__ import annotations

from . import material, router, shape, sides, surface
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
from .material import GRADIENT_ATTRIBUTE, MASK_ATTRIBUTE, RECORD_KEY

__all__ = (
    "DOMAINS",
    "GRADIENT_ATTRIBUTE",
    "MASK_ATTRIBUTE",
    "OPERATORS",
    "RECORD_KEY",
    "STRONGER",
    "UNITS",
    "Operator",
    "Param",
    "PolishFailed",
    "Region",
    "apply",
    "material",
    "register",
    "router",
    "shape",
    "sides",
    "surface",
)
