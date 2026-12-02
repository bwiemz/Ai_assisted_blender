# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Foliage, as in SpeedTree: trees and plants grown from rules (levels of branches, phyllotaxis,
tropisms, crown envelopes, pipe-model radii), built into game meshes (bark at a uniform texel
density, junctions projected onto the parent's bark, leaf cards in an atlas with crown normals,
grass ribbons).
"""

from __future__ import annotations

from .growth import (
    CROWN_SHAPES,
    LEAF_KINDS,
    SPECIES,
    Branch,
    Leaves,
    Level,
    Skeleton,
    Species,
    grow,
)
from .mesh import LEAF_GROUP, build_tree

__all__ = (
    "CROWN_SHAPES",
    "LEAF_GROUP",
    "LEAF_KINDS",
    "SPECIES",
    "Branch",
    "Leaves",
    "Level",
    "Skeleton",
    "Species",
    "build_tree",
    "grow",
)
