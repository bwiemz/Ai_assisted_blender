# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Texturing: mesh maps baked from high to low poly (AO, thickness, curvature, position, normals,
height), bake groups (several low/high pairs into one texture set, as in Marmoset Toolbag, with
previews and cage views), layer stacks on materials, one-call multi-channel bakes to texture
files, and channel packing into engine texture sets (one object's, or a kit's); and, for work
done per texel, where each texel of a UV layout lies on the surface (``texel_samples``).
"""

from __future__ import annotations

from .bake import bake_channels
from .bake_groups import GROUP_MAPS, BakeGroup, bake_groups, cage_view, match_groups
from .layers import BLENDS, CHANNELS, PROCEDURALS, LayerStack, Mask
from .mesh_maps import MESH_MAPS, bake_mesh_maps, texel_samples
from .pack import (
    PRESETS,
    TEXTURE_SETS,
    convert_normal,
    export_kit,
    export_texture_set,
    pack,
)

__all__ = (
    "BLENDS",
    "CHANNELS",
    "GROUP_MAPS",
    "MESH_MAPS",
    "PRESETS",
    "PROCEDURALS",
    "TEXTURE_SETS",
    "BakeGroup",
    "LayerStack",
    "Mask",
    "bake_channels",
    "bake_groups",
    "bake_mesh_maps",
    "cage_view",
    "convert_normal",
    "export_kit",
    "export_texture_set",
    "match_groups",
    "pack",
    "texel_samples",
)
