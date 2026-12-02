# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Texturing: mesh maps baked from high to low poly (AO, thickness, curvature, position, normals,
height), layer stacks on materials, one-call multi-channel bakes to texture files, and channel
packing into engine texture sets (one object's, or a kit's).
"""

from __future__ import annotations

from .bake import bake_channels
from .layers import BLENDS, CHANNELS, PROCEDURALS, LayerStack, Mask
from .mesh_maps import MESH_MAPS, bake_mesh_maps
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
    "MESH_MAPS",
    "PRESETS",
    "PROCEDURALS",
    "TEXTURE_SETS",
    "LayerStack",
    "Mask",
    "bake_channels",
    "bake_mesh_maps",
    "convert_normal",
    "export_kit",
    "export_texture_set",
    "pack",
)
