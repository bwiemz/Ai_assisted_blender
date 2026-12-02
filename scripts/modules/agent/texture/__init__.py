# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Texturing: mesh maps baked from high to low poly (AO, thickness, curvature, position, normals,
height), layer stacks on materials, and one-call multi-channel bakes to texture files.
"""

from __future__ import annotations

from .bake import bake_channels
from .layers import BLENDS, CHANNELS, PROCEDURALS, LayerStack, Mask
from .mesh_maps import MESH_MAPS, bake_mesh_maps

__all__ = (
    "BLENDS",
    "CHANNELS",
    "MESH_MAPS",
    "PROCEDURALS",
    "LayerStack",
    "Mask",
    "bake_channels",
    "bake_mesh_maps",
)
