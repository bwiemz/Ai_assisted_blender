# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Texturing: mesh maps baked from high to low poly (AO, thickness, curvature, position, normals,
height).
"""

from __future__ import annotations

from .mesh_maps import MESH_MAPS, bake_mesh_maps

__all__ = (
    "MESH_MAPS",
    "bake_mesh_maps",
)
