# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Game-engine export hub: pre-flight checks (scale, skeleton, influences, UVs, n-gons, naming,
texture sizes) with safe fixes, LOD chains, simple collision (convex decomposition, box, sphere,
capsule) and sockets, named and laid out as Unreal, Unity and Godot import them.
"""

from __future__ import annotations

from .checks import MAX_INFLUENCES, TARGETS, Issue, check, fix
from .collision import COLLISION_KINDS, add_socket, make_collision
from .lod import lod_record, make_lods, triangle_count

__all__ = (
    "COLLISION_KINDS",
    "MAX_INFLUENCES",
    "TARGETS",
    "Issue",
    "add_socket",
    "check",
    "fix",
    "lod_record",
    "make_collision",
    "make_lods",
    "triangle_count",
)
