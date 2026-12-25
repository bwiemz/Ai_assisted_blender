# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Game-engine export hub: pre-flight checks (scale, skeleton, influences, UVs, n-gons, naming,
texture sizes) with safe fixes, LOD chains, simple collision (convex decomposition, box, sphere,
capsule) and sockets, named and laid out as Unreal, Unity and Godot import them; engine exports
(FBX or glTF with the engine's units and axes, LOD and action files, texture sets, a manifest and
an Unreal import script) verified by reading the files back; MaterialX materials. ``hlod``
merges a cluster of objects into one baked proxy mesh, ``impostor`` draws octahedral impostor
atlases and their card, ``layout`` writes where a level's instances go, and ``sync`` keeps a whole
scene the same in an Unreal level, sending only what changed.
"""

from __future__ import annotations

from . import hlod, impostor, layout, sync
from .checks import MAX_INFLUENCES, TARGETS, UE_ROOT, Issue, check, fix
from .collision import COLLISION_KINDS, add_socket, make_collision
from .engines import EXPORT_SETTINGS, MANIFEST_FORMAT, export_asset, to_engine, verify
from .lod import lod_record, make_lods, triangle_count
from .materialx import TEXTURE_KEYS, export_materialx

__all__ = (
    "COLLISION_KINDS",
    "EXPORT_SETTINGS",
    "MANIFEST_FORMAT",
    "MAX_INFLUENCES",
    "TARGETS",
    "TEXTURE_KEYS",
    "UE_ROOT",
    "Issue",
    "add_socket",
    "check",
    "export_asset",
    "export_materialx",
    "fix",
    "hlod",
    "impostor",
    "layout",
    "lod_record",
    "make_collision",
    "make_lods",
    "sync",
    "to_engine",
    "triangle_count",
    "verify",
)
