# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Type stub for BlenderAgent's native ``_agent`` module (source/blender/python/agent).

Keep in step with the ``PyMethodDef`` tables there: add each new native function here when it
lands, with the same argument names and the same positional/keyword rules as its parser.
"""

from typing import Any

from bpy.types import Mesh

__version__: str


def mesh_health(
    mesh: Mesh,
    uv_map: str | None = None,
    texture_size: int = 0,
    self_intersections: bool = True,
    max_pairs: int = 1000,
) -> dict[str, Any]: ...
