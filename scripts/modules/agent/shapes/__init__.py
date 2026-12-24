# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Shape builders: lofts, sweeps, lathes and tubes, and arches, roofs, stairs and railings, made as
clean quad meshes with UVs laid as they are built (metres times ``uv_scale``), seams and sharp
edges marked; each object remembers its arguments, so ``rebuild`` makes it again with some
changed.
"""

from __future__ import annotations

from .architecture import ARCHES, ROOFS, STAIRS, arch, railing, roof, stairs
from .core import CAPS, REGISTRY, lathe, loft, rebuild, sweep, tube

#: The builders ``rebuild`` can run again, by name.
BUILDERS: tuple[str, ...] = tuple(REGISTRY)

__all__ = (
    "ARCHES",
    "BUILDERS",
    "CAPS",
    "ROOFS",
    "STAIRS",
    "arch",
    "lathe",
    "loft",
    "railing",
    "rebuild",
    "roof",
    "stairs",
    "sweep",
    "tube",
)
