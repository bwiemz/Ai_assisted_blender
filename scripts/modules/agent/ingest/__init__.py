# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Meshes from image-to-3D services (Meshy, Tripo and the like) made ready to use: imported as one
object, cleaned (merged seams, loose and degenerate geometry, duplicated and z-fighting faces,
holes, flipped faces), stood upright at a known height facing -Y, mirrored to symmetry, split
into parts by colour, their colour baked onto a retopology, and painted-in lighting taken out.
"""

from __future__ import annotations

from .parts import FEATURES, segment, separate
from .prep import (
    AXES,
    FORMATS,
    KINDS,
    clean,
    import_mesh,
    normalize,
    symmetrize,
    symmetry,
)
from .texture import delight, transfer

__all__ = (
    "AXES",
    "FEATURES",
    "FORMATS",
    "KINDS",
    "clean",
    "delight",
    "import_mesh",
    "normalize",
    "segment",
    "separate",
    "symmetrize",
    "symmetry",
    "transfer",
)
