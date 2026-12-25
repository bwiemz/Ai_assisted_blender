# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Meshes from image-to-3D services (Meshy, Tripo and the like) made ready to use: imported as one
object, cleaned (merged seams, loose and degenerate geometry, duplicated and z-fighting faces,
holes, flipped faces), set upright where they lean, at a known height facing -Y, mirrored to symmetry, split
into parts by colour, their colour baked onto a retopology, and painted-in lighting taken out;
``ingest`` runs it all, through rigging and skinning, in one call.
"""

from __future__ import annotations

from .parts import FEATURES, segment, separate
from .pipeline import STEPS, ingest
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
from .upright import upright

__all__ = (
    "AXES",
    "FEATURES",
    "FORMATS",
    "KINDS",
    "STEPS",
    "clean",
    "delight",
    "import_mesh",
    "ingest",
    "normalize",
    "segment",
    "separate",
    "symmetrize",
    "symmetry",
    "transfer",
    "upright",
)
