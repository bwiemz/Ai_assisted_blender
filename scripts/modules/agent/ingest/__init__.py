# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Meshes from image-to-3D services (Meshy, Tripo and the like) made ready to use: imported as one
object, cleaned (merged seams, loose and degenerate geometry, duplicated and z-fighting faces,
holes, flipped faces), stood upright at a known height facing -Y, and mirrored to symmetry.
"""

from __future__ import annotations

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

__all__ = (
    "AXES",
    "FORMATS",
    "KINDS",
    "clean",
    "import_mesh",
    "normalize",
    "symmetrize",
    "symmetry",
)
