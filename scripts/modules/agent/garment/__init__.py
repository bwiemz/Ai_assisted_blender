# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Garments from 2D patterns: flat panels and the seams between them (``Panel``, ``Seam``,
templates such as ``skirt`` and ``pants``), meshed by ``build_pattern`` into a garment whose UVs
are the pattern itself; ``to_svg`` writes the pattern sheet.
"""

from __future__ import annotations

from .pattern import (
    PATTERN_UV,
    Panel,
    Seam,
    build_pattern,
    edge_length,
    layout,
    pants,
    pattern_of,
    seam_pairs,
    skirt,
    sleeve,
    to_svg,
    top,
)

__all__ = (
    "PATTERN_UV",
    "Panel",
    "Seam",
    "build_pattern",
    "edge_length",
    "layout",
    "pants",
    "pattern_of",
    "seam_pairs",
    "skirt",
    "sleeve",
    "to_svg",
    "top",
)
