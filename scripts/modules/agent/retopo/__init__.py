# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Retopology: guided quad remeshing (QuadriFlow with edge-loop guides, density weights and X
symmetry), projecting meshes onto a surface, and the anime head template with landmark
guessing and template fitting (a clean animation topology wrapped onto a sculpt).
"""

from __future__ import annotations

from .fit import fit_template, guess_landmarks
from .guided import project_to_surface, quad_remesh, simplify
from .templates import anime_head

__all__ = (
    "anime_head",
    "fit_template",
    "guess_landmarks",
    "project_to_surface",
    "quad_remesh",
    "simplify",
)
