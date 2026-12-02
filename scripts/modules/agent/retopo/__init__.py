# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Retopology: guided quad remeshing (QuadriFlow with edge-loop guides, density weights and X
symmetry) and projecting meshes onto a surface.
"""

from __future__ import annotations

from .guided import project_to_surface, quad_remesh

__all__ = (
    "project_to_surface",
    "quad_remesh",
)
