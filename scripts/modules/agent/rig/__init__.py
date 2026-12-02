# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Rigging: ARKit-52 face shapes for template heads (more to come: rig builder, RBF correctives,
secondary chains and spring bones).
"""

from __future__ import annotations

from . import face_shapes
from .face_shapes import ARKIT_52, add_arkit_shapes

__all__ = (
    "ARKIT_52",
    "add_arkit_shapes",
    "face_shapes",
)
