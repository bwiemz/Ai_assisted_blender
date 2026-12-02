# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Rigging: body markers and a UE5-mannequin rig builder, secondary bone chains, and ARKit-52 face
shapes for template heads (more to come: RBF correctives and spring bones).
"""

from __future__ import annotations

from . import builder, face_shapes, markers
from .builder import (
    HUMANOID_UE,
    BoneSpec,
    LimbSpec,
    RigSpec,
    TwistSpec,
    add_chain,
    build_rig,
)
from .face_shapes import ARKIT_52, add_arkit_shapes
from .markers import MARKERS, markers_from_mesh

__all__ = (
    "ARKIT_52",
    "HUMANOID_UE",
    "MARKERS",
    "BoneSpec",
    "LimbSpec",
    "RigSpec",
    "TwistSpec",
    "add_arkit_shapes",
    "add_chain",
    "build_rig",
    "builder",
    "face_shapes",
    "markers",
    "markers_from_mesh",
)
