# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Rigging: body markers and a UE5-mannequin rig builder, secondary bone chains (from curves or
hair cards) with spring bones and collision capsules, ARKit-52 and anime face shapes and view-angle
correctives for template heads,
and RBF pose-space correctives.
"""

from __future__ import annotations

from . import builder, face_shapes, markers, rbf, secondary, springbone
from .builder import (
    HUMANOID_UE,
    BoneSpec,
    LimbSpec,
    RigSpec,
    TwistSpec,
    add_chain,
    build_rig,
)
from .face_shapes import (
    ANIME_SHAPES,
    ARKIT_52,
    VIEW_CORRECTIVES,
    add_anime_shapes,
    add_arkit_shapes,
    add_view_correctives,
    drive_view_correctives,
    view_corrective_table,
)
from .markers import MARKERS, markers_from_mesh
from .rbf import (
    KERNELS,
    add_pose_driver,
    export_pose_drivers,
    make_corrective,
    volume_fix,
)
from .secondary import chains_from_curves, chains_from_strips
from .springbone import (
    Capsule,
    SpringSettings,
    clear_colliders,
    clear_springs,
    export_springbones,
    fit_capsules,
    set_colliders,
    set_spring,
    simulate_springs,
)

__all__ = (
    "ANIME_SHAPES",
    "ARKIT_52",
    "HUMANOID_UE",
    "KERNELS",
    "MARKERS",
    "VIEW_CORRECTIVES",
    "BoneSpec",
    "Capsule",
    "LimbSpec",
    "RigSpec",
    "SpringSettings",
    "TwistSpec",
    "add_anime_shapes",
    "add_arkit_shapes",
    "add_chain",
    "add_pose_driver",
    "add_view_correctives",
    "build_rig",
    "builder",
    "chains_from_curves",
    "chains_from_strips",
    "clear_colliders",
    "clear_springs",
    "drive_view_correctives",
    "export_pose_drivers",
    "export_springbones",
    "face_shapes",
    "fit_capsules",
    "make_corrective",
    "markers",
    "markers_from_mesh",
    "rbf",
    "secondary",
    "set_colliders",
    "set_spring",
    "simulate_springs",
    "springbone",
    "view_corrective_table",
    "volume_fix",
)
