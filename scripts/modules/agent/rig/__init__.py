# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Rigging: body and finger markers and a UE5-mannequin rig builder, secondary bone chains (from curves or
hair cards) with spring bones and collision capsules, ARKit-52 and anime face shapes and view-angle
correctives for template heads,
RBF pose-space correctives, joints whose skin keeps its form when they bend (``joints``), and ragdolls, joint limits, cloth masks and retarget chains for game engines.
"""

from __future__ import annotations

from . import (
    builder,
    chains,
    face_shapes,
    fingers,
    joints,
    markers,
    physics,
    rbf,
    secondary,
    springbone,
)
from ._guess import guess_markers
from .builder import (
    HUMANOID_UE,
    BoneSpec,
    LimbSpec,
    RigSpec,
    TwistSpec,
    add_chain,
    build_rig,
    controls,
)
from .chains import CHAINS_FORMAT, export_chains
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
from .fingers import bind_fingers, finger_markers
from .markers import MARKERS, markers_from_mesh
from .physics import Body, Joint, cloth_mask, export_physics, joint_limits, ragdoll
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
    "CHAINS_FORMAT",
    "HUMANOID_UE",
    "KERNELS",
    "MARKERS",
    "VIEW_CORRECTIVES",
    "Body",
    "BoneSpec",
    "Capsule",
    "Joint",
    "LimbSpec",
    "RigSpec",
    "SpringSettings",
    "TwistSpec",
    "add_anime_shapes",
    "add_arkit_shapes",
    "add_chain",
    "add_pose_driver",
    "add_view_correctives",
    "bind_fingers",
    "build_rig",
    "builder",
    "chains",
    "chains_from_curves",
    "chains_from_strips",
    "clear_colliders",
    "clear_springs",
    "cloth_mask",
    "controls",
    "drive_view_correctives",
    "export_chains",
    "export_physics",
    "export_pose_drivers",
    "export_springbones",
    "face_shapes",
    "finger_markers",
    "fingers",
    "fit_capsules",
    "guess_markers",
    "joint_limits",
    "joints",
    "make_corrective",
    "markers",
    "markers_from_mesh",
    "physics",
    "ragdoll",
    "rbf",
    "secondary",
    "set_colliders",
    "set_spring",
    "simulate_springs",
    "springbone",
    "view_corrective_table",
    "volume_fix",
)
