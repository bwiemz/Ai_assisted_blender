# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Motion capture, as in MotionBuilder: characterise any humanoid rig (which bone is the hips, each
arm and leg joint, the fingers), and retarget motion between rigs of different names, rest poses
and proportions, with scaled root motion and planted feet; clean takes up (contacts, foot
locking, smoothing, key reduction) and splice them into one; and keep bodies physical: centre of
mass, ballistic flight and jumps, balance over the feet.
"""

from __future__ import annotations

from .character import (
    CHAIN_SLOTS,
    FINGERS,
    REQUIRED_SLOTS,
    SLOTS,
    Characterization,
    axes,
    canonical_frame,
    characterize,
    t_pose_rotations,
)
from .cleanup import detect_contacts, foot_lock, reduce_keys, smooth
from .physics import (
    SEGMENT_MASS,
    airborne_ranges,
    balance_report,
    ballistic_fix,
    center_of_mass,
    com_track,
    jump_arc,
)
from .retarget import ROOT_MOTION, retarget
from .splice import Clip, splice

__all__ = (
    "CHAIN_SLOTS",
    "FINGERS",
    "REQUIRED_SLOTS",
    "ROOT_MOTION",
    "SEGMENT_MASS",
    "SLOTS",
    "Characterization",
    "Clip",
    "airborne_ranges",
    "axes",
    "balance_report",
    "ballistic_fix",
    "canonical_frame",
    "center_of_mass",
    "characterize",
    "com_track",
    "detect_contacts",
    "foot_lock",
    "jump_arc",
    "reduce_keys",
    "retarget",
    "smooth",
    "splice",
    "t_pose_rotations",
)
