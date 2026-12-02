# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Motion capture, as in MotionBuilder: characterise any humanoid rig (which bone is the hips, each
arm and leg joint, the fingers), and retarget motion between rigs of different names, rest poses
and proportions, with scaled root motion and planted feet.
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
from .retarget import ROOT_MOTION, retarget

__all__ = (
    "CHAIN_SLOTS",
    "FINGERS",
    "REQUIRED_SLOTS",
    "ROOT_MOTION",
    "SLOTS",
    "Characterization",
    "axes",
    "canonical_frame",
    "characterize",
    "retarget",
    "t_pose_rotations",
)
