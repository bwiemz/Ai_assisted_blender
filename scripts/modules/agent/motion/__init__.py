# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Keyframe animation from intent: poses saved as pose assets, read back, blended and mirrored left
to right; blocking, poses keyed on frames with eases, anticipation, overshoot and holds; walk and
run cycles and ready-made actions (idle, attack, hit, jump, turns) for any humanoid rig; and
follow-through on spring bones. ``combat`` times moves (startup, active, recovery, hits, cancel
windows, events) for the engine, makes attacks, moves root motion and holds poses on twos.
"""

from __future__ import annotations

from . import combat
from .block import EASES, INTERPOLATIONS, block
from .locomotion import GAITS, locomotion
from .poses import apply_pose, pose, save_pose
from .templates import TEMPLATES, follow_through, template

__all__ = (
    "EASES",
    "GAITS",
    "INTERPOLATIONS",
    "TEMPLATES",
    "apply_pose",
    "block",
    "combat",
    "follow_through",
    "locomotion",
    "pose",
    "save_pose",
    "template",
)
