# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Four-legged animals: a dog, cat, horse, cow, deer or bear to start from (``body``), a skeleton with controls
for any mesh of an animal standing on four legs (``rig``), and gaits that suit its size (``gait``)::

    dog = animal.body("DOG")
    made = animal.rig(dog, "DOG")
    animal.gait(bpy.data.objects[made["armature"]], "TROT")
"""

from __future__ import annotations

from .body import body
from .find import find
from .gait import GAITS, feet, gait
from .kinds import KINDS
from .rig import MARK, rig

__all__ = ("GAITS", "KINDS", "MARK", "body", "feet", "find", "gait", "rig")
