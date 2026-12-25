# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Rock formations, as the weather makes them (``KINDS``): natural arches, hoodoos, buttes and mesas, limestone towers, basalt
columns, sea stacks, tors, tilted beds and mushroom rocks, of any of ``STONES``. The hard beds stand out, the soft ones wear
back, all over a rock at the same heights, and its colours lie in the same beds.

Typical use::

    agent.geology.make("ARCH", weathered=0.7, seed=3)
    agent.geology.make("COLUMNS", at=(30, 0, 0), size=1.5)

In a landscape ``fill`` puts those that its climate, its shape and its sea would have made where they would be found. ``sites``
finds the places for one kind, ``place`` puts one there, and ``settle`` fits it to the ground again after it was moved::

    agent.geology.fill(count=8, seed=2)
    agent.geology.place("STACK")

``agent.create`` makes them too (``FORMATION``), and changes their settings after.
"""

from .build import KINDS, Formation, make
from .siting import fill, place, settle, sites
from .stones import STONES, Stone

__all__ = ("KINDS", "STONES", "Formation", "Stone", "fill", "make", "place", "settle", "sites")
