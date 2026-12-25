# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Landmarks, what one finds one's way by: watchtowers, castles, temples, lighthouses and more (``KINDS``), whole or in ruins;
and ruins of any building (``ruin``), with rubble where the stones fell and ivy over what stands.

Typical use::

    agent.landmarks.make("WATCHTOWER", ruin=0.5, overgrown=0.6, seed=3)
    house = agent.create.make("BUILDING", {"style": "GOTHIC"})
    agent.landmarks.ruin(house["object"], 0.4)
    agent.landmarks.ruin(house["object"], 0.0, overgrown=0.0)  # whole again

In a landscape ``sites`` finds the places where one would stand well and be seen, and ``place`` puts it there, on ground
levelled for it::

    agent.landmarks.sites("LIGHTHOUSE", 3)
    agent.landmarks.place("LIGHTHOUSE")

``agent.create`` makes them too (``LANDMARK``), and changes their settings after.
"""

from .build import build, make
from .kinds import KINDS, Landmark
from .ruins import WHOLE, ruin
from .siting import place, sites

__all__ = ("KINDS", "WHOLE", "Landmark", "build", "make", "place", "ruin", "sites")
