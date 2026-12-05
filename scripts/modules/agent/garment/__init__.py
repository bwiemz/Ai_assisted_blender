# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Garments from 2D patterns, as in pattern-drafting tools: flat panels and the seams between them
(``Panel``, ``Seam``, templates such as ``skirt`` and ``pants``) are meshed by ``build_pattern``
into a garment whose UVs are the pattern itself, arranged round a body (``arrange``,
``arrange_humanoid``), sewn and draped with fabric properties (``drape``, ``FABRICS``), welded
(``weld_seams``) and skinned to the body's skeleton (``bind_to_avatar``). ``to_svg`` writes the
pattern sheet. ``details`` builds pleated skirts, frills and ruffles sewn to a garment's edges.

Typical use::

    panels, seams = agent.garment.skirt(waist=0.66, hip=0.9, length=0.4)
    skirt = agent.garment.build_pattern(panels, seams, name="Skirt")
    agent.garment.arrange_humanoid(skirt, rig, body, {"front": "hips_front", "back": "hips_back"})
    report = agent.garment.drape(skirt, body)
    agent.garment.weld_seams(skirt)
    agent.garment.bind_to_avatar(skirt, body, rig)
"""

from __future__ import annotations

from . import details
from .drape import SLOTS, arrange, arrange_humanoid, bind_to_avatar, drape, weld_seams
from .fabric import FABRICS, Fabric
from .pattern import (
    PATTERN_UV,
    Panel,
    Seam,
    build_pattern,
    edge_length,
    layout,
    pants,
    pattern_of,
    seam_pairs,
    skirt,
    sleeve,
    to_svg,
    top,
)

__all__ = (
    "FABRICS",
    "PATTERN_UV",
    "SLOTS",
    "Fabric",
    "Panel",
    "Seam",
    "arrange",
    "arrange_humanoid",
    "bind_to_avatar",
    "build_pattern",
    "details",
    "drape",
    "edge_length",
    "layout",
    "pants",
    "pattern_of",
    "seam_pairs",
    "skirt",
    "sleeve",
    "to_svg",
    "top",
    "weld_seams",
)
