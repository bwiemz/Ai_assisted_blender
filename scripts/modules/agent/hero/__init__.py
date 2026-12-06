# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The hero character's core (gap list 6, G58-G61): one base character every hero is shaped from.

``base`` holds its base meshes as data this package owns (``hero/data/hero_base.blend``, CC0):
MPFB2's body, cut below the head, with its build targets as ``build_*`` shape keys, and Human Base
Meshes' stylized head; ``base.load("BODY" | "HEAD")`` appends one into the scene.

Typical use::

    body = agent.hero.base.load("BODY")
    head = agent.hero.base.load("HEAD")
    body["agent_provenance"]["licence"]        # "CC0-1.0"
"""

from __future__ import annotations

from . import base

__all__ = ("base",)
