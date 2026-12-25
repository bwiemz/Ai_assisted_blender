# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""What lies about a building that fell into ruin, for whoever takes the building away."""

from __future__ import annotations

from collections.abc import Iterable

import bpy

__all__ = ("RUIN_OF", "with_ruins")

#: On what lies about a ruin and grows on it: the object that fell (``landmarks.ruin``).
RUIN_OF = "agent_ruin_of"


def with_ruins(objects: Iterable[bpy.types.Object]) -> list[bpy.types.Object]:
    """Objects, with what lies about and grows on those of them that fell into ruin."""
    found = {obj.session_uid: obj for obj in objects}
    about = {child.session_uid: child for obj in found.values() for child in obj.children if RUIN_OF in child}
    return list({**found, **about}.values())
