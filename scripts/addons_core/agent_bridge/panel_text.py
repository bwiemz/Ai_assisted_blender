# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Longer texts in a panel, and drawing the panels again."""

__all__ = (
    "characters",
    "lines",
    "redraw",
    "time_left",
)

import textwrap

import bpy


def characters(context: bpy.types.Context) -> int:
    """About how many characters fit across the region."""
    return int(context.region.width / (7.0 * context.preferences.system.ui_scale))


def lines(layout: bpy.types.UILayout, text: str, icon: str, width: int) -> None:
    """``text`` as labels of about ``width`` characters: a label does not wrap by itself."""
    column = layout.column(align=True)
    for i, line in enumerate(textwrap.wrap(text, max(20, width))[:8]):
        column.label(text=line, icon=icon if i == 0 else 'BLANK1')


def redraw() -> None:
    """Draw the 3D views' panels again, from a timer too."""
    manager = bpy.context.window_manager
    for window in () if manager is None else manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def time_left(seconds: "int | None") -> str:
    """How long something still takes, to follow what it does now."""
    if seconds is None:
        return ""
    return f", about {round(seconds / 60)} min left" if seconds >= 90 else f", about {max(5, seconds)} s left"
