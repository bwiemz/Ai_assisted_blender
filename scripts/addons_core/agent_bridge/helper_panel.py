# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
What the panels of the programs beside Blender share (``agent_generator.helper``): the agreement before
such a program is downloaded, with its licences to read.
"""

# No ``from __future__ import annotations``: Blender reads the operators' property annotations
# as the property objects themselves.

__all__ = ("agreement", "classes")

import webbrowser
from typing import TYPE_CHECKING

import bpy
from bpy.props import StringProperty

if TYPE_CHECKING:
    from agent_generator.helper import Helper


class AGENT_BRIDGE_OT_helper_licence(bpy.types.Operator):  # type: ignore[misc]
    """Read this licence in the web browser"""

    bl_idname = "agent_bridge.helper_licence"
    bl_label = "Read"

    url: StringProperty(options={'SKIP_SAVE'})  # type: ignore[valid-type]

    def execute(self, context: bpy.types.Context) -> set[str]:
        del context
        from agent.play import godot
        from agent_listener.setup import LISTENER
        from agent_speaker.setup import SPEAKER
        from agent_tracker.setup import TRACKER

        if self.url not in [godot.LICENCE, *(licence["url"] for helper in (TRACKER, LISTENER, SPEAKER)
                                             for licence in helper.licences())]:
            return {'CANCELLED'}
        _ = webbrowser.open(self.url)
        return {'FINISHED'}


def agreement(layout: bpy.types.UILayout, helper: "Helper", told: str) -> None:
    """What ``helper`` downloads and its licences, to agree to. ``told``: what else to know."""
    size = helper.needed()
    column = layout.column(align=True)
    column.label(text=f"Downloads about {size['download'] / 1e6:.0f} MB and takes {size['disk'] / 1e6:.0f} MB of "
                      "disk space in")
    column.label(text=str(helper.home()))
    column.label(text=told)
    box = layout.box().column(align=True)
    for licence in helper.licences():
        row = box.row()
        row.label(text=licence["title"], icon='TEXT')
        row.operator(AGENT_BRIDGE_OT_helper_licence.bl_idname, icon='URL').url = licence["url"]
        for what in licence["covers"]:
            box.label(text=what, icon='BLANK1')


classes = (AGENT_BRIDGE_OT_helper_licence,)
