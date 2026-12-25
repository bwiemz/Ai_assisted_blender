# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Write the BlenderAgent build's default preferences into its portable config.

Run once by ``install.sh``, and by ``ci.py package``, with the newly installed binary (never with
the stock Blender):
online access on (the MCP bridge needs it), Python auto-exec on (RBF pose drivers are Python
drivers), and the Agent MCP Bridge add-on enabled when the build ships it.
"""

from pathlib import Path

import addon_utils
import bpy


def main() -> None:
    # Only ever write the agent build's own portable config, never the stock one: a
    # BLENDER_USER_* variable or the stock binary would point the user folder elsewhere.
    portable = (Path(bpy.utils.resource_path('LOCAL')).parent / "portable").resolve()
    config = Path(bpy.utils.user_resource('CONFIG')).resolve()
    if not config.is_relative_to(portable):
        raise SystemExit(f"refusing to save preferences to {config}: expected the portable config under {portable}")

    prefs = bpy.context.preferences
    prefs.system.use_online_access = True
    prefs.filepaths.use_scripts_auto_execute = True

    bridge = Path(bpy.utils.resource_path('LOCAL')) / "scripts" / "addons_core" / "agent_bridge"
    if bridge.is_dir():
        addon_utils.enable("agent_bridge", default_set=True, persistent=True)

    bpy.ops.wm.save_userpref()
    print("agent prefs saved to", bpy.utils.resource_path('USER'))


main()
