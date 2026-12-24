# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
BlenderAgent's picture-to-3D generator, run on this computer: Pixal3D (MIT) in ComfyUI, as
programs of their own beside Blender. Stdlib only: it never imports ``bpy`` or any
machine-learning package, so Blender, the MCP server and a terminal can all use it.

- ``setup``: downloads the program and the models once (``python3 <this folder> setup``).
- ``jobs``: one folder per generation, with its state in ``job.json``.
- ``run``: makes one model, in a process of its own: it starts a ComfyUI for itself, on a port
  nobody else knows, and stops it when the model is done, so nothing holds memory in between.
- ``workflow``: the ComfyUI graph. ``comfy``: starting ComfyUI and talking to it.

``agent.generate`` is the way in from Blender. Everything is kept in ``~/BlenderAgent``
(``$BLENDER_AGENT_ROOT``): the program and models in ``generator``, the results in ``generated``.
"""
