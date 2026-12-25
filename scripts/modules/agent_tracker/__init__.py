# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The body tracker behind "Movement from a Video": finds a person in a video and where 33 points of
their body are in every frame.

It is a program of its own, not part of Blender: MediaPipe's pose tracker, set up once in
``~/BlenderAgent/tracker`` (``setup``) with the pip that comes with Python, and run by Blender's
own Python as a process per video (``run``). It needs no graphics card, and the video stays on
this computer. :mod:`agent.video_motion` starts it from Blender and makes a movement of what it
finds. Everything here but ``run`` is the standard library only.
"""
