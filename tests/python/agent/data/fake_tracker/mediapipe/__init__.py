# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Stands in for MediaPipe in ``agent_tracker``'s tests: finds the people the stand-in for OpenCV draws."""

# pyright: basic

import types

ImageFormat = types.SimpleNamespace(SRGB=1)


class Image:
    def __init__(self, image_format, data):
        del image_format
        self.data = data
