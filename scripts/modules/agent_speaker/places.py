# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Where the speaker keeps things (stdlib only)."""

from __future__ import annotations

__all__ = ("home", "spoken")

from pathlib import Path

from agent_generator.places import root


def home() -> Path:
    """The speaker's folder: its packages and models."""
    return root() / "speaker"


def spoken() -> Path:
    """The folder of the lines that were spoken or recorded."""
    return root() / "spoken"
