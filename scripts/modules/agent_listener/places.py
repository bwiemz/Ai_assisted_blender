# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Where the listener keeps things (stdlib only)."""

from __future__ import annotations

__all__ = ("home",)

from pathlib import Path

from agent_generator.places import root


def home() -> Path:
    """The listener's folder: its packages and models."""
    return root() / "listener"
