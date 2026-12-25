# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Where the tracker keeps things (stdlib only)."""

from __future__ import annotations

__all__ = ("home", "models", "packages", "takes")

from pathlib import Path

from agent_generator.places import root


def home() -> Path:
    """The tracker's folder: its packages and models."""
    return root() / "tracker"


def packages() -> Path:
    """The folder its Python packages are in."""
    return home() / "packages"


def models() -> Path:
    return home() / "models"


def takes() -> Path:
    """The folder of the tracked videos, one folder each."""
    return root() / "takes"
