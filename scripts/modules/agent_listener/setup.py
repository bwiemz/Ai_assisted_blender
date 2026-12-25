# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""The listener's setup (``agent_generator.helper``): what it is and what it needs (stdlib only)."""

from __future__ import annotations

__all__ = ("LISTENER",)

import sys
from pathlib import Path

from agent_generator.helper import Helper

from . import places

LISTENER = Helper(
    package="agent_listener",
    name="the listener",
    home=places.home,
    asked_in="Blender's Chat tab",
    machines={"linux": ("x86_64", "aarch64"), "win32": ("amd64", "arm64"), "darwin": ("arm64", "x86_64")},
    runs_on="64-bit computers with Linux, Windows or macOS",
    packed=40_000_000,
    unpacked=130_000_000,
)

if __name__ == "__main__":
    sys.exit(LISTENER.main(Path(sys.argv[1])))
