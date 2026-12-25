# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""The tracker's setup (``agent_generator.helper``): what it is and what it needs (stdlib only)."""

from __future__ import annotations

__all__ = ("TRACKER",)

import sys
from pathlib import Path

from agent_generator.helper import Helper

from . import places

TRACKER = Helper(
    package="agent_tracker",
    name="the body tracker",
    home=places.home,
    asked_in="Blender's Movement from a Video panel",
    machines={"linux": ("x86_64",), "win32": ("amd64",), "darwin": ("arm64",)},
    runs_on="64-bit Intel and AMD computers with Linux or Windows, and on Macs with an Apple processor",
    packed=130_000_000,
    unpacked=380_000_000,
    libraries="libgles2 libegl1",
    keeps="What was made of your videos is still there.",
)

if __name__ == "__main__":
    sys.exit(TRACKER.main(Path(sys.argv[1])))
