# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""The speaker's setup (``agent_generator.helper``): what it is and what it needs (stdlib only)."""

from __future__ import annotations

__all__ = ("SPEAKER",)

import sys
from pathlib import Path

from agent_generator.helper import Helper

from . import places

SPEAKER = Helper(
    package="agent_speaker",
    name="the speaker",
    home=places.home,
    asked_in="Blender's People panel",
    machines={"linux": ("x86_64", "aarch64"), "win32": ("amd64", "arm64"), "darwin": ("arm64",)},
    runs_on="64-bit computers with Linux or Windows, and Macs with Apple silicon",
    packed=60_000_000,
    unpacked=170_000_000,
    keeps="the lines that were spoken",
)

if __name__ == "__main__":
    sys.exit(SPEAKER.main(Path(sys.argv[1])))
