# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Where ``build.sh`` and ``install.sh`` put this source's build, for the Python tools (``common.sh`` in Python)."""

from __future__ import annotations

__all__ = ("BLENDER", "ROOT", "VERSION")

import os
import re
from pathlib import Path

_HEADER = Path(__file__).resolve().parents[2] / "source/blender/blenkernel/BKE_blender_version.h"


def _version() -> str:
    found = re.search(r"^#define BLENDER_VERSION (\d+)$", _HEADER.read_text(encoding="utf-8"), re.MULTILINE)
    if found is None:
        raise RuntimeError(f"no BLENDER_VERSION in {_HEADER}")
    number = int(found.group(1))
    return f"{number // 100}.{number % 100}"


#: This source's Blender version, such as ``"5.4"``.
VERSION = _version()
#: The folder everything of BlenderAgent is under.
ROOT = Path(os.environ.get("BLENDER_AGENT_ROOT", Path.home() / "BlenderAgent"))
#: The installed build (``BLENDER_AGENT_BIN`` or ``BLENDER_AGENT_INSTALL_DIR`` when set, as the scripts have it).
BLENDER = Path(os.environ.get("BLENDER_AGENT_BIN", Path(
    os.environ.get("BLENDER_AGENT_INSTALL_DIR", ROOT / "install" / f"blender-{VERSION}-agent")) / "blender")).expanduser()
