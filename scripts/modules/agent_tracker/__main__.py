# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The body tracker from a terminal: ``python3 <this folder> setup|status|remove``.

``setup`` says what it will download, asks, and shows how far it is. ``remove`` deletes the tracker
and its models (never the tracked videos' results).
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # run as a folder: make it the package it is
    sys.path[0] = str(Path(__file__).resolve().parents[1])

from agent_tracker import places
from agent_tracker.setup import TRACKER

if __name__ == "__main__":
    sys.exit(TRACKER.terminal(takes=places.takes))
