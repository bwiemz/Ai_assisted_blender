# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
BlenderAgent's label store and GPU lock, shared by Blender, the MCP server, the critic worker
and the triage app. Stdlib only: it never imports ``bpy`` or any machine-learning package.

Everything lives in :func:`labels_dir` (``~/BlenderAgent/labels``, or ``$BLENDER_AGENT_LABELS``),
never under a Blender configuration folder.
"""

from __future__ import annotations

from . import gpu
from .store import (
    IMPLICIT_WEIGHT,
    LOOP_STATUSES,
    QUEUE_REASONS,
    SCHEMA_VERSION,
    SOURCES,
    TAGS,
    VERDICTS,
    add_asset,
    add_calibration,
    add_gate_results,
    add_label,
    add_loop,
    add_loop_step,
    add_pair,
    add_sheet,
    asset_id,
    connect,
    enqueue,
    labels_dir,
    next_items,
    set_threshold,
    threshold,
    update_loop,
)

__all__ = (
    "IMPLICIT_WEIGHT",
    "LOOP_STATUSES",
    "QUEUE_REASONS",
    "SCHEMA_VERSION",
    "SOURCES",
    "TAGS",
    "VERDICTS",
    "add_asset",
    "add_calibration",
    "add_gate_results",
    "add_label",
    "add_loop",
    "add_loop_step",
    "add_pair",
    "add_sheet",
    "asset_id",
    "connect",
    "enqueue",
    "gpu",
    "labels_dir",
    "next_items",
    "set_threshold",
    "threshold",
    "update_loop",
)
