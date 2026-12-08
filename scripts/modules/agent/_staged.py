# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Files written all or nothing: made aside in a staging folder inside the folder they go to, then
moved in together, the files they replace put back if a move fails.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path

__all__ = ("missing_folders", "move_in")


def missing_folders(folder: Path) -> list[Path]:
    """The folders ``folder.mkdir(parents=True)`` would make, deepest first."""
    missing: list[Path] = []
    probe = folder
    while not probe.exists() and probe != probe.parent:
        missing.append(probe)
        probe = probe.parent
    return missing


def move_in(staging: Path, folder: Path, order: Sequence[str] = ()) -> None:
    """
    ``staging``'s files into ``folder`` (on one file system: the moves are renames), each
    replacing a file of its name: those ``order`` names first, in its order, then the rest by
    name. A folder where one of them goes is refused before anything moves. If a move fails, the
    files moved are taken out again and those they replaced put back.

    :raises IsADirectoryError: For a folder in ``folder`` named as one of the files.
    """
    rank = {name: place for place, name in enumerate(order)}
    files = sorted((p for p in staging.iterdir() if p.is_file()), key=lambda p: (rank.get(p.name, len(rank)), p.name))
    for path in files:
        target = folder / path.name
        if target.is_dir() and not target.is_symlink():
            raise IsADirectoryError(f"{target} is a folder: the file {path.name} cannot be written there")
    kept = staging / ".replaced"
    kept.mkdir()
    replaced: list[str] = []
    moved: list[str] = []
    try:
        for path in files:
            target = folder / path.name
            if target.exists() or target.is_symlink():
                os.replace(target, kept / path.name)
                replaced.append(path.name)
            os.replace(path, target)
            moved.append(path.name)
    except BaseException:
        for name in moved:
            with suppress(OSError):
                (folder / name).unlink()
        for name in replaced:
            with suppress(OSError):
                os.replace(kept / name, folder / name)
        raise
