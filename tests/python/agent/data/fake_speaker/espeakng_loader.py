# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Stands in for espeakng_loader in ``agent_speaker``'s tests. eSpeak NG itself is a library that Python cannot stand in
for: so the speaker's reader is replaced, by one that reads letters.
"""

# pyright: basic

from __future__ import annotations

__all__ = ("Letters", "get_data_path", "get_library_path")

from pathlib import Path

from agent_speaker import speak


class Letters:
    """Reads every letter as itself."""

    def __init__(self, library: Path, data: Path) -> None:
        assert (library.name, data.name) == ("library", "data")

    def __call__(self, text: str, voice: str) -> str:
        assert voice
        return "".join(sign for sign in text.lower() if sign.isalpha() or sign == " ").strip()


speak.Reader = Letters  # type: ignore[misc]


def get_library_path() -> str:
    return "library"


def get_data_path() -> str:
    return "data"
