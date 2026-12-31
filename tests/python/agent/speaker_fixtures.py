# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# unittest sets attributes up in setUp, not __init__:
# pyright: reportUninitializedInstanceVariable=false

"""
A speaker that looks set up (``agent_speaker``), in a folder of the test's own: its packages are the stand-ins in
``data/fake_speaker``, whose voices hum.
"""

from __future__ import annotations

__all__ = ("SIGNS", "WithSpeaker", "lines_of")

import json
import os
import shutil
import tempfile
import unittest
import wave
from pathlib import Path
from typing import Any, override
from unittest import mock

import bpy
import numpy as np
from agent.speech import _program
from agent_generator.helper import Helper
from agent_speaker import places
from agent_speaker.setup import SPEAKER
from agent_speaker.voices import VOICES

FAKES = Path(__file__).resolve().parent / "data" / "fake_speaker"
#: The signs the model knows here. The first ones are not heard.
SIGNS: dict[str, int] = {sign: k for k, sign in enumerate(" ,.!?;:—…", 1)} | {
    sign: k for k, sign in enumerate("abdfhijklmnopstuvwzɹɡəɔAIOWYˈ", 11)}


def lines_of(scene: bpy.types.Scene) -> list[tuple[str, int, int]]:
    """The sound strips of a scene, in order: their names, and the frames they begin and end at."""
    editor = scene.sequence_editor
    strips = [] if editor is None else [strip for strip in editor.strips if strip.type == 'SOUND']
    return sorted(((strip.name, int(strip.left_handle), int(strip.right_handle)) for strip in strips), key=lambda one: one[1])


class WithSpeaker(unittest.TestCase):
    """Tests in a folder of their own where the speaker is set up."""

    root: Path

    @override
    def setUp(self) -> None:
        super().setUp()
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        for patch in (mock.patch.dict(os.environ, {"BLENDER_AGENT_ROOT": str(self.root), "PYTHONDONTWRITEBYTECODE": "1"}),
                      mock.patch.object(Helper, "unsupported", return_value=None)):
            _ = patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(_program.end)  # it is in that folder
        _ = shutil.copytree(FAKES, SPEAKER.packages())  # NumPy is Blender's here
        SPEAKER.models().mkdir(parents=True)
        checked: dict[str, list[Any]] = {}
        for key, entry in SPEAKER.listed()["files"].items():
            path = SPEAKER.models() / entry["file"]
            if key == "vocab":
                _ = path.write_text(json.dumps(SIGNS), encoding="utf-8")
            elif key.startswith("voices_"):
                # Each voice has a pitch of its own; one row for every length of a line.
                voices: dict[str, Any] = {name.lower(): np.full((4, 2), 0.7 + 0.01 * k, dtype=np.float32) for k, name in enumerate(VOICES)}
                np.savez(path, **voices)
            else:
                _ = path.write_bytes(b"model")
            checked[entry["file"]] = [entry["sha256"], path.stat().st_size, path.stat().st_mtime_ns]
        _ = (places.home() / "installed.json").write_text(json.dumps({
            "lock": SPEAKER.lock_digest(), "python": SPEAKER.python(), "checked": checked}))

    def no_speaker(self) -> None:
        """From now on it is not set up."""
        _program.end()
        (places.home() / "installed.json").unlink()

    def recording(self, seconds: float = 1.0, *, rate: int = 16000, loud: float = 0.3, name: str = "said.wav") -> Path:
        """A file with a voice in it: an "ah" and an "ee" between two silences."""
        times = np.arange(int(seconds * rate)) / rate
        tone = np.zeros(len(times))
        for vowel, (low, high) in enumerate(((750.0, 1200.0), (300.0, 2300.0))):  # where the throat rings
            pitches = np.arange(130.0, 3500.0, 130.0)
            strong = 1.0 / (1.0 + ((pitches - low) / 80.0) ** 2) + 0.5 / (1.0 + ((pitches - high) / 100.0) ** 2) + 0.004
            half = (times < seconds / 2) == (vowel == 0)
            tone += half * (strong[:, None] * np.sin(2 * np.pi * pitches[:, None] * times)).sum(axis=0)
        tone *= loud / np.abs(tone).max()
        samples = np.concatenate((np.zeros(rate // 5), tone, np.zeros(rate // 5)))
        path = self.root / name
        with wave.open(str(path), "wb") as file:
            file.setparams((1, 2, rate, 0, "NONE", ""))
            file.writeframes((samples * 32767).astype("<i2").tobytes())
        return path
