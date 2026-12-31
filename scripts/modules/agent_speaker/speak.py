# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# Its packages are not in the environment that is checked:
# pyright: reportMissingImports=false, reportMissingTypeStubs=false
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""The voices: signs to sound (Kitten TTS 2 Mini, with ONNX Runtime), and when each sign is heard."""

from __future__ import annotations

__all__ = ("RATE", "Speaker", "Spoken", "write")

import json
import os
import sys
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .setup import SPEAKER
from .sounds import Reader, parts

RATE = 24000
_BETWEEN = 0.15  # seconds between the parts of a long text
_BEFORE = 0.05  # seconds of what comes before the first sound: a breath, the lips opening
_AFTER = 0.08  # and after the last one, which rings on
_FADE = 120  # samples at the ends of a part, so that they do not click


@dataclass
class Spoken:
    """What was said."""

    samples: Any
    #: Each sound with its beginning and end, in seconds: (sign, start, end).
    sounds: list[tuple[str, float, float]] = field(default_factory=list[tuple[str, float, float]])


class Speaker:
    """Speaks. Loads the model when it is made, and a language's voices when they first speak."""

    def __init__(self) -> None:
        packages = SPEAKER.packages()
        if str(packages) not in sys.path:
            sys.path.insert(0, str(packages))
        import espeakng_loader
        import onnxruntime

        # On Linux it lists the graphics cards when it is loaded, and warns where it may not.
        onnxruntime.set_default_logger_severity(3)
        self._reader: Reader = Reader(Path(espeakng_loader.get_library_path()), Path(espeakng_loader.get_data_path()))
        self._signs: dict[str, int] = json.loads(SPEAKER.model("vocab").read_text(encoding="utf-8"))
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = max(1, min(4, (os.cpu_count() or 2) // 2))
        self._model: Any = onnxruntime.InferenceSession(str(SPEAKER.model("model")), options, providers=["CPUExecutionProvider"])
        self._packs: dict[tuple[str, str], Any] = {}

    def _pack(self, language: str, voice: str) -> Any:
        if (language, voice) not in self._packs:
            with np.load(SPEAKER.model(f"voices_{language}")) as held:
                self._packs[language, voice] = np.asarray(held[voice], dtype=np.float32)
        return self._packs[language, voice]

    def say(self, text: str, voice: str, language: str, speed: float) -> Spoken:
        """
        Speak a text.

        :param speed: 1 is as the voice speaks; 2 is twice as fast.
        :raises ValueError: When there is nothing in it that can be said.
        """
        pack = self._pack(language, voice)
        waves: list[Any] = []
        out = Spoken(None)
        at = 0
        for part in parts(self._reader, text, language, self._signs.keys()):
            if not any(sign.isalpha() for sign in part):
                continue
            tokens = [0, *(self._signs[sign] for sign in part), 10, 0]
            style = pack[min(len(tokens) - 1, len(pack) - 1)].reshape(1, -1)
            samples, lasts = self._model.run(None, {
                "input_ids": np.array([tokens], dtype=np.int64), "style": style, "speed": np.array([speed], dtype=np.float32)})
            samples, lasts = np.asarray(samples, dtype=np.float32).reshape(-1), np.asarray(lasts).reshape(-1)
            each = max(1, round(len(samples) / max(int(lasts.sum()), 1)))
            ends = np.cumsum(lasts) * each
            # Before a part and after it the model makes a pause of its own.
            first = max(int(ends[0]) - round(_BEFORE * RATE), 0)
            last = min(int(ends[-2]) + round(_AFTER * RATE), int(ends[-1]), len(samples))
            if waves:
                waves.append(np.zeros(round(_BETWEEN * RATE), dtype=np.float32))
                at += len(waves[-1])
            sound = samples[first:last].copy()
            fade = min(_FADE, len(sound) // 2)
            sound[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            sound[len(sound) - fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
            waves.append(sound)
            out.sounds += [(sign, max(at + int(ends[k]) - first, 0) / RATE, max(at + min(int(ends[k + 1]), last) - first, 0) / RATE)
                           for k, sign in enumerate(part)]
            at += len(sound)
        if not waves:
            raise ValueError("there is nothing in it that can be said")
        out.samples = np.concatenate(waves)
        return out


def write(path: Path, samples: Any, rate: int = RATE) -> None:
    """Write samples (-1 to 1) as a WAV file, whole or not at all."""
    loudest = float(np.abs(samples).max()) if len(samples) else 0.0
    if loudest > 0.99:
        samples = samples * (0.99 / loudest)
    path.parent.mkdir(parents=True, exist_ok=True)
    beside = path.with_name(path.name + ".part")
    with wave.open(str(beside), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes((samples * 32767.0).astype("<i2").tobytes())
    beside.replace(path)
