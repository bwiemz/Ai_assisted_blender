# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Stands in for sherpa-onnx in ``agent_listener``'s tests: hears words that are tones, each word a pitch.

A tone that was cut off is heard as "?".
"""

# pyright: basic

from __future__ import annotations

__all__ = ("PITCHES", "OfflineRecognizer", "words")

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

#: The words it knows and their pitch in Hz.
PITCHES = {word: 300 + 60 * k for k, word in enumerate(
    ("add", "a", "red", "cube", "and", "break", "it", "one", "two", "three", "four", "five"))}
#: Seconds a whole word lasts, at least.
_WHOLE = 0.18


def words(samples: Any, rate: int) -> str:
    """What the tones in ``samples`` say."""
    loud = np.convolve(np.abs(samples), np.ones(rate // 100) / (rate // 100), mode="same") > 0.05
    edges = np.flatnonzero(np.diff(np.concatenate([[False], loud, [False]]).astype(np.int8)))
    heard = []
    for begin, end in zip(edges[::2], edges[1::2], strict=True):
        seconds = (end - begin) / rate
        if seconds < _WHOLE:
            heard.append("?")
            continue
        pitch = np.count_nonzero(np.diff(np.signbit(samples[begin:end]))) / 2 / seconds
        heard.append(min(PITCHES, key=lambda word: abs(PITCHES[word] - pitch)))
    return " ".join(heard)


class _Stream:
    def __init__(self) -> None:
        self.rate, self.samples = 0, np.zeros(0)
        self.result = SimpleNamespace(text="")

    def accept_waveform(self, rate: int, samples: Any) -> None:
        self.rate, self.samples = rate, samples


class OfflineRecognizer:
    @classmethod
    def from_transducer(cls, *, encoder: str, decoder: str, joiner: str, tokens: str, model_type: str,
                        num_threads: int) -> OfflineRecognizer:
        if model_type != "nemo_transducer" or num_threads < 1 or not all(
                Path(path).is_file() for path in (encoder, decoder, joiner, tokens)):
            raise ValueError("not a model")
        return cls()

    def create_stream(self) -> _Stream:
        return _Stream()

    def decode_stream(self, stream: _Stream) -> None:
        stream.result.text = words(stream.samples, stream.rate)
