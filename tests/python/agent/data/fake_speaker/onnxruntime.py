# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Stands in for ONNX Runtime in ``agent_speaker``'s tests: a voice that hums each sign at a pitch of its own."""

# pyright: basic

from __future__ import annotations

__all__ = ("InferenceSession", "SessionOptions", "hum", "set_default_logger_severity")

from pathlib import Path
from typing import Any

import numpy as np

_RATE, _EACH = 24000, 600  # 25 ms, the model's step
#: Signs that are not heard: the space and the marks (as numbered in the tests' vocabulary, 1 to 9), the ends.
QUIET = 10


def set_default_logger_severity(level: int) -> None:
    assert level == 3


class SessionOptions:
    intra_op_num_threads = 0


def hum(tokens: Any, lasts: Any, high: float) -> Any:
    """Each token as a tone that lasts so many steps."""
    parts = []
    for token, last in zip(tokens, lasts, strict=True):
        times = np.arange(int(last) * _EACH) / _RATE
        # Two tones, for a spectrum tells one sign from another.
        wave = np.sin(2 * np.pi * (180 + 23 * token) * high * times) + np.sin(2 * np.pi * (900 + 61 * token) * times)
        parts.append((0.0 if token <= QUIET else 0.25) * wave * np.clip(np.minimum(times, times[::-1]) / 0.004, 0.0, 1.0))
    return np.concatenate(parts).astype(np.float32)


class InferenceSession:
    def __init__(self, path: str, options: SessionOptions, providers: list[str]) -> None:
        if not Path(path).is_file() or options.intra_op_num_threads < 1 or providers != ["CPUExecutionProvider"]:
            raise ValueError("not a model")

    def run(self, _names: None, given: dict[str, Any]) -> list[Any]:
        tokens = given["input_ids"][0].tolist()
        lasts = np.array([6 if token == 0 else max(1, round(5 / float(given["speed"][0]))) for token in tokens])
        return [hum(tokens, lasts, float(given["style"][0][0])), lasts]
