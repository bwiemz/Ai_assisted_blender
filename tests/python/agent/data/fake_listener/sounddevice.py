# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Stands in for sounddevice in ``agent_listener``'s tests: a microphone that takes only its own rate."""

# pyright: basic

from __future__ import annotations

__all__ = ("PortAudioError", "RawInputStream", "get_portaudio_version", "query_devices")

from collections.abc import Callable
from typing import Any

#: The one rate the device takes; 0: there is no device.
RATE = 44100


class PortAudioError(Exception):
    pass


def get_portaudio_version() -> tuple[int, str]:
    return 1, "a stand-in"


def query_devices(kind: str) -> dict[str, Any]:
    if not RATE or kind != "input":
        raise PortAudioError("Error querying device -1")
    return {"default_samplerate": float(RATE)}


class RawInputStream:
    def __init__(self, *, samplerate: int, channels: int, dtype: str, blocksize: int, callback: Callable[..., None]) -> None:
        if samplerate != RATE or channels != 1 or dtype != "int16":
            raise PortAudioError("Invalid sample rate")
        self._heard = lambda: callback(bytes(blocksize * 2), blocksize, None, None)

    def start(self) -> None:
        self._heard()

    def stop(self) -> None:
        pass

    def close(self) -> None:
        pass
