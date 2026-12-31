# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Speak when told to: ``python -m agent_speaker.run``.

It is told what to do in lines of JSON on its input, ``{"do": ...}``:

- ``SAY``: speak ``text`` with a ``voice`` in a ``language`` at a ``speed``, into the WAV file ``to``;
- ``FIT``: find when each sound of ``text`` is heard in the WAV file ``sound``, a recording of a person's own voice;
- ``RECORD``: open the microphone and write what is heard into the WAV file ``to``, until ``DONE``, or ``DROP`` which
  forgets it.

It answers in lines of JSON on its output, ``{"is": ...}``:

- ``SAID`` or ``FITTED``: with ``sounds``, a list of ``[sign, start, end]`` in seconds, and ``seconds``, how long it is;
- ``RECORDING``: the microphone is open, with how loud it is just now as ``level``, 0 to 1, and ``seconds`` so far;
- ``RECORDED``: with ``to`` and ``seconds``;
- ``DROPPED``;
- ``PROBLEM``: with a ``message`` for the person.

Each answer has the ``id`` of what it is to. It ends when its input does, and when nobody asks for ten minutes. Nothing
goes over the network.
"""

from __future__ import annotations

__all__ = ("main",)

import contextlib
import json
import os
import sys
import threading
import time
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

if __name__ == "__main__" and __package__ in (None, ""):
    sys.path[0] = str(Path(__file__).resolve().parents[1])

import numpy as np
from agent_listener.run import Microphone, Trouble, microphone

from agent_speaker.setup import SPEAKER
from agent_speaker.speak import RATE, Speaker, write

_IDLE = 600.0  # seconds without a question after which it ends, for the model takes memory
_LONGEST = 600.0  # seconds of a recording
_QUIET = 0.002


class Voice:
    """Answers. ``tell`` is given what to say."""

    def __init__(self, tell: Callable[..., None], speaker: Callable[[], Speaker] = Speaker) -> None:
        self._tell: Callable[..., None] = tell
        self._make: Callable[[], Speaker] = speaker
        self._speaker: Speaker | None = None
        self._microphone: Microphone | None = None
        self._sound: bytearray = bytearray()
        self._rate: int = 16000
        self._to: str = ""
        self._id: object = None
        self._told: float = 0.0
        self._lock: threading.Lock = threading.Lock()

    @property
    def busy(self) -> bool:
        return self._microphone is not None

    def _ready(self) -> Speaker:
        if self._speaker is None:
            self._speaker = self._make()
        return self._speaker

    def say(self, asked: dict[str, Any]) -> None:
        said = self._ready().say(asked["text"], asked["voice"], asked["language"], float(asked.get("speed", 1.0)))
        write(Path(asked["to"]), said.samples)
        self._tell("SAID", id=asked.get("id"), sounds=_rounded(said.sounds), seconds=round(len(said.samples) / RATE, 4))

    def fit(self, asked: dict[str, Any]) -> None:
        from agent_speaker.fit import fitted

        with wave.open(asked["sound"], "rb") as file:
            rate = file.getframerate()
            samples = np.frombuffer(file.readframes(file.getnframes()), dtype="<i2").reshape(-1, file.getnchannels())
        mine = samples.astype(np.float64).mean(axis=1) / 32768.0
        if len(mine) < 0.1 * rate or float(np.abs(mine).max()) < _QUIET:
            raise ValueError("there is nothing to hear in it")
        said = self._ready().say(asked["text"], asked["voice"], asked["language"], 1.0)
        self._tell("FITTED", id=asked.get("id"), seconds=round(len(mine) / rate, 4), sounds=_rounded(
            fitted(mine, rate, said.samples.astype(np.float64), RATE, said.sounds)))

    def record(self, asked: dict[str, Any]) -> None:
        self._close()
        self._sound.clear()
        self._to, self._id = str(asked["to"]), asked.get("id")
        packages = str(SPEAKER.packages())
        if packages not in sys.path:
            sys.path.insert(0, packages)  # what opens the microphone on Windows and macOS
        try:
            self._microphone = microphone(self._came, self._broke)
        except Trouble as error:
            self._tell("PROBLEM", id=self._id, message=str(error))

    def _came(self, data: bytes, rate: int) -> None:
        with self._lock:
            self._rate = rate
            if len(self._sound) < _LONGEST * rate * 2:
                self._sound += data
            seconds = len(self._sound) / 2 / rate
        now = time.monotonic()
        if now - self._told > 0.08:
            self._told = now
            loudest = max(map(abs, memoryview(data).cast("h")), default=0) / 32768
            self._tell("RECORDING", id=self._id, level=round(min(1.0, loudest ** 0.5), 3), seconds=round(seconds, 2))

    def _broke(self, message: str) -> None:
        self._microphone = None
        self._tell("PROBLEM", id=self._id, message=message)

    def _close(self) -> None:
        held, self._microphone = self._microphone, None
        if held is not None:
            held.close()

    def done(self, _asked: dict[str, Any]) -> None:
        if self._microphone is None:
            return
        time.sleep(0.2)  # the button is pressed before the last sound is over
        self._close()
        with self._lock:
            samples = np.frombuffer(bytes(self._sound[:len(self._sound) // 2 * 2]), dtype="<i2").astype(np.float32) / 32768.0
            rate = self._rate
        loudest = float(np.abs(samples).max()) if len(samples) else 0.0
        if loudest < _QUIET:
            self._tell("PROBLEM", id=self._id, message="The microphone gives no sound. See that it is not muted, and that the right "
                                                       "one is chosen in the system's sound settings")
            return
        # Without the silence before and after, as loud as the voices are.
        heard = np.flatnonzero(np.abs(samples) > 0.04 * loudest)
        first, last = max(int(heard[0]) - rate // 10, 0), min(int(heard[-1]) + rate // 5, len(samples))
        samples = samples[first:last] * min(0.7 / loudest, 20.0)
        write(Path(self._to), samples, rate)
        self._tell("RECORDED", id=self._id, to=self._to, seconds=round(len(samples) / rate, 4))

    def drop(self, _asked: dict[str, Any]) -> None:
        self._close()
        self._tell("DROPPED", id=self._id)


def _rounded(sounds: list[tuple[str, float, float]]) -> list[list[Any]]:
    return [[sign, round(start, 4), round(end, 4)] for sign, start, end in sounds]


def _try() -> int:
    """See that it runs here: that a voice speaks, and the microphone's library loads."""
    said = Speaker().say("It runs.", "eleanor", "en", 1.0)
    if sys.platform != "linux":
        import sounddevice  # pyright: ignore[reportMissingImports]

        print(sounddevice.get_portaudio_version()[1])
    print(f"It runs: {len(said.samples) / RATE:.1f} s spoken.")
    return 0


def main(arguments: list[str]) -> int:
    if arguments == ["--try"]:
        return _try()
    lock = threading.Lock()
    # What the libraries print must not get between the answers.
    answers = os.fdopen(os.dup(1), "w", encoding="utf-8")
    _ = os.dup2(2, 1)
    last = [time.monotonic()]

    def tell(what: str, **more: Any) -> None:
        with lock, contextlib.suppress(OSError, ValueError):  # nobody is there any more
            _ = answers.write(json.dumps({"is": what, **more}) + "\n")
            answers.flush()

    voice = Voice(tell)

    def idle() -> None:
        while voice.busy or time.monotonic() - last[0] < _IDLE:
            time.sleep(5.0)
        os._exit(0)

    threading.Thread(target=idle, daemon=True).start()
    does = {"SAY": voice.say, "FIT": voice.fit, "RECORD": voice.record, "DONE": voice.done, "DROP": voice.drop}
    for line in sys.stdin:
        last[0] = time.monotonic()
        asked: dict[str, Any] = {}
        try:
            asked = json.loads(line)
            does[asked["do"]](asked)
        except Exception as error:  # noqa: BLE001 (whatever it is, the person must learn of it)
            tell("PROBLEM", id=asked.get("id"), message=str(error) or type(error).__name__)
        last[0] = time.monotonic()
    voice.drop({})
    answers.flush()
    os._exit(0)  # not after the model's threads


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
