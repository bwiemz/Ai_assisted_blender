# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# Its packages are not in the environment that is checked:
# pyright: reportMissingImports=false, reportMissingTypeStubs=false
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Listen when told to, and say what was said: ``python -m agent_listener.run``.

It is told what to do in lines of JSON on its input, ``{"do": ...}``:

- ``LISTEN``: open the microphone;
- ``DONE``: close it and write down the rest;
- ``DROP``: close it and forget what was said.

It answers in lines of JSON on its output, ``{"is": ...}``:

- ``READY``: the model is loaded. The microphone does not wait for that;
- ``LISTENING``: the microphone is open, with how loud it is just now as ``level``, 0 to 1;
- ``WORDS``: what it has heard so far, as ``text``, while somebody still speaks;
- ``HEARD``: all that was said, as ``text``; empty when that was nothing;
- ``DROPPED``;
- ``PROBLEM``: with a ``message`` for the person.

It ends when its input does, so never outlives the Blender it belongs to. No sound is written to a
file, and nothing goes over the network.
"""

from __future__ import annotations

__all__ = ("Listener", "Microphone", "Recorder", "Trouble", "cut", "main", "microphone")

import contextlib
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

if __name__ == "__main__" and __package__ in (None, ""):
    sys.path[0] = str(Path(__file__).resolve().parents[1])

from agent_listener.setup import LISTENER

#: Samples a second the model takes.
RATE = 16000
#: The most seconds of one go. What was said by then is written down.
LONGEST = 180.0
#: Seconds of sound the model takes at a time, at most: longer ones it hears worse.
_PART = 18.0
#: From how many seconds on what was said up to a pause is written down for good, and how long a pause that is.
_SENTENCE = (4.0, 0.5)
#: Seconds the microphone stays open after the person is done: the key is let go before the last sound is over.
_AFTER = 0.25
#: What is heard so far is told as long as that takes no more than this many seconds: the end would wait for it.
_QUICK = 1.0
#: What is quieter than this much of the loudest is a pause.
_PAUSE = 0.05
#: Below this loudness (of 1) there is nobody speaking.
_QUIET = 0.002
#: A file to hear in place of the microphone, at the speed it plays (for trying it out).
FILE_VARIABLE = "BLENDER_AGENT_LISTENER_FILE"
#: The recorders Linux desktops come with: PulseAudio's (which PipeWire has too), PipeWire's own, ALSA's.
_RECORDERS = (
    ("parec", "--rate=16000", "--channels=1", "--format=s16le", "--raw", "--latency-msec=40", "--client-name=Blender"),
    ("pw-record", "--rate=16000", "--channels=1", "--format=s16", "--raw", "-"),
    ("arecord", "-q", "-t", "raw", "-f", "S16_LE", "-r", "16000", "-c", "1", "-"),
)

Heard = Callable[[bytes, int], None]


class Trouble(Exception):
    """Something the person can do something about, in words."""


class Microphone(Protocol):
    """A source of sound: gives ``heard`` 16-bit samples of one channel, and how many of them are a second."""

    def close(self) -> None: ...


class Recorder:
    """The microphone, by a recording program."""

    def __init__(self, command: tuple[str, ...], heard: Heard, failed: Callable[[str], None]) -> None:
        self._closed: bool = False
        self._program: subprocess.Popen[bytes] = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        threading.Thread(target=self._read, args=(heard, failed), daemon=True).start()

    def _read(self, heard: Heard, failed: Callable[[str], None]) -> None:
        assert self._program.stdout is not None and self._program.stderr is not None
        odd = b""
        while data := os.read(self._program.stdout.fileno(), 1 << 14):
            data = odd + data
            whole = len(data) // 2 * 2
            odd = data[whole:]
            if not self._closed:
                heard(data[:whole], RATE)
        said = self._program.stderr.read().decode("utf-8", "replace").strip()
        if not self._closed:
            failed(f"The microphone cannot be opened: {said.splitlines()[-1] if said else 'the recorder stopped'}")

    def close(self) -> None:
        self._closed = True
        self._program.terminate()
        with contextlib.suppress(subprocess.TimeoutExpired):
            _ = self._program.wait(2.0)


class _SoundDevice:
    """The microphone, by PortAudio (Windows and macOS)."""

    def __init__(self, heard: Heard) -> None:
        import sounddevice

        def came(data: Any, _frames: int, _time: Any, _status: Any) -> None:
            heard(bytes(data), rate)

        rate, wrong = RATE, None
        for own in (False, True):  # a driver may refuse the model's rate: then its own, which the recogniser turns into that
            try:
                if own:
                    rate = int(sounddevice.query_devices(kind="input")["default_samplerate"])
                self._stream: Any = sounddevice.RawInputStream(samplerate=rate, channels=1, dtype="int16", blocksize=rate // 20,
                                                               callback=came)
                self._stream.start()
            except (sounddevice.PortAudioError, ValueError) as error:
                wrong = error
            else:
                return
        where = "Settings > Privacy & security > Microphone" if sys.platform == "win32" else \
            "System Settings > Privacy & Security > Microphone"
        raise Trouble(f"The microphone cannot be opened: {wrong}. See that one is connected, and that Blender may use it "
                      f"({where})")

    def close(self) -> None:
        self._stream.stop()
        self._stream.close()


class _File:
    """A WAV file in place of the microphone."""

    def __init__(self, path: str, heard: Heard) -> None:
        self._closed: threading.Event = threading.Event()
        threading.Thread(target=self._play, args=(path, heard), daemon=True).start()

    def _play(self, path: str, heard: Heard) -> None:
        with wave.open(path, "rb") as file:
            rate = file.getframerate()
            while not self._closed.wait(0.05):
                heard(file.readframes(rate // 20) or bytes(rate // 20 * 2), rate)

    def close(self) -> None:
        self._closed.set()


def microphone(heard: Heard, failed: Callable[[str], None]) -> Microphone:
    """
    Open the microphone the system uses.

    :raises Trouble: When there is none.
    """
    file = os.environ.get(FILE_VARIABLE)
    if file:
        return _File(file, heard)
    if sys.platform != "linux":
        return _SoundDevice(heard)
    for command in _RECORDERS:
        if shutil.which(command[0]) is not None:
            return Recorder(command, heard, failed)
    raise Trouble("There is no program to record with on this computer. On Ubuntu and Debian: sudo apt install pulseaudio-utils")


def cut(loudness: list[float], quiet: float) -> int:
    """
    How much of a speech to write down for good, so that the rest stays short; 0 while it is short.

    That is up to the middle of its last pause, or, when it goes on for long without one, to where it is quietest.

    :param loudness: How loud each twentieth of a second is.
    :param quiet: What is quieter than this is a pause.
    """
    first, pause, most = int(_SENTENCE[0] * 20), int(_SENTENCE[1] * 20), int(_PART * 20)
    end = min(len(loudness), most)
    while end > first:
        begin = end
        while begin > 0 and loudness[begin - 1] < quiet:
            begin -= 1
        # The pause at the end may still go on.
        if end - begin >= pause and (begin + end) // 2 >= first and end < len(loudness):
            return (begin + end) // 2
        end = min(begin, end - 1)
    if len(loudness) <= most:
        return 0
    return min(range(most // 2, most), key=lambda k: sum(
        weight * loud for weight, loud in zip((1, 2, 4, 2, 1), loudness[k - 2:k + 3], strict=False)))


class Listener:
    """Hears and writes down. ``tell`` is given what to answer."""

    def __init__(self, tell: Callable[..., None], load: Callable[[], Callable[[Any, int], str]]) -> None:
        """:param load: Gives the function that turns samples (-1 to 1, and their rate) into words."""
        self._tell: Callable[..., None] = tell
        self._load: Callable[[], Callable[[Any, int], str]] = load
        self._changed: threading.Condition = threading.Condition()
        self._microphone: Microphone | None = None
        self._sound: bytearray = bytearray()  # what is still to be written down
        self._rate: int = RATE
        self._texts: list[str] = []
        self._loudest: float = 0.0
        self._seconds: float = 0.0
        self._state: str = "IDLE"  # LISTENING, DONE (the rest is to be written down)
        self._told: float = 0.0
        self._go: int = 0  # counts, so what belongs to an earlier one is not told
        self._slow: float = math.inf  # seconds of sound that took longer than _QUICK
        threading.Thread(target=self._work, daemon=True).start()

    # What it is told, in the main thread.

    def listen(self) -> None:
        with self._changed:
            if self._state != "IDLE":
                return
            self._go += 1
            go = self._go
            self._sound.clear()
            self._texts.clear()
            self._loudest = self._seconds = 0.0
            self._slow = math.inf
            self._state = "LISTENING"
        try:
            opened = microphone(lambda data, rate: self._came(go, data, rate), lambda text: self._broke(go, text))
        except Trouble as error:
            self._broke(go, str(error))
            return
        self._microphone = opened

    def done(self) -> None:
        if self._state != "LISTENING":
            return
        time.sleep(_AFTER)
        self._close()
        with self._changed:
            if self._state == "LISTENING":
                self._state = "DONE"
                self._changed.notify_all()

    def drop(self) -> None:
        self._close()
        with self._changed:
            self._go += 1
            self._state = "IDLE"
            self._sound.clear()
        self._tell("DROPPED")

    def _close(self) -> None:
        microphone, self._microphone = self._microphone, None
        if microphone is not None:
            microphone.close()

    def _broke(self, go: int, message: str) -> None:
        with self._changed:
            if go != self._go or self._state != "LISTENING":
                return
            self._state = "IDLE"
            self._go += 1
        self._tell("PROBLEM", message=message)

    # What comes, in the microphone's thread.

    def _came(self, go: int, data: bytes, rate: int) -> None:
        loudest = _loudest(data)
        with self._changed:
            if go != self._go or self._state != "LISTENING":
                return
            self._rate = rate
            self._sound += data
            self._loudest = max(self._loudest, loudest)
            self._seconds += len(data) / 2 / rate
            over = self._seconds > LONGEST
            if over:
                self._state = "DONE"
            self._changed.notify_all()
        now = time.monotonic()
        if now - self._told > 0.08:
            self._told = now
            self._tell("LISTENING", level=round(min(1.0, loudest ** 0.5), 3))
        if over:  # not from in here: this is the thread it would wait for
            threading.Thread(target=self._close, daemon=True).start()

    # The writing down, in a thread of its own.

    def _work(self) -> None:
        try:
            write = self._load()
        except Exception as error:  # noqa: BLE001 (whatever it is, the person must learn of it)
            self._tell("PROBLEM", message=f"The listener does not run: {error}. Set it up again")
            os._exit(1)
        self._tell("READY")
        length = 0
        known = ("", 0)  # what was heard last, and in how much of the sound
        while True:
            with self._changed:
                # Half a second more to hear, or the end.
                while self._state == "IDLE" or (self._state == "LISTENING"
                                                and abs(len(self._sound) - length) < self._rate):
                    _ = self._changed.wait()
                    if self._state == "IDLE":
                        length, known = 0, ("", 0)
                go, rate, done = self._go, self._rate, self._state == "DONE"
                sound = bytes(self._sound)
                length = len(sound)
            seconds = length / 2 / rate
            at = self._part(sound, rate)
            if at:
                text = self._write(write, sound[:at], rate)
                with self._changed:
                    if go == self._go:
                        self._texts.append(text)
                        del self._sound[:at]
                    length, known = 0, ("", 0)
                continue
            if known[1] and _loudest(sound[known[1]:]) < _PAUSE * self._loudest:
                text = known[0]  # nothing was said since
            elif not done and seconds >= self._slow:
                continue
            else:
                text = self._write(write, sound, rate)
                known = (text, length)
            with self._changed:
                if go != self._go:
                    length, known = 0, ("", 0)
                    continue
                told = " ".join(filter(None, (*self._texts, text)))
                silent = self._loudest == 0.0
                if done:
                    self._state = "IDLE"
                    length, known = 0, ("", 0)
            if done and silent:
                self._tell("PROBLEM", message=_SILENT)
            elif done or told:
                self._tell("HEARD" if done else "WORDS", text=told)

    def _part(self, sound: bytes, rate: int) -> int:
        """How many bytes of ``sound`` to write down for good."""
        step = rate // 20 * 2
        if len(sound) < _SENTENCE[0] * rate * 2:
            return 0
        return cut([_loudest(sound[k:k + step]) for k in range(0, len(sound) - step + 1, step)], _PAUSE * self._loudest) * step

    def _write(self, write: Callable[[Any, int], str], sound: bytes, rate: int) -> str:
        import numpy as np

        samples = np.frombuffer(sound, dtype="<i2").astype(np.float32) / 32768.0
        loudest = float(np.abs(samples).max()) if len(samples) else 0.0
        if loudest < _QUIET or len(samples) < 0.15 * rate:
            return ""
        # A quiet microphone is made louder: the model hears a whisper worse.
        samples *= min(0.7 / loudest, 20.0)
        started = time.monotonic()
        text = write(np.concatenate([samples, np.zeros(int(0.3 * rate), dtype=np.float32)]), rate).strip()
        if time.monotonic() - started > _QUICK:
            self._slow = min(self._slow, len(samples) / rate)
        return text


def _loudest(sound: bytes) -> float:
    """How loud ``sound`` gets, 0 to 1."""
    return max(map(abs, memoryview(sound).cast("h")), default=0) / 32768


_SILENT = "The microphone gives no sound at all. " + {
    "darwin": "See that Blender may use it: System Settings > Privacy & Security > Microphone",
    "win32": "See that Blender may use it (Settings > Privacy & security > Microphone), and that it is not muted",
}.get(sys.platform, "See that it is not muted, and that the right one is chosen in the system's sound settings")


def _recogniser() -> Callable[[Any, int], str]:
    sys.path.insert(0, str(LISTENER.packages()))
    import sherpa_onnx

    model = {name: str(LISTENER.model(name)) for name in ("encoder", "decoder", "joiner", "tokens")}
    recogniser = sherpa_onnx.OfflineRecognizer.from_transducer(
        **model, model_type="nemo_transducer", num_threads=max(1, min(4, (os.cpu_count() or 2) // 2)))

    def write(samples: Any, rate: int) -> str:
        stream = recogniser.create_stream()
        stream.accept_waveform(rate, samples)
        recogniser.decode_stream(stream)
        return str(stream.result.text)

    return write


def _try() -> int:
    """See that it runs here: that the model hears silence as such, and the microphone's library loads."""
    write = _recogniser()
    import numpy as np

    _ = write(np.zeros(RATE, dtype=np.float32), RATE)
    if sys.platform != "linux":
        import sounddevice

        print(sounddevice.get_portaudio_version()[1])
    print("It runs.")
    return 0


def main(arguments: list[str]) -> int:
    if arguments == ["--try"]:
        return _try()
    lock = threading.Lock()
    # What the libraries print must not get between the answers.
    answers = os.fdopen(os.dup(1), "w", encoding="utf-8")
    _ = os.dup2(2, 1)

    def tell(what: str, **more: Any) -> None:
        with lock, contextlib.suppress(OSError, ValueError):  # nobody is there any more
            _ = answers.write(json.dumps({"is": what, **more}) + "\n")
            answers.flush()

    listener = Listener(tell, _recogniser)
    asked = {"LISTEN": listener.listen, "DONE": listener.done, "DROP": listener.drop}
    for line in sys.stdin:
        with contextlib.suppress(ValueError, KeyError, TypeError):
            asked[json.loads(line)["do"]]()
    listener.drop()
    answers.flush()
    os._exit(0)  # not after the model's threads


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
