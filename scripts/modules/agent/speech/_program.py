# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""The speaker's program (``agent_speaker.run``), started when there is something to say, and asked line by line."""

from __future__ import annotations

__all__ = ("Unready", "ask", "end", "hear", "tell")

import atexit
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

_WAIT = 180.0  # seconds for an answer: the first one loads the model


class Unready(RuntimeError):
    """The speaker cannot be used: it is not set up, or does not run here."""


class _Program:
    def __init__(self) -> None:
        import agent_speaker
        from agent_speaker.setup import SPEAKER

        missing = SPEAKER.check()
        if missing is not None:
            raise Unready(missing)
        modules = Path(agent_speaker.__file__).resolve().parents[1]
        environment = {name: value for name, value in os.environ.items() if name not in ("PYTHONPATH", "PYTHONHOME")}
        environment |= {"PYTHONPATH": str(modules), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"}
        try:
            self.process: subprocess.Popen[str] = subprocess.Popen(
                [SPEAKER.python(), "-m", "agent_speaker.run"], cwd=SPEAKER.home(), env=environment, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8", errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0)
        except OSError as error:
            raise Unready(f"the speaker does not start: {error}") from error
        self.heard: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self.others: list[dict[str, Any]] = []  # answers to something else, until that is asked for
        self.complaints: list[str] = []
        for reads in (self._read, self._complain):
            threading.Thread(target=reads, daemon=True).start()

    def _read(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            try:
                self.heard.put(json.loads(line))
            except ValueError:
                continue
        self.heard.put(None)

    def _complain(self) -> None:
        assert self.process.stderr is not None
        for line in self.process.stderr:
            self.complaints = [*self.complaints[-9:], line.strip()]


_now: _Program | None = None
_last = 0


def _running() -> _Program:
    global _now
    if _now is None or _now.process.poll() is not None:
        _now = _Program()
    return _now


def tell(what: str, **more: Any) -> int:
    """
    Tell it something, starting it when it does not run; the number its answers have.

    :raises Unready: When it cannot be started.
    """
    global _last
    _last += 1
    text = json.dumps({"do": what, "id": _last, **more}) + "\n"
    for again in (True, False):
        program = _running()
        assert program.process.stdin is not None
        try:
            _ = program.process.stdin.write(text)
            program.process.stdin.flush()
        except OSError:  # it ended by itself just now
            end()
            if not again:
                raise Unready("the speaker stops as soon as it is started") from None
        else:
            break
    return _last


def hear(number: int, wait: float = 0.0) -> dict[str, Any] | None:
    """
    An answer to what has this number, or None when there is none yet.

    :raises RuntimeError: When it has stopped.
    """
    program = _now
    until = time.monotonic() + wait
    for held in () if program is None else program.others:
        if held.get("id") == number:
            assert program is not None
            program.others.remove(held)
            return held
    while program is not None:
        try:
            said = program.heard.get(timeout=max(until - time.monotonic(), 0.0)) if wait else program.heard.get_nowait()
        except queue.Empty:
            return None
        if said is None:
            told = program.complaints[-1:]
            end()
            raise RuntimeError("the speaker has stopped" + (f": {told[0]}" if told else ""))
        if said.get("id") == number:
            return said
        program.others = [*program.others[-99:], said]
    raise RuntimeError("the speaker has stopped")


def ask(what: str, **more: Any) -> dict[str, Any]:
    """
    Tell it something and wait for the answer.

    :raises Unready: When it cannot be started.
    :raises RuntimeError: When it cannot do that, and why.
    """
    said = hear(tell(what, **more), _WAIT)
    if said is None:
        end()
        raise RuntimeError("the speaker did not answer in time")
    if said["is"] == "PROBLEM":
        raise RuntimeError(str(said.get("message", "")))
    return said


def end() -> None:
    """Put the speaker away."""
    global _now
    program, _now = _now, None
    if program is not None:
        program.process.kill()
        _ = program.process.wait()


_ = atexit.register(end)
