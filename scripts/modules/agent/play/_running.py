# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Godot at work on a game: taking the project in, running it, and what is asked of it meanwhile, by files in the
project's own folder.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import os
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast, final

from ..export._shared import patiently, put
from ._build import GAME, Built, kept
from .godot import NO_WINDOW, Godot

__all__ = ("Running",)

#: How long (s) Godot may take to take a project in, and the game to be there.
_TAKES, _COMES = 900.0, 60.0
_count = itertools.count(1)


def _read(path: Path) -> dict[str, Any]:
    try:
        said = cast(object, json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return {}
    return cast("dict[str, Any]", said) if isinstance(said, dict) else {}


def _end(process: subprocess.Popen[bytes] | None, wait: float) -> None:
    """Have a program of ours that still runs end."""
    if process is None or process.poll() is not None:
        return
    process.terminate()
    with contextlib.suppress(subprocess.TimeoutExpired):
        _ = process.wait(wait)
        return
    process.kill()
    with contextlib.suppress(subprocess.TimeoutExpired):
        _ = process.wait(wait)


@final
class Running:
    """
    One game that was started from here.

    :ivar stage: ``IMPORTING``, ``STARTING``, ``PLAYING``, ``ENDED`` or ``FAILED``, and in words ``why`` that is.
    :ivar called: What the game calls each object.
    """

    def __init__(self, godot: Godot, built: Built, called: Mapping[str, str], *, seen: bool, holds: bool) -> None:
        self.godot, self.built, self.called = godot, built, dict(called)
        self.seen, self.holds = seen, holds
        self.stage, self.why = "IMPORTING", ""
        self.begun = time.monotonic()
        self._import: subprocess.Popen[bytes] | None = None
        self._game: subprocess.Popen[bytes] | None = None
        self.talk = kept(built.project) / "talk"
        self._heard = 0.0  # when the game last said how things stand
        self.take(built, called)

    @property
    def project(self) -> Path:
        return self.built.project

    @property
    def alive(self) -> bool:
        """Whether the game itself runs."""
        return self._game is not None and self._game.poll() is None

    @property
    def busy(self) -> bool:
        """Whether Godot is at something that ends by itself."""
        return self.stage in ("IMPORTING", "STARTING") or self._import is not None or self._late()

    def _late(self) -> bool:
        """Whether the game has yet to show what is new."""
        return (self.stage == "PLAYING" and self.alive and time.monotonic() - self.begun < _COMES
                and self.now().get("revision") != self.built.print)

    def _run(self, log: str, *arguments: str, headless: bool) -> subprocess.Popen[bytes]:
        path = kept(self.project) / log
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as out:
            return subprocess.Popen(
                [str(self.godot.path), *(("--headless",) if headless else ()), "--path", str(self.project), *arguments],
                stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, cwd=self.project,
                creationflags=NO_WINDOW if headless else 0)

    def take(self, built: Built, called: Mapping[str, str]) -> bool:
        """Have the game as it was built now; whether that changes anything."""
        self.built, self.called = built, dict(called)
        held = _read(kept(self.project) / "imported.json")
        if held.get("print") == built.print and held.get("godot") == list(self.godot.version) and self._taken_in():
            self._show()
            return False
        _end(self._import, 10.0)
        self.begun = time.monotonic()
        self._import = self._run("import.log", "--import", headless=True)
        if not self.alive:
            self.stage = "IMPORTING"
        return True

    def _taken_in(self) -> bool:
        """Whether Godot has made its own of the level."""
        folder = self.project / ".godot" / "imported"
        return folder.is_dir() and any(folder.glob(f"{self.built.name}.blenderlevel-*.scn"))

    def _show(self) -> None:
        """Tell the game that runs of what is new, or start it."""
        put(self.built.folder / "revision", self.built.print.encode())
        if self.alive:
            self.begun = time.monotonic()
            return
        self.talk.mkdir(parents=True, exist_ok=True)
        for file in ("ask.json", "answer.json", "now.json"):
            patiently((self.talk / file).unlink if (self.talk / file).exists() else lambda: None)
        self._game = self._run("game.log", f"res://{GAME}/play.tscn", "--", f"--level={self.built.name}",
                               f"--talk={self.talk.as_posix()}", *(("--holds=yes",) if self.holds else ()),
                               headless=not self.seen)
        self.stage, self.begun = "STARTING", time.monotonic()

    def _fail(self, why: str) -> None:
        self.stage, self.why = "FAILED", why
        _end(self._import, 5.0)
        _end(self._game, 5.0)
        self._import = None

    def _said(self, log: str) -> str:
        """The last error in a log, for whoever asks what went wrong."""
        try:
            lines = (kept(self.project) / log).read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return ""
        errors = [line.strip() for line in lines if "ERROR" in line and "status < 0" not in line]
        return f": {errors[-1]}" if errors else ""

    def step(self) -> None:
        """See how things go, and do what comes next. It takes no time to speak of."""
        if self._import is not None:
            code = self._import.poll()
            if code is None:
                if time.monotonic() - self.begun > _TAKES:
                    self._fail("Godot did not finish taking the scene in")
                return
            self._import = None
            if not self._taken_in():
                self._fail(f"Godot could not take the scene in{self._said('import.log')}")
                return
            put(kept(self.project) / "imported.json",
                json.dumps({"print": self.built.print, "godot": list(self.godot.version)}).encode())
            self._show()
            return
        if self._game is None or self.stage in ("ENDED", "FAILED"):
            return
        code = self._game.poll()
        if code is not None:
            if self.stage == "STARTING" or code not in (0, -15, 1):
                self._fail(f"the game ended by itself{self._said('game.log')}")
            else:
                self.stage, self.why = "ENDED", ""
        elif self.stage == "STARTING":
            if self.now().get("playing"):
                self.stage = "PLAYING"
            elif time.monotonic() - self.begun > _COMES:
                self._fail(f"the game does not answer{self._said('game.log')}")

    def wait(self, seconds: float) -> None:
        """Until it is played, or not to be."""
        until = time.monotonic() + seconds
        while self.busy and time.monotonic() < until:
            self.step()
            time.sleep(0.05)

    def silent(self) -> float:
        """How long ago (s) the game last said how things stand."""
        with contextlib.suppress(OSError):  # on Windows it is gone for a moment whenever it is replaced
            self._heard = (self.talk / "now.json").stat().st_mtime
        return time.time() - self._heard

    def now(self) -> dict[str, Any]:
        """How things stand in the game, as it last said; {} before it did."""
        return _read(self.talk / "now.json")

    def ask(self, do: str, within: float, about: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """
        Have the game do something.

        :param within: How long (s) to wait for the answer.
        :raises RuntimeError: When it does not run, or does not answer.
        """
        self.step()
        if not self.alive:
            raise RuntimeError("the game does not run: start it first")
        number = f"{os.getpid()}-{next(_count)}-{time.time_ns()}"
        # Gone before it is asked for: on Windows the game could not put an answer in the place of one that is being read.
        answer = self.talk / "answer.json"
        with contextlib.suppress(OSError):
            patiently(lambda: answer.unlink(missing_ok=True))
        put(self.talk / "ask.json", json.dumps({**(about or {}), "id": number, "do": do}).encode())
        begun = time.monotonic()
        # One that still says how things stand is slow, not stuck.
        while (gone := time.monotonic() - begun) < within or gone < 5.0 * within and self.silent() < 10.0:
            said = _read(answer)
            if said.get("id") == number:
                return said
            if not self.alive:
                self.step()
                raise RuntimeError("the game was closed")
            time.sleep(0.03)
        raise RuntimeError(f"the game did not answer in {gone:.0f} s, and last said how things stand {self.silent():.0f} s ago{self._said('game.log')}")

    def stop(self) -> None:
        """End it all."""
        if self.alive:
            with contextlib.suppress(RuntimeError):
                _ = self.ask("STOP", 1.5)
            if self._game is not None:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    _ = self._game.wait(3.0)
        _end(self._import, 5.0)
        _end(self._game, 5.0)
        self._import = None
        if self.stage != "FAILED":
            self.stage = "ENDED"
