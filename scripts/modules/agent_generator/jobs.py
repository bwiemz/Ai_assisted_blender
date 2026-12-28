# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
A generation, or a setup, as a folder: its state in ``job.json``, written whole or not at all, and
a process that works on it, which holds a lock on ``alive.lock`` for as long as it lives (stdlib
only).

Any process can read a job. Only its own process writes it, once started, so there is nothing to
merge; one that died without saying so is told by its lock being free.
"""

from __future__ import annotations

__all__ = ("ENDED", "Cancelled", "Worker", "cancel", "create", "find", "read", "recent", "spawn", "write")

import contextlib
import json
import os
import re
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Generator, Mapping
from pathlib import Path
from types import FrameType
from typing import Any, NoReturn, TypeVar, cast

from agent_labels import locks

from . import places

T = TypeVar("T")

#: States a job does not leave.
ENDED = frozenset(("DONE", "FAILED", "CANCELLED"))
_ID = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{6}")
#: Seconds a new job's process may take to take its lock.
_START_WAIT = 30.0


class Cancelled(BaseException):
    """Raised in a job's process when it is told to stop."""


def write(folder: Path, state: Mapping[str, Any]) -> None:
    """Replace the folder's ``job.json``, so a reader sees the old one or the new one."""
    new = folder / f"job.json.{os.getpid()}"
    _ = new.write_text(json.dumps(state, indent=1), encoding="utf-8")
    _patiently(lambda: new.replace(folder / "job.json"))


def _patiently(what: Callable[[], T]) -> T:
    """``what()``, tried again for a moment on Windows, which refuses a file somebody else has open just then."""
    for _ in range(50 if sys.platform == "win32" else 0):
        try:
            return what()
        except PermissionError:
            time.sleep(0.01)
    return what()


def _alive(folder: Path) -> bool:
    try:
        fd = os.open(folder / "alive.lock", os.O_RDWR)
    except FileNotFoundError:
        return False
    try:
        if not locks.lock(fd, shared=True):
            return True
        locks.unlock(fd)
        return False
    finally:
        os.close(fd)


def read(folder: Path) -> dict[str, Any]:
    """
    The job's state, with ``folder``, and ``FAILED`` for one whose process is gone.

    :raises ValueError: When the folder holds no job.
    """
    def held() -> dict[str, Any]:
        try:
            state = json.loads(_patiently(lambda: (folder / "job.json").read_text(encoding="utf-8")))
        except (OSError, ValueError) as error:
            raise ValueError(f"no job in {folder}: {error}") from None
        if not isinstance(state, dict):
            raise ValueError(f"no job in {folder}")  # noqa: TRY004 (the file's content, not an argument)
        return cast("dict[str, Any]", state)

    state = held()
    waiting = state["state"] == "QUEUED" and time.time() - float(state["created"]) < _START_WAIT
    if state["state"] not in ENDED and not waiting and not _alive(folder):
        state = held()  # it may have ended between the two looks
        if state["state"] not in ENDED:
            state.update(state="FAILED", error="its process stopped without saying why (the computer restarted, or "
                                               f"it ran out of memory); its log is {folder / 'log.txt'}")
    return {**state, "folder": str(folder)}


def create(options: Mapping[str, Any], *, where: Path | None = None) -> Path:
    """A new job's folder, in ``where`` (the generated models' folder), its state ``QUEUED``."""
    job = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    folder = (where or places.jobs()) / job
    folder.mkdir(parents=True)
    write(folder, {"id": job, "state": "QUEUED", "progress": 0.0, "message": "Starting", "created": time.time(),
                   "options": dict(options)})
    return folder


def find(job: object, *, where: Path | None = None, what: str = "generation") -> Path:
    """
    The folder of the job with this id.

    :param where: The folder the jobs are in (the generated models').
    :param what: What to call one in an error.
    :raises TypeError: For an id that is not text.
    :raises ValueError: For an id there is no job of.
    """
    if not isinstance(job, str):
        raise TypeError(f"job must be a job's id, not {type(job).__name__}")
    folder = (where or places.jobs()) / job
    if not _ID.fullmatch(job) or not (folder / "job.json").is_file():
        known = [folder.name for folder in _folders(where)[:3]]
        raise ValueError(f"no {what} {job!r}" + (f"; the latest are {', '.join(known)}" if known else ""))
    return folder


def _folders(where: Path | None) -> list[Path]:
    """Every job's folder, newest first."""
    where = where or places.jobs()
    if not where.is_dir():
        return []
    return sorted((folder for folder in where.iterdir()
                   if _ID.fullmatch(folder.name) and (folder / "job.json").is_file()), reverse=True)


def recent(limit: int | None = None, *, where: Path | None = None) -> list[dict[str, Any]]:
    """The states of the latest ``limit`` jobs (in ``where``), newest first."""
    found: list[dict[str, Any]] = []
    for folder in _folders(where)[:limit]:
        with contextlib.suppress(ValueError):  # deleted, or damaged, since it was listed
            found.append(read(folder))
    return found


def spawn(module: str, folder: Path, *arguments: str, python: str | None = None, package: str = "agent_generator") -> int:
    """
    Run ``python -m <package>.<module> <folder>`` in a session of its own, so it goes on when this
    process ends, with what it prints in the folder's ``log.txt``.

    :param package: The package, beside this one, the module is in.
    :returns: Its process id.
    """
    environment = {name: value for name, value in os.environ.items() if name not in ("PYTHONPATH", "PYTHONHOME")}
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    environment["PYTHONDONTWRITEBYTECODE"] = "1"  # an installed Blender's folder is not ours to write to
    with (folder / "log.txt").open("ab") as log:
        process = subprocess.Popen([python or sys.executable, "-m", f"{package}.{module}", str(folder), *arguments],
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=environment,
                                   cwd=folder, start_new_session=True, creationflags=_NO_WINDOW)
    _CHILDREN[process.pid] = process
    return process.pid


#: For Windows, which gives a console program started from a window one of its own.
_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0  # CREATE_NO_WINDOW
#: Processes this one started, reaped by ``_reap`` once they end.
_CHILDREN: dict[int, subprocess.Popen[bytes]] = {}


def _reap() -> None:
    for pid, process in list(_CHILDREN.items()):
        if process.poll() is not None:
            del _CHILDREN[pid]


def cancel(folder: Path, *, wait: float = 15.0) -> dict[str, Any]:
    """Stop the job's process and wait for it to say so; a job that ended is left as it is."""
    deadline = time.monotonic() + wait
    asked = False
    while True:
        _reap()
        state = read(folder)
        if state["state"] in ENDED or time.monotonic() > deadline:
            return state
        if not asked and state.get("pid") and _alive(folder):  # locked: the id is still that process's
            if sys.platform == "win32":
                return _end(folder, state, deadline)
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(state["pid"]), signal.SIGTERM)
            asked = True
        time.sleep(0.05)


def _end(folder: Path, state: dict[str, Any], deadline: float) -> dict[str, Any]:
    """On Windows, where a process cannot be asked to stop: end it and what it started, and say so for it."""
    _ = subprocess.run(["taskkill", "/T", "/F", "/PID", str(int(state["pid"]))], check=False, creationflags=_NO_WINDOW,
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    while _alive(folder):
        if time.monotonic() > deadline:
            return read(folder)
        time.sleep(0.05)
    held = json.loads(_patiently(lambda: (folder / "job.json").read_text(encoding="utf-8")))
    if held["state"] not in ENDED:  # it may have been done just before
        held.update(state="CANCELLED", message="Cancelled")
        _ = held.pop("pid", None)
        write(folder, held)
    return read(folder)


class Worker:
    """A job's own process, writing its state."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.state = read(folder)
        del self.state["folder"]
        self.options: dict[str, Any] = self.state["options"]
        #: What it says once it is done.
        self.done: str = "Done"
        self._written = 0.0

    def say(self, message: str | None = None, progress: float | None = None, **more: Any) -> None:
        """Record where the job is; an unchanged message at most twice a second."""
        new = message is not None and message != self.state.get("message")
        if message is not None:
            self.state["message"] = message
        if progress is not None:  # never back: a coarse guess gives way to a better one
            self.state["progress"] = round(max(float(self.state["progress"]), min(1.0, progress)), 4)
        self.state.update(more)
        if new:
            print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)
        if new or more or time.monotonic() - self._written > 0.5:
            write(self.folder, self.state)
            self._written = time.monotonic()

    @contextlib.contextmanager
    def working(self) -> Generator[None]:
        """
        Hold the job for the ``with`` block, and end it: ``DONE``, ``CANCELLED`` when told to stop
        (SIGTERM or SIGINT), or ``FAILED`` with the error.
        """
        def stop(_signal: int, _frame: FrameType | None) -> NoReturn:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)  # once: the way out must not be interrupted
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            raise Cancelled

        fd = os.open(self.folder / "alive.lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            if not locks.lock(fd):
                raise RuntimeError(f"another process works on {self.folder}")
            started = time.monotonic()
            signal.signal(signal.SIGTERM, stop)
            signal.signal(signal.SIGINT, stop)
            try:
                self.say(state="RUNNING", pid=os.getpid(), started=time.time())
                yield
                end: dict[str, Any] = {"state": "DONE", "progress": 1.0, "message": self.done}
            except Cancelled:
                end = {"state": "CANCELLED", "message": "Cancelled"}
            except Exception as error:  # noqa: BLE001 (whatever it is, the job's reader must learn of it)
                import traceback

                traceback.print_exc()
                end = {"state": "FAILED", "message": "Failed", "error": str(error) or type(error).__name__}
            self.state.update(end, seconds=round(time.monotonic() - started, 1))
            _ = self.state.pop("pid", None)
            write(self.folder, self.state)
        finally:
            os.close(fd)
