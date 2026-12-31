# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Put a program that works beside Blender on this computer, once: its Python packages, each checked
against the digests in its ``requirements.txt``, and its model files (``models.json``), checked
against theirs (stdlib only).

The pip that comes inside Python installs them, into a folder of their own: nothing has to be
installed first and nothing else on the computer changes. Nothing is downloaded before the person
says so, from a panel in Blender or in a terminal, ``python3 <the program's package> setup``. A
setup that was stopped goes on where it was.

The body tracker (``agent_tracker``), the listener (``agent_listener``) and the speaker (``agent_speaker``) are such programs.
"""

from __future__ import annotations

__all__ = ("Helper",)

import concurrent.futures
import contextlib
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from . import download, jobs

#: Python versions the packages are published for.
_PYTHONS = ((3, 12), (3, 13), (3, 14))


@dataclass(frozen=True)
class Helper:
    """A program beside Blender: what it is called, what it needs, and its setup."""

    #: The Python package it is, beside this one, with its ``requirements.txt`` and ``models.json``.
    package: str
    #: What to call it, such as "the body tracker".
    name: str
    #: The folder for its packages and models.
    home: Callable[[], Path]
    #: Where the person says yes to its download.
    asked_in: str
    #: The processors it runs on, by ``sys.platform``.
    machines: Mapping[str, Sequence[str]]
    #: The same in words, when this computer is none of them.
    runs_on: str
    #: What its packages weigh to download and once unpacked, in bytes, roughly.
    packed: int
    unpacked: int
    #: On Linux: what to install when a library of the system's is missing.
    libraries: str = ""
    #: What it leaves alone when it is removed, in words.
    keeps: str = ""

    @property
    def _here(self) -> Path:
        return Path(__file__).resolve().parents[1] / self.package

    def command(self) -> str:
        """What to type in a terminal to set it up."""
        return f"python3 {self._here} setup"

    def packages(self) -> Path:
        """The folder its Python packages are in."""
        return self.home() / "packages"

    def models(self) -> Path:
        """The folder its model files are in."""
        return self.home() / "models"

    def folder(self) -> Path:
        """The folder of its setup, a job (``jobs``)."""
        return self.home() / "setup"

    def listed(self) -> dict[str, Any]:
        """What ``models.json`` says: its ``files`` and the ``licences`` they and its packages come under."""
        return cast("dict[str, Any]", json.loads((self._here / "models.json").read_text(encoding="utf-8")))

    def licences(self) -> list[dict[str, Any]]:
        """The licences it comes under: each with ``title``, ``url`` and ``covers``."""
        listed = self.listed()
        return [{"id": name, **licence,
                 "covers": [*licence.get("covers", ()), *dict.fromkeys(entry["what"] for entry in listed["files"].values()
                                                                       if entry["licence"] == name)]}
                for name, licence in listed["licences"].items()]

    def unsupported(self) -> str | None:
        """Why it cannot be set up on this system, in words; None where it can."""
        if platform.machine().lower() not in self.machines.get(sys.platform, ()):
            return f"{self.name} runs on {self.runs_on}"
        return None

    def receipt(self) -> dict[str, Any]:
        """What the setup wrote when it was done; empty before that."""
        try:
            held = json.loads((self.home() / "installed.json").read_text(encoding="utf-8"))
            return cast("dict[str, Any]", held) if isinstance(held, dict) else {}
        except (OSError, ValueError):
            return {}

    def lock_digest(self) -> str:
        # Line ends apart: a checkout on Windows may have other ones.
        text = (self._here / "requirements.txt").read_text(encoding="utf-8")
        return hashlib.sha256(text.encode()).hexdigest()

    def model(self, key: str) -> Path:
        """A model file, by its key in ``models.json``."""
        return self.models() / str(self.listed()["files"][key]["file"])

    def _in_place(self, entry: dict[str, Any]) -> bool:
        """Whether a model file is there, whole: its size and date are those it had when checked."""
        path = self.models() / entry["file"]
        try:
            found = path.stat()
        except OSError:
            return False
        return self.receipt().get("checked", {}).get(entry["file"]) == [entry["sha256"], found.st_size, found.st_mtime_ns]

    def check(self) -> str | None:
        """None when it can be used, else what is missing, in words."""
        reason = self.unsupported()
        if reason is not None:
            return reason
        receipt = self.receipt()
        if not receipt:
            return f"{self.name} is not set up on this computer yet"
        if receipt.get("lock") != self.lock_digest() or not Path(str(receipt.get("python", ""))).is_file():
            return f"{self.name} is from another version of this Blender: run its setup again to update it"
        if not self.packages().is_dir() or not all(self._in_place(entry) for entry in self.listed()["files"].values()):
            return f"some of {self.name}'s files are missing: run its setup again"
        return None

    def needed(self) -> dict[str, int]:
        """Bytes a setup has still to ``download`` and the free ``disk`` it needs."""
        packages = self.receipt().get("lock") != self.lock_digest() or not self.packages().is_dir()
        models = sum(int(entry["size"]) for entry in self.listed()["files"].values() if not self._in_place(entry))
        return {"download": models + (self.packed if packages else 0), "disk": models + (self.unpacked if packages else 0)}

    def state(self) -> dict[str, Any] | None:
        """The state of the setup that runs, or of the last one; None before the first."""
        return jobs.read(self.folder()) if (self.folder() / "job.json").is_file() else None

    def python(self) -> str:
        """
        The Python to set up and run it with: Blender's own, which is always there.

        :raises RuntimeError: When neither it nor another of a version the packages are for is found.
        """
        name = "python.exe" if sys.platform == "win32" else f"bin/python{sys.version_info[0]}.{sys.version_info[1]}"
        own = [Path(sys.executable), Path(sys.prefix) / name, Path(sys.prefix) / "bin" / "python.exe",
               Path(sys.base_prefix) / name]
        if sys.version_info[:2] in _PYTHONS:
            for path in own:
                if path.name.lower().startswith("python") and path.is_file():
                    return str(path)
        for version in _PYTHONS:
            found = shutil.which(f"python{version[0]}.{version[1]}")
            if found is not None:
                return found
        raise RuntimeError(f"{self.name} needs a Python " + ", ".join(f"{a}.{b}" for a, b in _PYTHONS)
                           + ", and none was found")

    def start(self, *, agreed: bool = False) -> dict[str, Any]:
        """
        Start the setup in the background and return its state; one that runs already goes on.

        :param agreed: That the person has said to download it, having been shown ``licences()``.
        :raises PermissionError: Without that.
        :raises RuntimeError: On a system it does not run on (``unsupported``).
        """
        reason = self.unsupported()
        if reason is not None:
            raise RuntimeError(reason)
        if not agreed:
            raise PermissionError(f"the setup needs the person's yes, given in {self.asked_in} or in a terminal")
        running = self.state()
        if running is not None and running["state"] not in jobs.ENDED:
            return running
        folder = self.folder()
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "log.txt").unlink(missing_ok=True)
        jobs.write(folder, {"id": "setup", "state": "QUEUED", "progress": 0.0, "message": "Starting", "created": time.time(),
                            "options": {"agreed": {"date": time.strftime("%Y-%m-%d"),
                                                   "licences": [entry["id"] for entry in self.licences()]}}})
        _ = jobs.spawn("setup", folder, python=self.python(), package=self.package)
        return jobs.read(folder)

    # -----------------------------------------------------------------------------------------
    # The setup itself, in its own process

    def install(self, worker: jobs.Worker, start: float, end: float) -> None:
        """The packages into a new folder, which takes the old one's place once they are all there."""
        new = self.home() / "packages.new"
        lock = self._here / "requirements.txt"
        shutil.rmtree(new, ignore_errors=True)
        command = [sys.executable, "-I", str(self._pip()), "install", "--no-input", "--disable-pip-version-check", "--no-deps",
                   "--require-hashes", "--only-binary", ":all:", "--no-compile", "--no-warn-conflicts", "--root-user-action",
                   "ignore", "--progress-bar", "off", "--target", str(new), "--requirement", str(lock)]
        print("$", " ".join(command), flush=True)
        names = sum(line[:1].isalpha() for line in lock.read_text(encoding="utf-8").splitlines())
        environment = {name: value for name, value in os.environ.items() if not name.startswith("PYTHON")}
        said: list[str] = []
        with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              env=environment, encoding="utf-8", errors="replace") as process:
            assert process.stdout is not None
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    said.append(line.strip())
                    had = sum(text.startswith("Collecting ") for text in said)
                    worker.say("Installing its packages", start + (end - start) * 0.9 * min(1.0, had / max(1, names)))
            except BaseException:
                process.kill()
                raise
        if process.returncode:
            errors = [text for text in said if text.startswith("ERROR")] or said[-2:]
            raise RuntimeError(f"its packages could not be installed: {' '.join(errors)[-400:]}")
        shutil.rmtree(self.packages(), ignore_errors=True)
        _ = new.replace(self.packages())
        worker.say(progress=end)

    def _pip(self) -> Path:
        """The pip this Python carries, as the one file it is, which runs without being installed."""
        import ensurepip

        found = sorted((Path(ensurepip.__file__).parent / "_bundled").glob("pip-*.whl"))
        if not found:
            raise RuntimeError(f"{sys.executable} comes without pip (its ensurepip has none), which installs {self.name}")
        return found[-1] / "pip"

    def _download(self, worker: jobs.Worker, start: float, end: float) -> dict[str, list[Any]]:
        entries = list(self.listed()["files"].values())
        total, held, lock, stop = sum(int(entry["size"]) for entry in entries), [0], threading.Lock(), threading.Event()

        def count(size: int) -> None:
            with lock:
                held[0] += size

        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            waiting = {pool.submit(download.fetch, entry["url"], self.models() / entry["file"], size=int(entry["size"]),
                                   sha256=entry["sha256"], what=entry["what"], count=count, stop=stop) for entry in entries}
            try:
                while waiting:
                    done, waiting = concurrent.futures.wait(waiting, 0.2, concurrent.futures.FIRST_EXCEPTION)
                    for finished in done:
                        finished.result()
                    worker.say("Downloading the models", start + (end - start) * held[0] / max(1, total))
            finally:
                stop.set()
        checked: dict[str, list[Any]] = {}
        for entry in entries:
            found = (self.models() / entry["file"]).stat()
            checked[entry["file"]] = [entry["sha256"], found.st_size, found.st_mtime_ns]
        return checked

    def try_out(self) -> None:
        """
        Load it, in a process of its own, as it will be.

        :raises RuntimeError: With what is missing on this system when it does not run.
        """
        with tempfile.TemporaryFile() as said:
            done = subprocess.run([sys.executable, "-m", f"{self.package}.run", "--try"], stdin=subprocess.DEVNULL,
                                  stdout=said, stderr=subprocess.STDOUT, check=False, timeout=300.0)
            _ = said.seek(0)
            text = said.read().decode("utf-8", "replace").strip()
        print(text, flush=True)
        if done.returncode == 0:
            return
        last = text.splitlines()[-1] if text else f"it stopped with code {done.returncode}"
        if self.libraries and sys.platform == "linux" and "cannot open shared object file" in last:
            library = last.split("cannot open", maxsplit=1)[0].split(":")[-2].strip()
            raise RuntimeError(f"it needs the system's {library}, which is not installed; on Ubuntu and Debian: sudo apt "
                               f"install {self.libraries}. Then run the setup again")
        raise RuntimeError(f"it was installed but does not run: {last[-300:]}")

    def main(self, folder: Path) -> int:
        """Do the setup whose job is in ``folder``; 0 when it is done."""
        worker = jobs.Worker(folder)
        with worker.working():
            reason = self.unsupported()
            if reason is not None:
                raise RuntimeError(reason)
            need, free = self.needed(), shutil.disk_usage(self.home()).free
            if free < need["disk"]:
                raise RuntimeError(f"not enough space on the disk: {need['disk'] / 1e6:.0f} MB is needed in {self.home()} and "
                                   f"{free / 1e6:.0f} MB is free")
            # Of the time it takes, what the packages are of the download.
            share = 0.02 + 0.88 * self.packed / (self.packed + sum(int(entry["size"]) for entry in self.listed()["files"].values()))
            if self.receipt().get("lock") != self.lock_digest() or not self.packages().is_dir():
                with contextlib.suppress(FileNotFoundError):
                    (self.home() / "installed.json").unlink()  # until it is whole again
                worker.say("Installing its packages", 0.02)
                self.install(worker, 0.02, share)
            checked = self._download(worker, share, 0.9)
            worker.say("Trying it out", 0.92)
            self.try_out()
            new = self.home() / "installed.json.new"
            _ = new.write_text(json.dumps({"lock": self.lock_digest(), "python": sys.executable, "checked": checked,
                                           "agreed": worker.options["agreed"]}, indent=1), encoding="utf-8")
            _ = new.replace(self.home() / "installed.json")
        return 0 if worker.state["state"] == "DONE" else 1

    def terminal(self, arguments: Sequence[str] | None = None, *, takes: Callable[[], Path] | None = None) -> int:
        """
        ``python3 <the program's package> setup|status|remove``.

        :param takes: The folder of what it made, listed by ``status``.
        """
        import argparse

        parser = argparse.ArgumentParser(prog=self.package, description=f"BlenderAgent's helper programs: {self.name}.")
        _ = parser.add_argument("action", choices=("setup", "status", "remove"))
        action = str(parser.parse_args(arguments).action)
        missing = self.check()
        there = f"{self.name[0].upper()}{self.name[1:]} is set up."

        def yes(question: str) -> bool:
            try:
                return input(question).strip().lower() in ("y", "yes")
            except EOFError:
                return False

        if action == "status":
            print(missing[0].upper() + missing[1:] if missing else there)
            for take in jobs.recent(10, where=takes()) if takes is not None else ():
                print(f"{take['id']}  {take['state']:<9} {take['options'].get('name', '')}  {take.get('error', '')}")
            return 0 if missing is None else 1
        running = self.state()
        if action == "remove":
            if not self.home().is_dir():
                print("There is nothing to remove.")
                return 0
            if running is not None and running["state"] not in jobs.ENDED:
                print("A setup is running: stop it first.")
                return 1
            if not yes(f"Delete {self.home()}, {self.name} and its models? [y/N] "):
                return 1
            shutil.rmtree(self.home())
            print(f"Removed.{self.keeps and ' ' + self.keeps}")
            return 0
        if missing is None:
            print(there)
            return 0
        size = self.needed()
        print(f"{self.name[0].upper()}{self.name[1:]} goes to {self.home()}: about {size['download'] / 1e6:.0f} MB to download, "
              f"{size['disk'] / 1e6:.0f} MB on the disk.")
        for licence in self.licences():
            print(f"{licence['title']} ({licence['url']}): {', '.join(licence['covers'])}")
        if not yes("Download it? [y/N] "):
            print("Nothing was downloaded.")
            return 1
        now = self.start(agreed=True)
        try:
            while now["state"] not in jobs.ENDED:
                print(f"\r{now['progress']:4.0%}  {now['message']}".ljust(78), end="", flush=True)
                time.sleep(0.3)
                now = jobs.read(self.folder())
        except KeyboardInterrupt:
            now = jobs.cancel(self.folder())
        print(f"\r{now['message']}{': ' + str(now['error']) if now.get('error') else ''}".ljust(78))
        return 0 if now["state"] == "DONE" else 1
