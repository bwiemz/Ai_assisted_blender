# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Put the tracker on this computer, once: its Python packages, each checked against the digests in
``requirements.txt``, and its two model files (``models.json``), checked against theirs (stdlib
only).

The pip that comes inside Python installs them, into a folder of their own: nothing has to be
installed first and nothing else on the computer changes. Nothing is downloaded before the person
says so, from the panel in Blender or here in a terminal, ``python3 <this package's folder>
setup``. A setup that was stopped goes on where it was.
"""

from __future__ import annotations

__all__ = ("check", "licences", "main", "model", "needed", "python", "start", "state", "unsupported")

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
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from agent_generator import download, jobs

from . import places

_HERE = Path(__file__).resolve().parent
#: Its packages: what they weigh to download and once unpacked, in bytes, roughly.
_PACKAGES = 130_000_000
_UNPACKED = 380_000_000
#: Python versions the packages are published for.
_PYTHONS = ((3, 12), (3, 13), (3, 14))


def _listed() -> dict[str, Any]:
    return cast("dict[str, Any]", json.loads((_HERE / "models.json").read_text(encoding="utf-8")))


def licences() -> list[dict[str, Any]]:
    """The licences it comes under: each with ``title``, ``url`` and ``covers``."""
    listed = _listed()
    found = [{"id": name, **licence, "covers": [entry["what"] for entry in listed["files"].values()
                                                if entry["licence"] == name]}
             for name, licence in listed["licences"].items()]
    found[0]["covers"] = ["MediaPipe", "OpenCV", *found[0]["covers"]]
    return found


def unsupported() -> str | None:
    """Why the tracker cannot be set up on this system, in words; None where it can."""
    machine = platform.machine().lower()
    if machine not in {"linux": ("x86_64",), "win32": ("amd64",), "darwin": ("arm64",)}.get(sys.platform, ()):
        return "the body tracker runs on 64-bit Intel and AMD computers with Linux or Windows, and on Macs with an " \
               "Apple processor"
    return None


def _receipt() -> dict[str, Any]:
    """What ``setup`` wrote when it was done; empty before that."""
    try:
        held = json.loads((places.home() / "installed.json").read_text(encoding="utf-8"))
        return cast("dict[str, Any]", held) if isinstance(held, dict) else {}
    except (OSError, ValueError):
        return {}


def _lock_digest() -> str:
    # Line ends apart: a checkout on Windows may have other ones.
    text = (_HERE / "requirements.txt").read_text(encoding="utf-8")
    return hashlib.sha256(text.encode()).hexdigest()


def model(quality: str) -> Path:
    """The model file for ``best`` or ``fast`` tracking."""
    return places.models() / str(_listed()["files"][quality]["file"])


def _in_place(entry: dict[str, Any]) -> bool:
    """Whether a model file is there, whole: its size and date are those it had when checked."""
    path = places.models() / entry["file"]
    try:
        found = path.stat()
    except OSError:
        return False
    return _receipt().get("checked", {}).get(entry["file"]) == [entry["sha256"], found.st_size, found.st_mtime_ns]


def check() -> str | None:
    """None when a video can be tracked, else what is missing, in words."""
    reason = unsupported()
    if reason is not None:
        return reason
    receipt = _receipt()
    if not receipt:
        return "the body tracker is not set up on this computer yet"
    if receipt.get("lock") != _lock_digest() or not Path(str(receipt.get("python", ""))).is_file():
        return "the body tracker is from another version of this Blender: run its setup again to update it"
    if not places.packages().is_dir() or not all(_in_place(entry) for entry in _listed()["files"].values()):
        return "some of the body tracker's files are missing: run its setup again"
    return None


def needed() -> dict[str, int]:
    """Bytes a setup has still to ``download`` and the free ``disk`` it needs."""
    packages = _receipt().get("lock") != _lock_digest() or not places.packages().is_dir()
    models = sum(int(entry["size"]) for entry in _listed()["files"].values() if not _in_place(entry))
    return {"download": models + (_PACKAGES if packages else 0), "disk": models + (_UNPACKED if packages else 0)}


def _folder() -> Path:
    return places.home() / "setup"


def state() -> dict[str, Any] | None:
    """The state of the setup that runs, or of the last one; None before the first."""
    return jobs.read(_folder()) if (_folder() / "job.json").is_file() else None


def python() -> str:
    """
    The Python to set up and run the tracker with: Blender's own, which is always there.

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
    raise RuntimeError("the body tracker needs a Python " + ", ".join(f"{a}.{b}" for a, b in _PYTHONS)
                       + ", and none was found")


def start(*, agreed: bool = False) -> dict[str, Any]:
    """
    Start the setup in the background and return its state; one that runs already goes on.

    :param agreed: That the person has said to download it, having been shown ``licences()``.
    :raises PermissionError: Without that.
    :raises RuntimeError: On a system it does not run on (``unsupported``).
    """
    reason = unsupported()
    if reason is not None:
        raise RuntimeError(reason)
    if not agreed:
        raise PermissionError("the setup needs the person's yes, given in Blender's Movement from a Video panel or in "
                              "a terminal")
    running = state()
    if running is not None and running["state"] not in jobs.ENDED:
        return running
    folder = _folder()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "log.txt").unlink(missing_ok=True)
    jobs.write(folder, {"id": "setup", "state": "QUEUED", "progress": 0.0, "message": "Starting", "created": time.time(),
                        "options": {"agreed": {"date": time.strftime("%Y-%m-%d"),
                                               "licences": [entry["id"] for entry in licences()]}}})
    _ = jobs.spawn("setup", folder, python=python(), package="agent_tracker")
    return jobs.read(folder)


# ---------------------------------------------------------------------------------------------
# The setup itself, in its own process

def _pip() -> Path:
    """The pip this Python carries, as the one file it is, which runs without being installed."""
    import ensurepip

    found = sorted((Path(ensurepip.__file__).parent / "_bundled").glob("pip-*.whl"))
    if not found:
        raise RuntimeError(f"{sys.executable} comes without pip (its ensurepip has none), which installs the tracker")
    return found[-1] / "pip"


def _install(worker: jobs.Worker, start: float, end: float) -> None:
    """The packages into a new folder, which takes the old one's place once they are all there."""
    new = places.home() / "packages.new"
    shutil.rmtree(new, ignore_errors=True)
    command = [sys.executable, "-I", str(_pip()), "install", "--no-input", "--disable-pip-version-check", "--no-deps",
               "--require-hashes", "--only-binary", ":all:", "--no-compile", "--no-warn-conflicts", "--root-user-action",
               "ignore", "--progress-bar", "off", "--target", str(new), "--requirement", str(_HERE / "requirements.txt")]
    print("$", " ".join(command), flush=True)
    names = sum(line[:1].isalpha() for line in (_HERE / "requirements.txt").read_text(encoding="utf-8").splitlines())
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
    shutil.rmtree(places.packages(), ignore_errors=True)
    _ = new.replace(places.packages())
    worker.say(progress=end)


def _models(worker: jobs.Worker, start: float, end: float) -> dict[str, list[Any]]:
    entries = list(_listed()["files"].values())
    total, held, lock, stop = sum(int(entry["size"]) for entry in entries), [0], threading.Lock(), threading.Event()

    def count(size: int) -> None:
        with lock:
            held[0] += size

    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        waiting = {pool.submit(download.fetch, entry["url"], places.models() / entry["file"], size=int(entry["size"]),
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
        found = (places.models() / entry["file"]).stat()
        checked[entry["file"]] = [entry["sha256"], found.st_size, found.st_mtime_ns]
    return checked


def _try_out() -> None:
    """
    Load it, in a process of its own, as it will be.

    :raises RuntimeError: With what is missing on this system when it does not run.
    """
    with tempfile.TemporaryFile() as said:
        done = subprocess.run([sys.executable, "-m", "agent_tracker.run", "--try"], stdin=subprocess.DEVNULL, stdout=said,
                              stderr=subprocess.STDOUT, check=False, timeout=300.0)
        _ = said.seek(0)
        text = said.read().decode("utf-8", "replace").strip()
    print(text, flush=True)
    if done.returncode == 0:
        return
    last = text.splitlines()[-1] if text else f"it stopped with code {done.returncode}"
    if sys.platform == "linux" and "cannot open shared object file" in last:
        library = last.split("cannot open", maxsplit=1)[0].split(":")[-2].strip()
        raise RuntimeError(f"it needs the system's {library}, which is not installed; on Ubuntu and Debian: sudo apt "
                           "install libgles2 libegl1. Then run the setup again")
    raise RuntimeError(f"it was installed but does not run: {last[-300:]}")


def main(folder: Path) -> int:
    """Do the setup whose job is in ``folder``; 0 when it is done."""
    worker = jobs.Worker(folder)
    with worker.working():
        reason = unsupported()
        if reason is not None:
            raise RuntimeError(reason)
        need, free = needed()["disk"], shutil.disk_usage(places.home()).free
        if free < need:
            raise RuntimeError(f"not enough space on the disk: {need / 1e6:.0f} MB is needed in {places.home()} and "
                               f"{free / 1e6:.0f} MB is free")
        if _receipt().get("lock") != _lock_digest() or not places.packages().is_dir():
            with contextlib.suppress(FileNotFoundError):
                (places.home() / "installed.json").unlink()  # until it is whole again
            worker.say("Installing its packages", 0.02)
            _install(worker, 0.02, 0.7)
        checked = _models(worker, 0.7, 0.9)
        worker.say("Trying it out", 0.92)
        _try_out()
        new = places.home() / "installed.json.new"
        _ = new.write_text(json.dumps({"lock": _lock_digest(), "python": sys.executable, "checked": checked,
                                       "agreed": worker.options["agreed"]}, indent=1), encoding="utf-8")
        _ = new.replace(places.home() / "installed.json")
    return 0 if worker.state["state"] == "DONE" else 1


def terminal(arguments: Sequence[str] | None = None) -> int:
    """``python3 <this package's folder> setup|status|remove`` (see ``__main__``)."""
    import argparse

    parser = argparse.ArgumentParser(prog="agent_tracker", description="BlenderAgent's body tracker for videos.")
    _ = parser.add_argument("action", choices=("setup", "status", "remove"))
    action = str(parser.parse_args(arguments).action)
    missing = check()

    def yes(question: str) -> bool:
        try:
            return input(question).strip().lower() in ("y", "yes")
        except EOFError:
            return False

    if action == "status":
        print(missing[0].upper() + missing[1:] if missing else "The body tracker is set up.")
        for take in jobs.recent(10, where=places.takes()):
            print(f"{take['id']}  {take['state']:<9} {take['options'].get('name', '')}  {take.get('error', '')}")
        return 0 if missing is None else 1
    running = state()
    if action == "remove":
        if not places.home().is_dir():
            print("There is nothing to remove.")
            return 0
        if running is not None and running["state"] not in jobs.ENDED:
            print("A setup is running: stop it first.")
            return 1
        if not yes(f"Delete {places.home()}, the tracker and its models? [y/N] "):
            return 1
        shutil.rmtree(places.home())
        print("Removed.")
        return 0
    if missing is None:
        print("The body tracker is set up.")
        return 0
    size = needed()
    print(f"The body tracker goes to {places.home()}: about {size['download'] / 1e6:.0f} MB to download, "
          f"{size['disk'] / 1e6:.0f} MB on the disk.")
    for licence in licences():
        print(f"{licence['title']} ({licence['url']}): {', '.join(licence['covers'])}")
    if not yes("Download it? [y/N] "):
        print("Nothing was downloaded.")
        return 1
    now = start(agreed=True)
    try:
        while now["state"] not in jobs.ENDED:
            print(f"\r{now['progress']:4.0%}  {now['message']}".ljust(78), end="", flush=True)
            time.sleep(0.3)
            now = jobs.read(_folder())
    except KeyboardInterrupt:
        now = jobs.cancel(_folder())
    print(f"\r{now['message']}{': ' + str(now['error']) if now.get('error') else ''}".ljust(78))
    return 0 if now["state"] == "DONE" else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
