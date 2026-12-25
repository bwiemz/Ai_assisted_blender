# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Put the generator on this computer, once: ComfyUI at a pinned commit, its packages from a lock
file, and the model files at pinned revisions, each checked against its sha256 (stdlib only).

Nothing is downloaded before the person has agreed to the licences (``models.json``): from the
panel in Blender, which shows them, or here in a terminal, ``python3 <this package's folder>
setup``. A setup that was stopped goes on where it was.
"""

from __future__ import annotations

__all__ = ("COMFYUI_COMMIT", "check", "licences", "main", "model_files", "needed", "start", "state",
           "unsupported")

import concurrent.futures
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
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

from . import comfy, jobs, places, workflow

COMFYUI = "https://github.com/Comfy-Org/ComfyUI.git"
#: ComfyUI v0.50.0. ``workflow`` is written for its nodes, ``engine/uv.lock`` for its needs.
COMFYUI_COMMIT = "908b255d84823bcd8449ce149bdd1ef3706a6490"
#: Its packages: what they weigh to download and once unpacked, in bytes, roughly.
_PACKAGES = 3_400_000_000
_UNPACKED = 9_000_000_000
_ENGINE = Path(__file__).resolve().parent / "engine"
_CHUNK = 1 << 20
_TRIES = 5


def model_files(kinds: Sequence[str] = ("single",)) -> dict[str, dict[str, Any]]:
    """The entries of ``models.json`` these kinds of request need (``workflow.PARTS``), by name."""
    listed = json.loads((Path(__file__).resolve().parent / "models.json").read_text(encoding="utf-8"))
    names = dict.fromkeys(name for kind in kinds for name in workflow.PARTS[kind])
    return {name: listed["files"][name] for name in names}


def licences(kinds: Sequence[str] = ("single",)) -> list[dict[str, Any]]:
    """The licences to agree to: each with ``title``, ``url``, perhaps ``note``, and ``covers``."""
    listed = json.loads((Path(__file__).resolve().parent / "models.json").read_text(encoding="utf-8"))["licences"]
    covers: dict[str, list[str]] = {}
    for entry in model_files(kinds).values():
        covers.setdefault(entry["licence"], []).append(entry["what"])
    return [{"id": name, **listed[name], "covers": covers[name]} for name in covers]


def _receipt() -> dict[str, Any]:
    """What ``setup`` wrote when it was done; empty before that."""
    try:
        held = json.loads((places.home() / "installed.json").read_text(encoding="utf-8"))
        return cast("dict[str, Any]", held) if isinstance(held, dict) else {}
    except (OSError, ValueError):
        return {}


def _lock_digest() -> str:
    return hashlib.sha256((_ENGINE / "uv.lock").read_bytes()).hexdigest()


def _in_place(entry: dict[str, Any]) -> bool:
    """Whether a model file is there, whole: its size and date are those it had when checked."""
    path = places.models() / entry["path"]
    try:
        found = path.stat()
    except OSError:
        return False
    return _receipt().get("checked", {}).get(str(path)) == [entry["sha256"], found.st_size, found.st_mtime_ns]


def unsupported() -> str | None:
    """Why the generator cannot be set up on this system, in words; None where it can."""
    if sys.platform != "linux" or platform.machine() != "x86_64":
        return "the picture-to-3D generator runs on 64-bit Linux only"
    return None


def check(kinds: Sequence[str] = ("single",)) -> str | None:
    """None when these kinds of request can be run, else what is missing, in words."""
    reason = unsupported()
    if reason is not None:
        return reason
    receipt = _receipt()
    if not receipt:
        return "the picture-to-3D generator is not set up on this computer yet"
    if receipt.get("commit") != COMFYUI_COMMIT or receipt.get("lock") != _lock_digest():
        return "the picture-to-3D generator is from an older version of this Blender: run its setup again to update it"
    missing = [entry["what"] for entry in model_files(kinds).values() if not _in_place(entry)]
    if missing:
        return f"the picture-to-3D generator lacks {', '.join(missing)}: run its setup again"
    return None


def needed(kinds: Sequence[str] = ("single",)) -> dict[str, int]:
    """Bytes a setup has still to ``download`` and the free ``disk`` it needs."""
    receipt = _receipt()
    packages = receipt.get("commit") != COMFYUI_COMMIT or receipt.get("lock") != _lock_digest()
    models = sum(int(entry["size"]) for entry in model_files(kinds).values() if not _in_place(entry))
    return {"download": models + (_PACKAGES if packages else 0), "disk": models + (_UNPACKED if packages else 0)}


def _folder() -> Path:
    return places.home() / "setup"


def state() -> dict[str, Any] | None:
    """The state of the setup that runs, or of the last one; None before the first."""
    return jobs.read(_folder()) if (_folder() / "job.json").is_file() else None


def _python() -> str:
    """A Python (3.11 or newer) to run the setup with: this one, or for Blender, whose
    ``sys.executable`` may be Blender itself, the one on the path."""
    if Path(sys.executable).name.startswith("python"):
        return sys.executable
    found = shutil.which("python3")
    if found is None:
        raise RuntimeError("the setup needs python3, which is not installed")
    return found


def start(kinds: Sequence[str] = ("single",), *, accept_licences: bool = False) -> dict[str, Any]:
    """
    Start the setup in the background, for ``kinds`` of request, and return its state; one that
    runs already goes on.

    :param accept_licences: That the person has read and agreed to ``licences(kinds)``.
    :raises PermissionError: Without that.
    :raises RuntimeError: On a system it does not run on (``unsupported``).
    """
    reason = unsupported()
    if reason is not None:
        raise RuntimeError(reason)
    if not accept_licences:
        raise PermissionError("the setup needs the person's agreement to the models' licences, given in Blender's "
                              "Picture to 3D panel or in a terminal")
    running = state()
    if running is not None and running["state"] not in jobs.ENDED:
        return running
    folder = _folder()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "log.txt").unlink(missing_ok=True)
    agreed = {"date": time.strftime("%Y-%m-%d"), "licences": [entry["id"] for entry in licences(kinds)]}
    jobs.write(folder, {"id": "setup", "state": "QUEUED", "progress": 0.0, "message": "Starting", "created": time.time(),
                        "options": {"kinds": list(kinds), "agreed": agreed}})
    _ = jobs.spawn("setup", folder, python=_python())
    return jobs.read(folder)


# ---------------------------------------------------------------------------------------------
# The setup itself, in its own process


def _run(command: Sequence[str], *, cwd: Path | None = None) -> None:
    """Run a program whose output goes to this process's log; a RuntimeError with what it said last
    when it fails."""
    print("$", " ".join(command), flush=True)
    environment = {name: value for name, value in os.environ.items()
                   if name not in ("PYTHONPATH", "PYTHONHOME", "PYTHONDONTWRITEBYTECODE", "VIRTUAL_ENV")}
    with tempfile.TemporaryFile() as said:
        done = subprocess.run(command, cwd=cwd, stdin=subprocess.DEVNULL, stdout=said, stderr=subprocess.STDOUT,
                              env=environment, check=False, preexec_fn=comfy._die_with_parent)  # pyright: ignore[reportPrivateUsage]
        _ = said.seek(0)
        text = said.read().decode("utf-8", "replace").strip()
    print(text, flush=True)
    if done.returncode:
        raise RuntimeError(f"{Path(command[0]).name} failed: {' '.join(text.splitlines()[-3:])[-400:]}")


def _tool(name: str) -> str:
    """A program's path: Blender started from the desktop may not have ``~/.local/bin`` on its path."""
    found = shutil.which(name) or shutil.which(name, path=os.pathsep.join(
        str(Path.home() / folder) for folder in (".local/bin", ".cargo/bin")))
    if found is None:
        where = " (https://docs.astral.sh/uv)" if name == "uv" else ""
        raise RuntimeError(f"the setup needs {name}{where}, which is not installed")
    return found


def _program() -> None:
    """ComfyUI at the pinned commit: a git commit's name is a digest of all it holds."""
    git, folder = _tool("git"), places.comfyui()
    if not (folder / ".git").is_dir():
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        _run([git, "init", "--quiet", str(folder)])
    here = [git, "-C", str(folder), "-c", "advice.detachedHead=false"]
    _run([*here, "fetch", "--quiet", "--depth", "1", COMFYUI, COMFYUI_COMMIT])
    _run([*here, "checkout", "--quiet", "--force", COMFYUI_COMMIT])


def _packages() -> None:
    uv = _tool("uv")
    for name in ("pyproject.toml", "uv.lock"):
        _ = shutil.copyfile(_ENGINE / name, places.home() / name)
    _run([uv, "sync", "--locked", "--no-progress", "--python", "3.13"], cwd=places.home())


def _digest(path: Path, stop: threading.Event) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK * 8):
            if stop.is_set():
                raise jobs.Cancelled
            digest.update(chunk)
    return digest.hexdigest()


def _fetch(entry: dict[str, Any], count: Callable[[int], None], stop: threading.Event) -> None:
    """
    Download one model file, going on from what an earlier try left, and check it.

    :raises RuntimeError: When it cannot be had, or is not the file ``models.json`` names.
    """
    path, size = places.models() / entry["path"], int(entry["size"])
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size == size and _digest(path, stop) == entry["sha256"]:
        count(size)
        return
    part = path.with_name(path.name + ".part")
    host = os.environ.get("HF_ENDPOINT") or "https://huggingface.co"
    url = f"{host}/{entry['repo']}/resolve/{entry['revision']}/{entry['path']}"
    counted = failures = 0
    while True:
        have = part.stat().st_size if part.is_file() else 0
        if have > size:
            part.unlink()
            have = 0
        count(have - counted)
        counted = have
        if have == size:
            break
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={have}-", "User-Agent": "BlenderAgent"})
            with urllib.request.urlopen(request, timeout=60.0) as answer, part.open("ab") as stream:
                if have and answer.status != 206:  # the whole file again: start it over
                    _ = stream.truncate(0)
                    count(-counted)
                    counted = 0
                while chunk := answer.read(_CHUNK):
                    if stop.is_set():
                        raise jobs.Cancelled
                    _ = stream.write(chunk)
                    count(len(chunk))
                    counted += len(chunk)
                    failures = 0
        except OSError as error:  # refused, reset, timed out: urllib's errors are among them
            failures += 1
            code = getattr(error, "code", None)
            if failures >= _TRIES or (code is not None and code < 500 and code != 429):
                raise RuntimeError(f"could not download {entry['what']} from {host}: {error}") from None
            print(f"{path.name}: {error}; trying again", flush=True)
            _ = stop.wait(2.0 ** failures)
    if _digest(part, stop) != entry["sha256"]:
        part.unlink()
        raise RuntimeError(f"{path.name} arrived damaged and was deleted: run the setup again")
    _ = part.replace(path)


def _download(worker: jobs.Worker, entries: Sequence[dict[str, Any]], start: float, end: float) -> None:
    total, held, lock, stop = sum(int(entry["size"]) for entry in entries), [0], threading.Lock(), threading.Event()

    def count(size: int) -> None:
        with lock:
            held[0] += size

    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        waiting = {pool.submit(_fetch, entry, count, stop) for entry in entries}
        try:
            while waiting:
                done, waiting = concurrent.futures.wait(waiting, 0.5, concurrent.futures.FIRST_EXCEPTION)
                for finished in done:
                    finished.result()
                worker.say("Downloading the models", start + (end - start) * held[0] / max(1, total),
                           downloaded=held[0], download=total)
        finally:
            stop.set()  # any others end at their next piece


def main(folder: Path) -> int:
    """Do the setup whose job is in ``folder``; 0 when it is done."""
    worker = jobs.Worker(folder)
    kinds: list[str] = worker.options["kinds"]
    with worker.working():
        reason = unsupported()
        if reason is not None:
            raise RuntimeError(reason)
        need, free = needed(kinds)["disk"], shutil.disk_usage(places.home()).free
        if free < need:
            raise RuntimeError(f"not enough space on the disk: {need / 1e9:.0f} GB is needed in {places.home()} and "
                               f"{free / 1e9:.0f} GB is free")
        before = _receipt()
        if before.get("commit") != COMFYUI_COMMIT or before.get("lock") != _lock_digest():
            worker.say("Downloading ComfyUI", 0.01)
            _program()
            worker.say(f"Installing its packages (about {_PACKAGES / 1e9:.1f} GB)", 0.03)
            _packages()
        entries = list(model_files(kinds).values())
        _download(worker, entries, 0.25, 0.95)
        worker.say("Trying it out", 0.96)
        with comfy.ComfyUI(folder / "work", folder / "log.txt") as server:
            device = server.device
        shutil.rmtree(folder / "work")
        checked = {path: held for path, held in before.get("checked", {}).items() if Path(path).is_file()}
        for entry in entries:
            path = places.models() / entry["path"]
            found = path.stat()
            checked[str(path)] = [entry["sha256"], found.st_size, found.st_mtime_ns]
        receipt = {"commit": COMFYUI_COMMIT, "lock": _lock_digest(), "device": device, "checked": checked,
                   "agreed": [*before.get("agreed", []), worker.options["agreed"]]}
        new = places.home() / "installed.json.new"
        _ = new.write_text(json.dumps(receipt, indent=1), encoding="utf-8")
        _ = new.replace(places.home() / "installed.json")
        worker.state["device"] = device
    return 0 if worker.state["state"] == "DONE" else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
