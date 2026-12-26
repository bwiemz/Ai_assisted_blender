# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Godot, the free game engine that runs the scene: the one on this computer, or a copy of its own that is downloaded
from Godot's own releases once a person said so, checked, and kept beside the others in BlenderAgent's folder.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import threading
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, cast, final

__all__ = ("LICENCE", "NO_WINDOW", "OLDEST", "VERSION", "Getting", "Godot", "Offered", "choose", "chosen", "find", "getting",
           "home", "offered", "start_getting", "stop_getting")

#: The Godot that is downloaded.
VERSION = "4.8-stable"
#: The first with Jolt: in the physics of those before it, things can fall through what they stand on.
OLDEST = (4, 4)
LICENCE = "https://godotengine.org/license"
_FROM = f"https://github.com/godotengine/godot/releases/download/{VERSION}/"
#: The game's own processes, on Windows, which gives a program started from a window one of its own.
NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0  # CREATE_NO_WINDOW


@dataclass(frozen=True)
class Offered:
    """A download of Godot: a zip, checked by its size and digest, and the program in it."""

    file: str
    program: str
    size: int
    unpacked: int
    sha256: str


_MAC = "Godot.app/Contents/MacOS/Godot"
#: By ``sys.platform`` and the processor.
_OFFERED = {
    ("linux", "x86_64"): Offered(
        f"Godot_v{VERSION}_linux.x86_64.zip", f"Godot_v{VERSION}_linux.x86_64", 66987858, 138918352,
        "df6cc1aa1dab73ae61bfe9607a4cbcd8e9d8312f1c2792bc7234c2c3bb3b8893"),
    ("linux", "arm64"): Offered(
        f"Godot_v{VERSION}_linux.arm64.zip", f"Godot_v{VERSION}_linux.arm64", 63653579, 128190128,
        "0d9b5588338eec74d190e0b48f2c5667a67dbfc6571be2ef1372a1363fdda8eb"),
    ("darwin", "arm64"): Offered(
        f"Godot_v{VERSION}_macos.arm64.zip", _MAC, 66346009, 132866924,
        "dfeed8673bc0795672fd895cec7ec0b0a7fe11185b1bff75cfe9883af6f1868a"),
    ("darwin", "x86_64"): Offered(
        f"Godot_v{VERSION}_macos.x86_64.zip", _MAC, 73182159, 155162860,
        "257f25b6b488a922db01ada7bb417284d77b8655cde27bb7f52a2835db39fdde"),
    ("win32", "x86_64"): Offered(
        f"Godot_v{VERSION}_win64.exe.zip", f"Godot_v{VERSION}_win64.exe", 70001334, 159915520,
        "a7e86c1dcbf8a1846f5f26c3d35a2bdd222459b5fc74c52f13f4422941e38001"),
    ("win32", "arm64"): Offered(
        f"Godot_v{VERSION}_windows_arm64.exe.zip", f"Godot_v{VERSION}_windows_arm64.exe", 70380193, 178127664,
        "3fa3b3305fc8b419947a8e08a9cba71dd373ad1787434cc4999577090b633af5"),
}


@dataclass(frozen=True)
class Godot:
    """A Godot on this computer."""

    path: Path
    version: tuple[int, int]
    #: Whether it is the copy that was downloaded here.
    ours: bool


def home() -> Path:
    """The folder of the downloaded copy."""
    from agent_generator import places

    return places.root() / "godot"


def offered() -> Offered | None:
    """The download for this computer; None where Godot has none."""
    machine = {"amd64": "x86_64", "x86_64": "x86_64", "arm64": "arm64", "aarch64": "arm64"}.get(platform.machine().lower())
    return None if machine is None else _OFFERED.get((sys.platform, machine))


# -- Which one there is ----------------------------------------------------------------------------


#: What a program said of its version, by its path, size and date.
_versions: dict[tuple[str, int, int], tuple[int, int] | None] = {}


def _version(path: Path) -> tuple[int, int] | None:
    """The version of the Godot at ``path``; None for something else."""
    try:
        about = path.stat()
    except OSError:
        return None
    key = str(path), about.st_size, about.st_mtime_ns
    if key not in _versions:
        try:
            said = subprocess.run([str(path), "--version"], capture_output=True, text=True, timeout=20.0, check=False,
                                  stdin=subprocess.DEVNULL, creationflags=NO_WINDOW).stdout
        except (OSError, subprocess.SubprocessError, UnicodeDecodeError):
            said = ""
        # Windows' own programs with a window may say nothing: what the file is called does.
        found = re.search(r"(?m)^(\d+)\.(\d+)[.\w-]*", said) or re.search(r"(?i)godot[ _]v?(\d+)\.(\d+)", path.name)
        _versions[key] = None if found is None else (int(found[1]), int(found[2]))
    return _versions[key]


def _program(path: Path) -> Path:
    """The program itself, where ``path`` is a Mac's app."""
    return path / "Contents/MacOS/Godot" if path.suffix == ".app" else path


def _ours() -> Path | None:
    about = offered()
    return None if about is None else home() / VERSION / about.program


def _usual() -> Iterator[Path]:
    """Where Godot often is."""
    for name in ("godot4", "godot"):
        found = shutil.which(name)
        if found is not None:
            yield Path(found)
    places = {
        "darwin": ((Path("/Applications"), "Godot*.app"), (Path.home() / "Applications", "Godot*.app")),
        "win32": ((Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Godot", "Godot_v*.exe"),
                  (Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Programs/Godot", "Godot_v*.exe"),
                  (Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)")) / "Steam/steamapps/common/Godot Engine",
                   "godot*.exe")),
    }.get(sys.platform, (
        (Path.home() / ".local/share/flatpak/exports/bin", "org.godotengine.Godot"),
        (Path("/var/lib/flatpak/exports/bin"), "org.godotengine.Godot"),
        (Path.home() / ".local/share/Steam/steamapps/common/Godot Engine", "godot*"),
        (Path.home() / ".local/bin", "Godot_v4*"), (Path("/opt/godot"), "Godot_v4*")))
    for folder, pattern in places:
        try:
            yield from sorted((each for each in folder.glob(pattern) if "console" not in each.name), reverse=True)
        except OSError:
            continue


def chosen() -> str:
    """The program a person chose in the panel; "" for none."""
    try:
        said = json.loads((home() / "chosen.json").read_text(encoding="utf-8"))
        return str(cast("dict[str, Any]", said).get("path") or "") if isinstance(said, dict) else ""
    except (OSError, ValueError):
        return ""


def choose(path: str) -> None:
    """
    Use the Godot at ``path``, now and later; "" for whichever is found.

    :raises ValueError: When that is not Godot 4.4 or later.
    """
    if path:
        program = _program(Path(path).expanduser())
        version = _version(program) if program.is_file() else None
        if version is None:
            raise ValueError(f"{path} is not Godot")
        if version < OLDEST:
            raise ValueError(f"that is Godot {version[0]}.{version[1]}: playing takes {OLDEST[0]}.{OLDEST[1]} or later")
    home().mkdir(parents=True, exist_ok=True)
    _ = (home() / "chosen.json").write_text(json.dumps({"path": path}), encoding="utf-8")


def find() -> Godot | None:
    """The Godot to run: what ``$AGENT_GODOT`` names, the one chosen, the downloaded one, or one found where they
    usually are, of the first of these that is there and new enough."""
    ours = _ours()
    named = [Path(each).expanduser() for each in (os.environ.get("AGENT_GODOT", ""), chosen()) if each]

    def every() -> Iterator[Path]:
        yield from named
        if ours is not None:
            yield ours
        yield from _usual()

    for path in every():
        program = _program(path)
        if not program.is_file():
            continue
        version = (cast("tuple[int, int]", tuple(map(int, VERSION.split("-", 1)[0].split(".")[:2]))) if program == ours
                   else _version(program))
        if version is not None and version >= OLDEST:
            return Godot(program, version, program == ours)
    return None


# -- Getting one -----------------------------------------------------------------------------------


@final
class Getting:
    """A download of Godot under way."""

    def __init__(self, about: Offered) -> None:
        self.about = about
        self.done = 0
        self.error = ""
        self.stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="Getting Godot", daemon=True)
        self._thread.start()

    @property
    def running(self) -> bool:
        return self._thread.is_alive()

    @property
    def share(self) -> float:
        """How much of it is there, 0 to 1."""
        return min(self.done / self.about.size, 1.0)

    def _count(self, size: int) -> None:
        self.done += size

    def wait(self, seconds: float | None = None) -> None:
        """Until it is done, or for so long."""
        self._thread.join(seconds)

    def _run(self) -> None:
        from agent_generator import download, jobs

        try:
            packed = home() / self.about.file
            download.fetch(_FROM + self.about.file, packed, size=self.about.size, sha256=self.about.sha256, what="Godot",
                           count=self._count, stop=self.stop)
            _unpack(packed, home() / VERSION)
            packed.unlink()
        except jobs.Cancelled:
            self.error = "stopped"
        except (OSError, RuntimeError, ValueError, zipfile.BadZipFile) as ex:
            self.error = str(ex)


def _unpack(packed: Path, into: Path) -> None:
    """A zip unpacked into a folder of its own, with what may be run marked so; whole or not at all."""
    spare = into.with_name(f"{into.name}.new")
    shutil.rmtree(spare, ignore_errors=True)
    spare.mkdir(parents=True)
    with zipfile.ZipFile(packed) as held:
        for each in held.infolist():
            name = PurePosixPath(each.filename)
            if name.is_absolute() or ".." in name.parts:
                raise ValueError(f"{packed.name} holds {each.filename!r}, which is outside it")
            path, mode = spare.joinpath(*name.parts), each.external_attr >> 16
            if each.is_dir():
                path.mkdir(parents=True, exist_ok=True)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            if stat.S_ISLNK(mode):
                path.symlink_to(held.read(each).decode("utf-8"))
                continue
            with held.open(each) as source, path.open("wb") as target:
                shutil.copyfileobj(source, target)
            if mode & 0o111:
                path.chmod(0o755)
    shutil.rmtree(into, ignore_errors=True)
    _ = spare.rename(into)


_getting: list[Getting] = []


def getting() -> Getting | None:
    """The last download, whether it still runs or not."""
    return _getting[-1] if _getting else None


def start_getting(*, agreed: bool = False) -> Getting:
    """
    Download Godot, in the background.

    :param agreed: That the person said yes to it, in the panel.
    :raises PermissionError: Without that.
    :raises RuntimeError: Where Godot has no download for this computer.
    """
    if not agreed:
        raise PermissionError("Godot is only downloaded once the person says so: in the 3D view's sidebar, under Agent, "
                              "Play Your Scene, with Get Godot")
    about = offered()
    if about is None:
        raise RuntimeError(f"Godot has no download for this computer ({sys.platform}, {platform.machine()})")
    now = getting()
    if now is not None and now.running:
        return now
    _getting[:] = [Getting(about)]
    return _getting[0]


def stop_getting() -> None:
    """Stop the download; what is there of it is gone on with the next time."""
    now = getting()
    if now is not None:
        now.stop.set()
