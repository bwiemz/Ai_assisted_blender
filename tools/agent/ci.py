# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Build this source from nothing on Linux, Windows or macOS, the same way each time: what GitHub's
machines run (``.github/workflows``), and what you can run to see what they see::

    python3 tools/agent/ci.py key       a name for the compiled part of this source
    python3 tools/agent/ci.py fetch     Blender's libraries for this system, at the pinned commit
    python3 tools/agent/ci.py build     configure, compile and install, without this source's scripts
    python3 tools/agent/ci.py scripts   put this source's scripts into that install
    python3 tools/agent/ci.py godot     get the game engine that some tests play in
    python3 tools/agent/ci.py server    install the MCP server, with the API reference of that install
    python3 tools/agent/ci.py package   make the download: that install, its settings and an MCP server
    python3 tools/agent/ci.py smoke     use the download's MCP server from end to end

``key`` changes only with files that are compiled or shipped as they are. A change to Python, tests or
documentation leaves it alone, so the install of an earlier build with the same key is taken, and
``scripts`` completes it: that is why most pull requests are tested without compiling anything.

``build.sh`` stays the build for your own computer: it has the GPU kernels of the card in it. This one
renders Cycles on the processor (on the GPU in macOS), since GitHub's machines have no such toolkits.

Folders are those of ``common.sh``: ``$BLENDER_AGENT_ROOT`` (``~/BlenderAgent``), with ``lib``,
``build-<version>`` and ``install/blender-<version>-agent`` in it.
"""

import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Collection, Sequence
from pathlib import Path

from agent_paths import (
    BLENDER,
    INSTALL,
    ROOT,
    VERSION,
    bundled_python,
    program,
    resources,
)

SOURCE = Path(__file__).resolve().parents[2]
BUILD = Path(os.environ.get("BLENDER_AGENT_BUILD_DIR") or ROOT / f"build-{VERSION}")
#: This system, as Blender names its library repositories.
LIBRARIES = {"linux": "linux_x64", "win32": "windows_x64", "darwin": "macos_arm64"}[sys.platform]
#: Where the libraries go. Beside the build, not in the source: a checkout can be thrown away.
LIB = Path(os.environ.get("BLENDER_AGENT_LIB_DIR") or ROOT / "lib" / LIBRARIES)
SERVER = "https://projects.blender.org/blender"
#: How long to wait before each new try when that does not answer, in seconds.
WAITS = (15, 45, 120, 240)

#: Raise it to throw away every stored build, when something outside this source made them wrong.
GENERATION = 1
#: Top folders and files a build neither compiles nor ships.
NOT_COMPILED = frozenset((
    ".gitea", ".github", ".well-known", "scripts", "tests", "tools", ".clang-format", ".clang-tidy",
    ".editorconfig", ".git-blame-ignore-revs", ".gitattributes", ".gitignore", "AUTHORS", "README.md",
    "GNUmakefile", "make.bat", "pyproject.toml", "pyrightconfig.json"))

#: Files kept with Git LFS in this source that a build ships. The fork's own LFS store does not have
#: Blender's files, so they come from Blender's.
SHIPPED_FILES = "assets/**,release/datafiles/**,release/darwin/**,release/windows/**,scripts/**"
#: Debug libraries (two thirds of the Windows ones) and Intel's GPU compiler are not used ...
SKIPPED_LIBRARIES = "dpcpp/**,hiprt/**,**/debug/**,**/*_d.lib,**/*_d.dll,**/*_d.exe,**/*.pdb"
#: ... but Embree is linked to that compiler's run-time.
SYCL_RUNTIME = "dpcpp/lib/libsycl.so*,dpcpp/lib/libur_*,dpcpp/bin/sycl*.dll,dpcpp/bin/ur_*.dll,dpcpp/lib/sycl*.lib"

# No graphics card's toolkit is needed to compile these.
OPTIONS = {
    "CMAKE_BUILD_TYPE": "Release",
    "WITH_INSTALL_PORTABLE": "ON",
    # A library that is missing stops the build, rather than leaving a feature out unseen.
    "WITH_STRICT_BUILD_OPTIONS": "ON",
    "WITH_UNITY_BUILD": "ON",
    # Compiled headers change with every build, which leaves a compiler cache nothing to find.
    "WITH_COMPILER_PRECOMPILED_HEADERS": "OFF",
    "WITH_BUILDINFO": "OFF",
    "WITH_DLSS": "OFF",
    "WITH_CYCLES_CUDA_BINARIES": "OFF",
    "WITH_CYCLES_DEVICE_CUDA": "OFF",
    "WITH_CYCLES_DEVICE_OPTIX": "OFF",
    "WITH_CYCLES_DEVICE_HIP": "OFF",
    "WITH_CYCLES_DEVICE_HIPRT": "OFF",
    "WITH_CYCLES_HIP_BINARIES": "OFF",
    "WITH_CYCLES_DEVICE_ONEAPI": "OFF",
    "WITH_CYCLES_ONEAPI_BINARIES": "OFF",
}
SYSTEM_OPTIONS = {
    "linux": {"WITH_COMPILER_CCACHE": "ON", "WITH_LINKER_MOLD": "ON"},
    "darwin": {"WITH_COMPILER_CCACHE": "ON"},
    "win32": {
        "CMAKE_C_COMPILER": "clang-cl", "CMAKE_CXX_COMPILER": "clang-cl", "WITH_WINDOWS_SCCACHE": "ON",
        "WITH_WINDOWS_RELEASE_PDB": "OFF", "WITH_WINDOWS_RELEASE_STRIPPED_PDB": "OFF"},
}[sys.platform]


def run(*command: str | Path, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    """Run a command, shown first. :raises SystemExit: When it fails."""
    print("+", *command, flush=True)
    done = subprocess.run([str(part) for part in command], cwd=cwd, env=env, check=False)
    if done.returncode:
        raise SystemExit(f"{command[0]} failed with exit code {done.returncode}")


def download(*command: str | Path, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    """Run a command that gets something from Blender's server, again after a while when it fails: that is away for a
    minute or two now and then. What came stays, so the next try goes on from there. :raises SystemExit: When it still
    fails after the last wait."""
    for wait in WAITS:
        try:
            run(*command, cwd=cwd, env=env)
        except SystemExit as failure:
            print(f"{failure}; once more in {wait} seconds", flush=True)
            time.sleep(wait)
        else:
            return
    run(*command, cwd=cwd, env=env)


def git(*args: str, cwd: Path | None = None) -> str:
    """What a git command prints, in this source unless told where."""
    return subprocess.run(["git", *args], cwd=cwd or SOURCE, check=True, capture_output=True, text=True).stdout


def key() -> str:
    """A name for the compiled part of this source: the same for two commits that compile the same."""
    digest = hashlib.sha256(repr((GENERATION, sorted({**OPTIONS, **SYSTEM_OPTIONS}.items()))).encode())
    for line in git("ls-tree", "HEAD").splitlines():
        about, _, name = line.partition("\t")
        if name not in NOT_COMPILED:
            digest.update(f"{about} {name}\n".encode())
    return f"{sys.platform}-{platform.machine().lower()}-{digest.hexdigest()[:20]}"


def pull(folder: Path, include: str, exclude: str = "", url: str = "") -> None:
    """Get the contents of the files Git LFS keeps for ``folder``, and not a second copy of them."""
    config = ["-c", f"lfs.url={url}"] if url else []
    download("git", *config, "lfs", "pull", "--include", include, "--exclude", exclude, cwd=folder)
    store = Path(git("rev-parse", "--path-format=absolute", "--git-common-dir", cwd=folder).strip()) / "lfs" / "objects"
    # Twice the libraries does not fit on GitHub's machines. On your own computer, a store that was
    # there before may hold more than was fetched now, so it stays.
    if os.environ.get("CI"):
        shutil.rmtree(store, ignore_errors=True)


def fetch() -> None:
    """Get Blender's libraries for this system, at the commit this source names, and its data files."""
    wanted = git("ls-tree", "HEAD", f"lib/{LIBRARIES}").split()[2]
    here = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"}
    if not (LIB / ".git").exists():
        LIB.mkdir(parents=True, exist_ok=True)
        run("git", "init", "--quiet", cwd=LIB)
        run("git", "remote", "add", "origin", f"{SERVER}/lib-{LIBRARIES}.git", cwd=LIB)
    download("git", "fetch", "--quiet", "--depth", "1", "origin", wanted, cwd=LIB, env=here)
    run("git", "checkout", "--quiet", "--detach", wanted, cwd=LIB, env=here)
    pull(LIB, "*", SKIPPED_LIBRARIES)
    if sys.platform != "darwin":
        pull(LIB, SYCL_RUNTIME)
    pull(SOURCE, SHIPPED_FILES, url=f"{SERVER}/blender.git/info/lfs")


def visual_studio() -> dict[str, str]:
    """The environment of a Visual Studio command prompt, which its compilers need."""
    where = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    found = subprocess.run([str(where), "-latest", "-products", "*", "-property", "installationPath"],
                           check=True, capture_output=True, text=True).stdout.strip()
    script = Path(found) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    # `cmd /s /c "..."` takes all between the outer quotes as it is.
    shown = subprocess.run(f'cmd /s /c ""{script}" >nul && set"', check=True, capture_output=True, text=True).stdout
    env = dict(line.split("=", 1) for line in shown.splitlines() if "=" in line and not line.startswith("="))
    clang = Path(found) / "VC" / "Tools" / "Llvm" / "x64" / "bin"
    if clang.is_dir():
        env["PATH"] = f"{clang}{os.pathsep}{env.get('PATH') or env.get('Path', '')}"
    return env


def build(jobs: int) -> None:
    """Configure, compile and install, then take this source's scripts out again: they are not compiled."""
    env = visual_studio() if sys.platform == "win32" else dict(os.environ)
    options = [f"-D{name}={value}" for name, value in {
        **OPTIONS, **SYSTEM_OPTIONS, "LIBDIR": LIB.as_posix(), "CMAKE_INSTALL_PREFIX": INSTALL.as_posix()}.items()]
    configure = ("cmake", "-S", SOURCE, "-B", BUILD, "-G", "Ninja")
    if not (BUILD / "build.ninja").exists():
        run(*configure, "-C", SOURCE / "build_files/cmake/config/blender_release.cmake", *options, env=env)
    # That file sets its values over ours the first time, never again.
    run(*configure, *options, env=env)
    run("cmake", "--build", BUILD, "-j", str(jobs), env=env)
    if INSTALL.exists():
        shutil.rmtree(INSTALL)
    run("cmake", "--install", BUILD, env=env)
    for path in ours():
        (resources(INSTALL) / path).unlink(missing_ok=True)


def ours() -> list[Path]:
    """The files of this source's ``scripts`` folder that Blender ships, as paths in this source."""
    left_out = ("scripts/site/", "scripts/addons_core/bl_pkg/tests/", "scripts/addons_core/bl_pkg/example_extension/",
                "scripts/addons_core/bl_pkg/Makefile")
    return [Path(name) for name in git("ls-files", "-z", "scripts").split("\0")
            if name and not name.startswith(left_out)]


def scripts() -> None:
    """Put this source's scripts into the install, and drop those of another commit."""
    target = resources(INSTALL)
    if not target.is_dir():
        raise SystemExit(f"there is no build in {INSTALL}: run {Path(__file__).name} build")
    listed = target / "scripts.txt"
    wanted = ours()
    if listed.is_file():
        for name in set(listed.read_text(encoding="utf-8").splitlines()) - {path.as_posix() for path in wanted}:
            (target / name).unlink(missing_ok=True)
    for path in wanted:
        (target / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SOURCE / path, target / path)
    listed.write_text("".join(f"{path.as_posix()}\n" for path in wanted), encoding="utf-8", newline="\n")
    settings_folder(INSTALL).mkdir(exist_ok=True)
    print(f"{len(wanted)} scripts put into {target}")


def settings_folder(folder: Path) -> Path:
    """Where a build keeps its settings when there is such a folder: with it, not among another Blender's."""
    return resources(folder).parent / "portable"  # in the app itself on macOS, where the app is all there is


def mirror(source: Path, target: Path, keep: Collection[str] = ()) -> None:
    """Make ``target`` a copy of ``source``, but for what a run leaves behind and the paths in ``keep``."""
    passing = ("__pycache__", ".venv", ".ruff_cache")

    def files(folder: Path) -> set[str]:
        found = (path.relative_to(folder) for path in folder.rglob("*") if path.is_file() or path.is_symlink())
        return {path.as_posix() for path in found
                if not any(part in passing or part.endswith(".egg-info") for part in path.parts)
                and not path.as_posix().startswith(tuple(keep))}

    wanted = files(source)
    for name in files(target) - wanted if target.is_dir() else ():
        (target / name).unlink()
    for name in wanted:
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, target / name)


def in_blender(script: str, *args: str | Path, install: Path | None = None, settings: bool = False) -> None:
    """
    Run a script of this source in the installed build, or in the one in ``install``, which reads
    no settings, or with ``settings`` its own ones, but never another Blender's.
    """
    blender = program(install) if install else BLENDER
    env = {name: value for name, value in os.environ.items() if not name.startswith("BLENDER_USER_")}
    done = subprocess.run([str(blender), "--background", *([] if settings else ["--factory-startup"]),
                           "--python-exit-code", "1",
                           "--python", str(SOURCE / script), "--", *(str(arg) for arg in args)],
                          env=env, check=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if done.returncode:
        print(done.stdout.decode(errors="replace")[-4000:], file=sys.stderr)
        raise SystemExit(f"{script} failed in {blender}")


def reference(target: Path) -> None:
    """Write the Python API reference of the installed build, laid out as the server's searches read it."""
    with tempfile.TemporaryDirectory() as folder:
        in_blender("doc/python_api/sphinx_doc_gen.py", "--output", folder)
        pages = Path(folder) / "sphinx-in"
        shutil.rmtree(target, ignore_errors=True)
        (target / "examples").mkdir(parents=True)
        for page in pages.glob("*.rst"):
            shutil.copy2(page, target)
        shutil.copytree(pages / "bpy_types_enum_items", target / "bpy_types_enum_items")
    for example in (SOURCE / "doc/python_api/examples").glob("*.py"):
        shutil.copy2(example, target / "examples")
    # The agent toolkit's (agent.*.rst, _agent.rst), from the installed package's docstrings.
    in_blender("tools/agent/agent_api_rst.py", target)


def godot() -> None:
    """Get Godot as the panel does, and tell the steps that follow, on GitHub's machines, where it is."""
    with tempfile.TemporaryDirectory() as folder:
        told = Path(folder) / "godot.txt"
        in_blender("tools/agent/get_godot.py", told)
        path = told.read_text(encoding="utf-8")
    print(f"AGENT_GODOT={path}")
    if os.environ.get("GITHUB_ENV"):
        with Path(os.environ["GITHUB_ENV"]).open("a", encoding="utf-8", newline="\n") as steps:
            _ = steps.write(f"AGENT_GODOT={path}\n")


def server() -> None:
    """Install the MCP server beside the build: a copy, so that it outlives this checkout."""
    target = ROOT / "install" / "mcp_server"
    mirror(SOURCE / "tools" / "agent" / "mcp_server", target, ("blmcp/data/api/", "blmcp/data/manual/", "blmcp/data/pages"))
    reference(target / "blmcp" / "data" / "api")
    run("uv", "sync", "--quiet", cwd=target)
    # Parse the pages ahead, so the first search of a session does not wait for it.
    run("uv", "run", "--quiet", "--no-sync", "python", "-m", "blmcp.tools_helpers.rst_doc_search", cwd=target)


def packaged() -> Path:
    """The folder that is packed as this system's download."""
    system = {"linux": "linux", "darwin": "macos", "win32": "windows"}[sys.platform]
    machine = {"amd64": "x64", "x86_64": "x64"}.get(platform.machine().lower(), platform.machine().lower())
    return ROOT / "package" / f"BlenderAgent-{VERSION}-{system}-{machine}"


def package() -> None:
    """
    Make the download: the installed build with its settings beside it, so it leaves another
    Blender's alone, and an MCP server that runs with Blender's own Python, so nothing else has to
    be installed.
    """
    folder = packaged()
    shutil.rmtree(folder.parent, ignore_errors=True)
    used = settings_folder(INSTALL)  # by the tests, say
    shutil.copytree(INSTALL, folder, symlinks=True,
                    ignore=lambda path, _: [used.name] if Path(path) == used.parent else [])
    settings_folder(folder).mkdir()
    shared = resources(folder).parent
    in_blender("tools/agent/agent_userprefs.py", install=folder, settings=True)

    target = shared / "mcp_server"
    python = bundled_python(folder)
    mirror(SOURCE / "tools" / "agent" / "mcp_server" / "blmcp", target / "blmcp")
    shutil.copy2(SOURCE / "tools" / "agent" / "mcp_server" / "start.py", target)
    reference(target / "blmcp" / "data" / "api")
    listed = folder.parent / "requirements.txt"
    run("uv", "export", "--quiet", "--frozen", "--no-dev", "--no-emit-project", "--output-file", listed,
        cwd=SOURCE / "tools" / "agent" / "mcp_server")
    run("uv", "pip", "install", "--quiet", "--python", python, "--target", target / "packages", "--link-mode", "copy",
        "--require-hashes", "--only-binary", ":all:", "--requirement", listed)
    run(python, "-I", target / "start.py", "--parse-reference")
    for left in list(folder.rglob("__pycache__")):
        shutil.rmtree(left)
    about = (SOURCE / "tools" / "agent" / "download.md").read_text(encoding="utf-8").replace("VERSION", VERSION)
    for place in (folder, folder.parent):  # with the program, and for the page it is downloaded from
        (place / "BlenderAgent.md").write_text(about, encoding="utf-8")
    pack(folder)


def pack(folder: Path) -> None:
    """Pack a folder beside it, the way its system unpacks without another program."""
    if sys.platform == "linux":
        run("tar", "--create", "--use-compress-program", "xz -T0 -6", "--owner=0", "--group=0",
            "--file", f"{folder}.tar.xz", folder.name, cwd=folder.parent)
    elif sys.platform == "darwin":  # zip alone would lose the links and what macOS knows of the files
        run("ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", folder, f"{folder}.zip")
    else:
        shutil.make_archive(str(folder), "zip", folder.parent, folder.name)
    for made in folder.parent.glob(f"{folder.name}.*"):
        print(f"{made}: {made.stat().st_size / 1e6:.0f} MB")


def smoke() -> None:
    """Use the download's MCP server from end to end, with its own Python."""
    folder = packaged()
    server = resources(folder).parent / "mcp_server"
    run(bundled_python(folder), SOURCE / "tools" / "agent" / "mcp_smoke.py", env={
        **os.environ, "BLENDER_AGENT_BIN": str(program(folder)), "BLENDER_AGENT_SERVER": str(server / "start.py"),
        "PYTHONPATH": os.pathsep.join((str(server), str(server / "packages"))), "PYTHONDONTWRITEBYTECODE": "1"})


def main(args: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build this source from nothing.")
    steps = {"fetch": fetch, "scripts": scripts, "godot": godot, "server": server, "package": package, "smoke": smoke}
    parser.add_argument("steps", nargs="+", choices=("key", "build", *steps))
    parser.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 1, help="compilers to run at once")
    chosen = parser.parse_args(args)
    for step in chosen.steps:
        if step == "key":
            print(key())
        elif step == "build":
            build(chosen.jobs)
        else:
            steps[step]()


if __name__ == "__main__":
    main()
