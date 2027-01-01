# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Run BlenderAgent's tests in the installed custom Blender, on Linux, Windows or macOS::

    python3 tools/agent/run_tests.py                 everything
    python3 tools/agent/run_tests.py test_sculpt     one file
    python3 tools/agent/run_tests.py 'test_mesh_*'   a pattern (quote it)
    python3 tools/agent/run_tests.py --shard 2/4     the second of four parts, for four computers
    python3 tools/agent/run_tests.py --only smoke    one kind (see below)

Four kinds: ``blender``, each ``tests/python/agent/test_*.py`` in a Blender of its own; ``tools``, the
tests of the tools that need no Blender; ``app``, the triage web app's, with its installed venv; and
``smoke``, the end-to-end test of the installed MCP server. A pattern picks from the first kind only.
``--shard`` parts the first two.

Several run at once: ``--jobs`` or ``$BLENDER_AGENT_TEST_JOBS`` of them, else one per 4 threads and per
6 GB of free memory; then, one by one, those that time what they test, which others beside them would
slow down. A test that is still running after ``--timeout`` seconds is stopped and failed.
Logs go to ``$BLENDER_AGENT_ROOT/test-logs``. Exit code 0 only when all passed. On GitHub, what
failed is also written on the run's page.
"""

import argparse
import concurrent.futures
import fnmatch
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from agent_paths import BLENDER, ROOT

SOURCE = Path(__file__).resolve().parents[2]
TESTS = SOURCE / "tests" / "python" / "agent"
LOGS = ROOT / "test-logs"
KINDS = ("blender", "tools", "app", "smoke")
#: Tests of the tools, for the Python that runs this.
TOOLS = (
    "tools/agent/test_agent_labels.py",
    "tools/agent/test_ci.py",
    "tools/agent/test_install.py",
    "tools/agent/test_upstream.py",
    "tools/agent/spend/test_spend.py",
    "tools/agent/test_validate_gap6_ue.py",
    "tools/agent/unreal/test_perf.py",
    "tools/agent/unreal/test_anim.py",
    "tools/agent/unreal/test_fx.py",
    "tools/agent/unreal/test_world.py",
    "tools/agent/unreal/test_pcg.py",
    "tools/agent/unreal/test_sync.py",
    "tools/agent/unreal/test_ue_runner.py",
    "tools/agent/unreal/test_gym.py",
    "tools/agent/unreal/test_ue_ticks.py",
)
#: Seconds the slow ones take on GitHub's machines, three at once (the middle one of Linux, Windows and macOS), to give each shard as
#: much to do. The rest take about USUAL. One that comes near ``--timeout`` is to be parted, as test_hand_scene was.
SLOW = {
    "test_landscape_regions": 203, "test_hand_posed": 200, "test_play": 199, "test_hand": 187, "test_hand_rock": 180,
    "test_hand_water": 170, "test_hand_light": 175, "test_landscape_paths": 141, "test_animal": 132,
    "test_landscape_ownership": 125, "test_together": 125, "test_hero_outfit": 123, "test_landscape_layers": 118,
    "test_people": 110, "test_hand_looks": 100, "test_landscape_tiles": 96, "test_landmarks": 87, "test_landscape": 84, "test_loop": 78,
    "test_weather": 76, "test_hero_anime": 66, "test_hero_proportions": 63, "test_checkup": 62,
    "test_landscape_ecology": 57, "test_create": 54, "test_hairstyle": 53, "test_geology": 51,
    "test_people_panel": 45, "test_hero_character": 43, "test_sync_drawn": 42, "test_breaking": 41, "test_composition": 40,
    "test_sync_project": 34, "test_toon": 34, "test_rig_builder": 33, "test_districts": 32, "test_hero_fit": 32,
    "test_cloud": 31, "test_hand_grown": 31, "test_hand_valley": 100, "test_hand_figure": 145, "test_hero_marks": 31, "test_garment_layers": 30, "test_quad_remesh": 30, "test_shots": 28,
    "test_hand_film": 27, "test_hero_sliders": 27, "test_defects": 26, "test_garment_drape": 26, "test_hero_looks": 26,
    "test_ingest_pipeline": 25, "test_city": 23, "test_themes": 23, "test_gate": 21, "test_interior": 21}
USUAL = 7
#: What of a log says why a test failed.
TELLING = re.compile(r"^(FAIL|ERROR)|Error|assert|Traceback|Segmentation|Sanitizer")


@dataclass(frozen=True)
class Test:
    """One test program: its name, and the command that runs it."""

    name: str
    command: tuple[str, ...]


@dataclass(frozen=True)
class Outcome:
    """How a test went: ``why`` is empty for a pass."""

    test: Test
    seconds: float
    why: str = ""


def usual_jobs() -> int:
    """One test per 4 threads and per 6 GB of free memory (of 6 GB in all, where that is not told)."""
    free = 6.0
    try:
        found = re.search(r"^MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text(encoding="ascii"), re.MULTILINE)
        free = int(found.group(1)) / 2 ** 20 if found else free
    except OSError:
        pass
    return max(1, min((os.cpu_count() or 1) // 4, int(free / 6)))


def venv_python(folder: str) -> Path:
    """The Python of a venv that ``install.sh`` made."""
    inner = ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
    return ROOT.joinpath("install", folder, ".venv", *inner)


def tests_of(kind: str, pattern: str = "test_*") -> list[Test]:
    """The tests of one of :data:`KINDS`."""
    if kind == "blender":
        flags = ("--background", "--factory-startup", "--enable-autoexec", "--python-exit-code", "1", "--python")
        start = (str(BLENDER), *flags, str(SOURCE / "tools" / "agent" / "test_bootstrap.py"), "--")
        return [Test(path.stem, (*start, str(path))) for path in sorted(TESTS.glob("test_*.py"))
                if fnmatch.fnmatchcase(path.stem, pattern)]
    if kind == "tools":
        # The bpy-side install test has the same file name: keep its log.
        names = {path: Path(path).stem for path in TOOLS} | {"tools/agent/test_install.py": "test_install_scripts"}
        return [Test(names[path], (sys.executable, str(SOURCE / path))) for path in TOOLS]
    if kind == "app":
        return [Test("test_app", (str(venv_python("triage")), str(SOURCE / "tools/agent/triage/test_app.py")))]
    return [Test("mcp_smoke", (str(venv_python("mcp_server")), str(SOURCE / "tools/agent/mcp_smoke.py")))]


def is_timed(test: Test) -> bool:
    """Whether a test holds the time something takes to a limit."""
    path = TESTS / f"{test.name}.py"
    text = path.read_text(encoding="utf-8") if test.command[0] == str(BLENDER) else ""
    return "assertLess" in text and re.search(r"\btime\.(perf_counter|monotonic|time)\(", text) is not None


def shard(tests: Sequence[Test], part: int, parts: int) -> list[Test]:
    """The tests of one of ``parts`` parts that take about as long as each other."""
    loads = [0] * parts
    picked: list[Test] = []
    for test in sorted(tests, key=lambda test: (-SLOW.get(test.name, USUAL), test.name)):
        least = loads.index(min(loads))
        loads[least] += SLOW.get(test.name, USUAL)
        if least == part - 1:
            picked.append(test)
    return picked


def stop(process: subprocess.Popen[bytes]) -> None:
    """End a test and the programs it started."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], check=False, capture_output=True)
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait()


def run(test: Test, timeout: float) -> Outcome:
    """Run one test, with what it prints in its log."""
    log = LOGS / f"{test.name}.log"
    start = time.monotonic()
    late = ""
    with log.open("wb") as out:
        try:
            process = subprocess.Popen(test.command, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                       cwd=SOURCE, start_new_session=os.name != "nt")
        except OSError as error:
            return Outcome(test, 0.0, f"cannot start {test.command[0]}: {error.strerror or error}")
        try:
            code = process.wait(timeout)
        except subprocess.TimeoutExpired:
            stop(process)
            code, late = 1, f"stopped: still running after {timeout:.0f} s"
    seconds = time.monotonic() - start
    if code == 0:
        return Outcome(test, seconds)
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    return Outcome(test, seconds, "\n".join([late or f"exit code {code}", *telling(lines)]))


def telling(lines: Sequence[str]) -> list[str]:
    """What a log says about why a test failed: each failure whole, such as by how much numbers differ, and what else looks like one."""
    out: list[str] = []
    left = 0
    for line in lines:
        if re.match(r"(FAIL|ERROR): \w+ \(", line):
            left = 40
        elif re.match(r"={60}|Ran \d+ tests? in ", line):
            left = 0
        if line.strip() and not re.match(r"[-=]{60}", line) and (left > 0 or TELLING.search(line)):
            out.append(line)
            left -= 1
    return out[:80] or list(lines[-12:])


def on_github(outcomes: Sequence[Outcome], title: str) -> None:
    """What failed, on the page of the GitHub run and beside the pull request's checks."""
    failed = [outcome for outcome in outcomes if outcome.why]
    for outcome in failed:
        said = f"{outcome.test.name}: {outcome.why}".replace("%", "%25").replace("\r", "").replace("\n", "%0A")
        print(f"::error title={outcome.test.name} ({title})::{said}")
    page = os.environ.get("GITHUB_STEP_SUMMARY")
    if page:
        text = [f"### {title}: {len(failed)} of {len(outcomes)} failed" if failed else f"### {title}: all "
                f"{len(outcomes)} passed", ""]
        text += [f"<details><summary><b>{outcome.test.name}</b></summary>\n\n```\n{outcome.why}\n```\n\n</details>\n"
                 for outcome in failed]
        with Path(page).open("a", encoding="utf-8") as out:
            out.write("\n".join(text) + "\n")


def run_all(tests: Sequence[Test], jobs: int, timeout: float) -> list[Outcome]:
    """Run ``tests``, ``jobs`` at a time and the slow ones first, saying how each went as it ends."""
    lock = threading.Lock()

    def one(test: Test) -> Outcome:
        outcome = run(test, timeout)
        with lock:
            if outcome.why:
                print(f"FAIL {test.name} ({outcome.seconds:.0f} s) — {LOGS / test.name}.log\n{outcome.why}", flush=True)
            else:
                print(f"PASS {test.name} ({outcome.seconds:.0f} s)", flush=True)
        return outcome

    ordered = sorted(tests, key=lambda test: -SLOW.get(test.name, USUAL))
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        return list(pool.map(one, ordered))


def part_of(text: str) -> tuple[int, int]:
    """``2/4`` as ``(2, 4)``."""
    part, _, parts = text.partition("/")
    if not (part.isdecimal() and parts.isdecimal() and 1 <= int(part) <= int(parts)):
        raise argparse.ArgumentTypeError(f"{text!r} is not a part such as 2/4")
    return int(part), int(parts)


def main(args: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run BlenderAgent's tests in the installed custom Blender.")
    parser.add_argument("pattern", nargs="?", default="", help="which of tests/python/agent, as in 'test_mesh_*'")
    parser.add_argument("--only", choices=KINDS, action="append", help="only this kind of test (may be repeated)")
    parser.add_argument("--shard", type=part_of, default=(1, 1), metavar="K/N", help="only the K-th of N equal parts")
    parser.add_argument("--jobs", type=int, default=int(os.environ.get("BLENDER_AGENT_TEST_JOBS") or usual_jobs()))
    parser.add_argument("--timeout", type=float, default=900.0, help="the longest one test may take, in seconds")
    chosen = parser.parse_args(args)
    kinds = chosen.only or (["blender"] if chosen.pattern else list(KINDS))

    if any(kind in kinds for kind in ("blender", "smoke")) and not BLENDER.is_file():
        print(f"No installed build at {BLENDER}; run tools/agent/build.sh and tools/agent/install.sh", file=sys.stderr)
        return 2
    pattern = chosen.pattern.removesuffix(".py") or "test_*"
    together = [test for kind in kinds if kind in ("blender", "tools") for test in tests_of(kind, pattern)]
    together = shard(together, *chosen.shard)
    timed = [test for test in together if is_timed(test)]
    together = [test for test in together if test not in timed]
    # The smoke test times jobs and bridges.
    alone = timed + [test for kind in kinds if kind in ("app", "smoke") for test in tests_of(kind)]
    if not together and not alone:
        print(f"No test files match {pattern}", file=sys.stderr)
        return 2

    # Every toolkit result is checked against the keys its function declares (agent/_result.py).
    os.environ.setdefault("AGENT_CHECK_RESULTS", "1")
    LOGS.mkdir(parents=True, exist_ok=True)
    outcomes = run_all(together, max(1, chosen.jobs), chosen.timeout) + run_all(alone, 1, chosen.timeout)
    if os.environ.get("GITHUB_ACTIONS"):
        on_github(outcomes, os.environ.get("AGENT_TEST_TITLE", "Tests"))
    failed = sorted(outcome.test.name for outcome in outcomes if outcome.why)
    if failed:
        print(f"{len(failed)} of {len(outcomes)} failed: {' '.join(failed)}")
        return 1
    print(f"all {len(outcomes)} passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
