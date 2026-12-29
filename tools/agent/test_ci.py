# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Checks of the build and test programs (``ci.py``, ``run_tests.py``), without building or starting Blender::

    python3 tools/agent/test_ci.py
"""

import argparse
import contextlib
import io
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import override
from unittest import mock

import ci
import run_tests


class Key(unittest.TestCase):
    """The name of a build changes with what is compiled, and with nothing else."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source = Path(folder.name)
        self.enterContext(mock.patch.object(ci, "SOURCE", self.source))
        ci.git("init", "--quiet")
        # What follows commits: nowhere but here.
        self.assertEqual(Path(ci.git("rev-parse", "--show-toplevel").strip()).resolve(), self.source.resolve())
        for name in ("source/a.cc", "scripts/modules/agent/a.py", "tests/python/agent/test_a.py", "CMakeLists.txt"):
            self.commit(name, "1")

    def commit(self, name: str, text: str) -> str:
        """Commit a file, and give the key after it."""
        path = self.source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        ci.git("add", "-A")
        ci.git("-c", "user.name=a", "-c", "user.email=a@example.com", "-c", "commit.gpgsign=false", "commit", "-qm", name)
        return ci.key()

    def test_only_what_is_compiled_counts(self) -> None:
        before = ci.key()
        for name in ("scripts/modules/agent/a.py", "tests/python/agent/test_a.py", "tools/agent/ci.py", "README.md"):
            self.assertEqual(self.commit(name, "2"), before, name)
        seen = {before}
        for name in ("source/a.cc", "CMakeLists.txt", "release/datafiles/a.png", "doc/manpage/a.py"):
            seen.add(self.commit(name, "2"))
        self.assertEqual(len(seen), 5)

    def test_options_count(self) -> None:
        before = ci.key()
        with mock.patch.dict(ci.OPTIONS, {"WITH_DLSS": "ON"}):
            self.assertNotEqual(ci.key(), before)
        with mock.patch.object(ci, "GENERATION", ci.GENERATION + 1):
            self.assertNotEqual(ci.key(), before)
        self.assertEqual(ci.key(), before)


class Download(unittest.TestCase):
    """What Blender's server does not give at once is asked for again, and not for ever."""

    seen: Path = Path()
    sleep: mock.MagicMock = mock.MagicMock()

    @override
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.seen = Path(folder.name) / "seen"
        self.sleep = self.enterContext(mock.patch.object(time, "sleep"))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def tried(self) -> tuple[int, list[float]]:
        """How often the command ran, and how long was waited in between."""
        return len(self.seen.read_text(encoding="utf-8")), [call.args[0] for call in self.sleep.call_args_list]

    def command(self, bad: int) -> tuple[str, str, str]:
        """A command that fails the first ``bad`` times."""
        return sys.executable, "-c", (
            f"import pathlib; seen = pathlib.Path({str(self.seen)!r}); n = len(seen.read_text()) if seen.exists() else 0; "
            f"seen.write_text('x' * (n + 1)); raise SystemExit(2 if n < {bad} else 0)")

    def test_once_when_it_answers(self) -> None:
        ci.download(*self.command(0))
        self.assertEqual(self.tried(), (1, []))

    def test_again_after_an_outage(self) -> None:
        ci.download(*self.command(2))
        self.assertEqual(self.tried(), (3, [*ci.WAITS[:2]]))

    def test_not_for_ever(self) -> None:
        with self.assertRaisesRegex(SystemExit, "exit code 2"):
            ci.download(*self.command(99))
        self.assertEqual(self.tried(), (len(ci.WAITS) + 1, [*ci.WAITS]))


class Scripts(unittest.TestCase):
    """An install gets the scripts of this commit, all of them and no others."""

    def test_scripts_replace_those_of_another_commit(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            target = ci.resources(Path(folder))
            target.mkdir(parents=True)
            kept = target / "scripts/addons_core/cycles/engine.py"
            for path in (kept, target / "scripts/modules/agent/gone.py"):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            (target / "scripts.txt").write_text("scripts/modules/agent/gone.py\n", encoding="utf-8")
            with mock.patch.object(ci, "INSTALL", Path(folder)), contextlib.redirect_stdout(io.StringIO()):
                ci.scripts()
            self.assertTrue(kept.is_file(), "what the build made stays")
            self.assertFalse((target / "scripts/modules/agent/gone.py").exists())
            self.assertEqual((target / "scripts/modules/agent/image.py").read_bytes(),
                             (ci.SOURCE / "scripts/modules/agent/image.py").read_bytes())
            self.assertFalse((target / "scripts/addons_core/bl_pkg/tests").exists())
            self.assertTrue((target.parent / "portable").is_dir(), "its settings stay with it")

    def test_without_a_build(self) -> None:
        with mock.patch.object(ci, "INSTALL", Path("/nowhere")), self.assertRaisesRegex(SystemExit, "no build"):
            ci.scripts()


class Godot(unittest.TestCase):
    """The game engine is told to the steps that follow."""

    def test_where_it_is(self) -> None:
        def got(_script: str, told: Path) -> None:
            told.write_text("/there/Godot é", encoding="utf-8")

        with tempfile.TemporaryDirectory() as folder:
            steps = Path(folder) / "env"
            steps.write_text("A=1\n", encoding="utf-8")
            with (mock.patch.object(ci, "in_blender", got), mock.patch.dict(os.environ, {"GITHUB_ENV": str(steps)}),
                  contextlib.redirect_stdout(io.StringIO())):
                ci.main(["godot"])
            self.assertEqual(steps.read_text(encoding="utf-8"), "A=1\nAGENT_GODOT=/there/Godot é\n")


class Runner(unittest.TestCase):
    """Which tests run where, and what is said of them."""

    def test_the_timed_run_alone(self) -> None:
        timed = {test.name for kind in ("blender", "tools") for test in run_tests.tests_of(kind) if run_tests.is_timed(test)}
        self.assertIn("test_mesh_maps", timed)
        self.assertNotIn("test_mocap_retarget", timed)
        self.assertNotIn("test_ci", timed)
        ran: list[tuple[list[str], int]] = []

        def note(tests: list[run_tests.Test], jobs: int, timeout: float) -> list[run_tests.Outcome]:
            ran.append(([test.name for test in tests], jobs))
            return [run_tests.Outcome(test, timeout) for test in tests]

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(run_tests, "run_all", note), \
                mock.patch.object(run_tests, "LOGS", Path(folder)), mock.patch.object(run_tests, "BLENDER", Path(__file__)), \
                mock.patch.dict(os.environ, {"GITHUB_ACTIONS": ""}), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run_tests.main(["test_m*", "--jobs", "3"]), 0)
        (together, several), (alone, one) = ran
        self.assertEqual((several, one), (3, 1))
        self.assertIn("test_mesh_maps", alone)
        self.assertIn("test_mocap_retarget", together)
        self.assertEqual(set(alone), {name for name in timed if name.startswith("test_m")})

    def test_shards_hold_every_test_once(self) -> None:
        tests = run_tests.tests_of("blender")
        self.assertGreater(len(tests), 100)
        for parts in (1, 3, 4):
            shards = [run_tests.shard(tests, part, parts) for part in range(1, parts + 1)]
            self.assertEqual(sorted(test.name for shard in shards for test in shard), sorted(test.name for test in tests))
            loads = [sum(run_tests.SLOW.get(test.name, run_tests.USUAL) for test in shard) for shard in shards]
            self.assertLessEqual(max(loads) - min(loads), run_tests.USUAL)

    def test_the_slow_ones_exist(self) -> None:
        self.assertLessEqual(set(run_tests.SLOW), {test.name for test in run_tests.tests_of("blender")})
        for path in run_tests.TOOLS:
            self.assertTrue((run_tests.SOURCE / path).is_file(), path)

    def test_parts(self) -> None:
        self.assertEqual(run_tests.part_of("2/4"), (2, 4))
        for wrong in ("0/4", "5/4", "2", "a/b", "2/", "-1/4"):
            with self.subTest(wrong=wrong), self.assertRaises(argparse.ArgumentTypeError):
                _ = run_tests.part_of(wrong)

    def test_a_failure_is_told_whole(self) -> None:
        """By how much numbers differ stands below the line with the error's name, after an empty one."""
        line, rule = "=" * 70, "-" * 70
        first = ["FAIL: test_it (some.Tests.test_it)", "Traceback (most recent call last):", "AssertionError: ", "Arrays are not equal",
                 "Max absolute difference among violations: 1.2e-07"]
        second = ["ERROR: test_more (some.Tests.test_more)", "KeyError: 'x'"]
        log = ["Blender 5.4", "warm-up", "Error: No active object", line, first[0], rule, *first[1:3], "", *first[3:], "", line, second[0], rule, second[1], "",
               rule, "Ran 3 tests in 1.2s", "", "FAILED (failures=1, errors=1)", "Blender quit"]
        self.assertEqual(run_tests.telling(log), ["Error: No active object", *first, *second, "FAILED (failures=1, errors=1)"])
        self.assertEqual(run_tests.telling(["nothing", "special"]), ["nothing", "special"])

    def outcome(self, code: str, timeout: float = 30.0) -> run_tests.Outcome:
        """How a Python program goes as a test."""
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(run_tests, "LOGS", Path(folder)):
            return run_tests.run(run_tests.Test("a", (sys.executable, "-c", code)), timeout)

    def test_outcomes(self) -> None:
        self.assertEqual(self.outcome("print('Error in a test that passes')").why, "")
        failed = self.outcome("print('one\\nERROR: two\\nthree'); raise SystemExit(3)").why
        self.assertEqual(failed.splitlines(), ["exit code 3", "ERROR: two"])
        self.assertEqual(self.outcome("print('x'); raise SystemExit(3)").why.splitlines(), ["exit code 3", "x"])
        self.assertIn("cannot start", run_tests.run(run_tests.Test("b", ("/nowhere/blender",)), 1.0).why
                      if run_tests.LOGS.is_dir() else "cannot start")

    def test_a_hanging_test_is_stopped_with_what_it_started(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            seen = Path(folder) / "seen"
            child = f"import pathlib, time; time.sleep(3); pathlib.Path({str(seen)!r}).touch()"
            start = time.monotonic()
            why = self.outcome(f"import subprocess, sys; subprocess.run([sys.executable, '-c', {child!r}])", 1.0).why
            self.assertLess(time.monotonic() - start, 2.9)
            self.assertIn("still running after 1 s", why)
            time.sleep(2.5)
            self.assertFalse(seen.exists(), "the program it started went on")

    def test_github_is_told(self) -> None:
        test = run_tests.Test("test_a", ())
        with tempfile.TemporaryDirectory() as folder:
            page = Path(folder) / "page.md"
            with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(page)}), \
                    contextlib.redirect_stdout(io.StringIO()) as said:
                run_tests.on_github([run_tests.Outcome(test, 1.0, "exit code 1\n50% off"), run_tests.Outcome(test, 1.0)], "Linux")
                run_tests.on_github([run_tests.Outcome(test, 1.0)], "macOS")
            self.assertEqual(said.getvalue(), "::error title=test_a (Linux)::test_a: exit code 1%0A50%25 off\n")
            text = page.read_text(encoding="utf-8")
        self.assertIn("### Linux: 1 of 2 failed", text)
        self.assertIn("50% off", text)
        self.assertIn("### macOS: all 1 passed", text)

    def test_no_such_test(self) -> None:
        with mock.patch.object(run_tests, "BLENDER", Path(sys.executable)), \
                contextlib.redirect_stderr(io.StringIO()) as said:
            self.assertEqual(run_tests.main(["test_nothing_like_this"]), 2)
        self.assertIn("No test files match", said.getvalue())


class Workflows(unittest.TestCase):
    """The workflow files name programs that are there."""

    def test_every_action_is_pinned(self) -> None:
        listed = subprocess.run(["git", "ls-files", ".github"], cwd=ci.SOURCE, check=True, capture_output=True, text=True)
        files = [ci.SOURCE / name for name in listed.stdout.split() if name.endswith(".yml")]
        for path in files:
            for line in path.read_text(encoding="utf-8").splitlines():
                _, found, used = line.partition("uses: ")
                if found and not used.startswith("./"):
                    # A tag can be moved to other code; a commit cannot.
                    self.assertRegex(used, r"^[\w./-]+@[0-9a-f]{40} # v[\d.]+$", path.name)


if __name__ == "__main__":
    _ = unittest.main()
