# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportImplicitRelativeImport=false, reportUninitializedInstanceVariable=false
# pyright: reportUnannotatedClassAttribute=false, reportUnusedCallResult=false

"""
The check against the newest Blender (``upstream.py``), on small repositories that stand for Blender's and this one,
and a stand-in for GitHub::

    python3 tools/agent/test_upstream.py
"""

import contextlib
import io
import json
import os
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from typing import Any, override
from unittest import mock

import upstream

IDENTITY = {f"GIT_{role}_{what}": value for role in ("AUTHOR", "COMMITTER")
            for what, value in (("NAME", "a"), ("EMAIL", "a@example.com"))}
COMMIT = {"commit": "c" * 40, "date": "2026-12-25", "title": "Nodes: Something *new*"}
OLDER = {"commit": "d" * 40, "date": "2026-12-18", "title": "Older"}


class Case(unittest.TestCase):
    @override
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.blender, self.ours = self.folder / "blender", self.folder / "ours"
        # Nobody's settings, no GitHub, and no tidying that goes on in the background when Git is done: it would
        # still write to the folder as it is deleted.
        self.enterContext(mock.patch.dict(os.environ, {
            **IDENTITY, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull,
            "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "maintenance.auto", "GIT_CONFIG_VALUE_0": "false"}))
        for name in ("GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY"):
            os.environ.pop(name, None)

    def git(self, folder: Path, *args: str) -> str:
        return subprocess.run(["git", *args], cwd=folder, check=True, capture_output=True, text=True).stdout.strip()

    def commit(self, folder: Path, **files: str) -> str:
        """Commit files, ``__`` in their names for ``/``; the commit's number."""
        for name, text in files.items():
            path = folder / (name.replace("__", "/") + ".cc")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        self.git(folder, "add", "-A")
        self.git(folder, "commit", "-qm", f"Change {' and '.join(files)}")
        return self.git(folder, "rev-parse", "HEAD")

    def repositories(self) -> None:
        """Blender with two files and a version, and this source, a copy with one of them changed."""
        self.blender.mkdir()
        self.git(self.blender, "init", "-q", "-b", "main")
        header = self.blender / upstream.HEADER
        header.parent.mkdir(parents=True)
        header.write_text("#define BLENDER_VERSION 504\n", encoding="utf-8")
        self.commit(self.blender, mesh="1\n2\n3\n4\n5\n6\n7\n", node="a\n")
        self.git(self.folder, "clone", "-q", str(self.blender), "ours")
        self.commit(self.ours, mesh="1\n2\n3\n4\n5\n6\nseven\n", agent="ours\n")
        self.enterContext(mock.patch.object(upstream, "SOURCE", self.ours))
        self.enterContext(mock.patch.object(upstream, "BLENDER", self.blender.as_uri()))


class Look(Case):
    def test_nothing_new(self) -> None:
        self.repositories()
        found = upstream.look(to=self.folder / "to")
        self.assertEqual((found["behind"], found["stop"], found["tested"], found["both"]), (0, None, None, []))
        self.assertEqual([path.name for path in (self.folder / "to").iterdir()], ["found.json"])
        self.assertIn("has all of Blender", upstream.looked(found))

    def test_merge_is_made_beside_the_branch(self) -> None:
        self.repositories()
        self.commit(self.blender, mesh="one\n2\n3\n4\n5\n6\n7\n")
        header = self.blender / upstream.HEADER
        header.write_text("#define BLENDER_VERSION 505\n", encoding="utf-8")
        newest = self.commit(self.blender, node="b\n")
        before, status = self.git(self.ours, "rev-parse", "HEAD"), self.git(self.ours, "status", "--porcelain")
        found = upstream.look(to=self.folder / "to")
        self.assertEqual(found["tested"]["commit"], newest)
        self.assertEqual((found["behind"], found["version"], found["stop"], found["both"]), (2, "5.5", None, ["mesh.cc"]))
        self.assertEqual(json.loads((self.folder / "to" / "found.json").read_text(encoding="utf-8")), found)
        self.assertEqual((self.git(self.ours, "rev-parse", "HEAD"), self.git(self.ours, "status", "--porcelain")),
                         (before, status))
        self.assertEqual(self.git(self.ours, "for-each-ref", "refs/agent"), "")
        self.assertIn("2 commits are not in it yet", upstream.looked(found))
        # A checkout of this source's last commit alone, as GitHub's machines have, can take it.
        other = self.folder / "other"
        self.git(self.folder, "clone", "-q", "--depth", "1", self.ours.as_uri(), "other")
        self.git(other, "fetch", "-q", str(self.folder / "to" / upstream.BUNDLE), upstream.REF)
        self.git(other, "checkout", "-q", "--detach", "FETCH_HEAD")
        self.assertEqual((other / "mesh.cc").read_text(encoding="utf-8"), "one\n2\n3\n4\n5\n6\nseven\n")
        self.assertEqual((other / "node.cc").read_text(encoding="utf-8"), "b\n")
        self.assertEqual(self.git(other, "rev-parse", "HEAD~1"), before)

    def test_first_that_cannot_be_merged(self) -> None:
        self.repositories()
        made = [self.commit(self.blender, node=f"{n}\n") for n in range(5)]
        made.append(self.commit(self.blender, mesh="1\n2\n3\n4\n5\n6\n7 of Blender\n"))
        made += [self.commit(self.blender, node=f"{n}\n") for n in range(5, 9)]
        found = upstream.look(to=self.folder / "to")
        self.assertEqual((found["newest"]["commit"], found["stop"]["commit"], found["tested"]["commit"]),
                         (made[-1], made[5], made[4]))
        self.assertEqual([[line.split(" ", 1)[1] for line in ours] for ours in [found["stop"]["files"]["mesh.cc"]]],
                         [["Change mesh and agent"]])
        text = upstream.looked(found)
        self.assertIn("cannot be merged by itself", text)
        self.assertIn("- `mesh.cc`\n  - ", text)
        self.assertTrue((self.folder / "to" / upstream.BUNDLE).is_file())
        # Looking for something: one commit, by its number.
        self.assertEqual(upstream.look(made[2])["tested"]["commit"], made[2])

    def test_nothing_can_be_merged(self) -> None:
        self.repositories()
        first = self.commit(self.blender, mesh="none of it\n")
        found = upstream.look(to=self.folder / "to")
        self.assertEqual((found["stop"]["commit"], found["tested"]), (first, None))
        self.assertFalse((self.folder / "to" / upstream.BUNDLE).exists())

    def test_part_of_the_history(self) -> None:
        self.repositories()
        self.git(self.folder, "clone", "-q", "--depth", "1", self.ours.as_uri(), "short")
        with mock.patch.object(upstream, "SOURCE", self.folder / "short"), self.assertRaisesRegex(SystemExit, "--unshallow"):
            upstream.look()

    def test_program(self) -> None:
        self.repositories()
        output = self.folder / "output"
        with mock.patch.dict(os.environ, {"GITHUB_OUTPUT": str(output)}), contextlib.redirect_stdout(io.StringIO()):
            upstream.main(["look"])
            self.commit(self.blender, node="b\n")
            upstream.main(["look", "--to", str(self.folder / "to")])
        self.assertEqual(output.read_text(encoding="utf-8"), "test=false\ntest=true\n")


def found_with(**changes: Any) -> dict[str, Any]:
    return {"asked": "main", "newest": COMMIT, "ours": OLDER, "base": OLDER, "behind": 40, "version": "5.5",
            "stop": None, "tested": COMMIT, "both": ["CMakeLists.txt"], **changes}


class Judge(unittest.TestCase):
    def test_words(self) -> None:
        stop = {**COMMIT, "files": {"mesh.cc": ["abc Ours"]}}
        build: dict[str, list[str]] = {"Linux / Build": []}
        tests = {"Linux / Tests 1": ["test_city"], "Linux / Tests 2": ["test_toon"]}
        cases: tuple[tuple[dict[str, Any] | None, dict[str, list[str]], set[str], str, str], ...] = (
                (found_with(), {}, set(), "", "all passed"),
                (found_with(tested=None, behind=0), {}, set(), "", "has all of Blender"),
                (None, {"Merge": []}, set(), "The check against the newest Blender did not run", "the run"),
                (found_with(), build, set(), "This source does not build with the newest Blender", "*Linux / Build* failed"),
                (found_with(), tests, set(), "2 tests fail with the newest Blender", "`test_city` fails"),
                (found_with(), tests, {"test_toon"}, "1 test fails with the newest Blender", "not new: `test_toon`"),
                (found_with(), tests, {"test_toon", "test_city"}, "", "not new: `test_city`, `test_toon`"),
                (found_with(), {"Linux / Download": []}, set(), "The check against the newest Blender failed", "Download"),
                (found_with(stop=stop), {}, set(), "The newest Blender cannot be merged by itself", "all passed"),
                (found_with(stop=stop, tested=None), {}, set(), "The newest Blender cannot be merged by itself", "`mesh.cc`"))
        for found, failed, known, title, words in cases:
            with self.subTest(title, words=words):
                said, text = upstream.judged(found, failed, known, OLDER, "https://example.com/run")
                self.assertEqual(said, title)
                self.assertIn(words, text)
                self.assertEqual("git merge FETCH_HEAD" in text, bool(title) and found is not None)

    def test_what_changed_since(self) -> None:
        text = upstream.judged(found_with(), {"Linux / Build": []}, set(), OLDER, "")[1]
        self.assertIn(f"/compare/{'d' * 12}...{'c' * 12}", text)
        self.assertNotIn("/compare/", upstream.judged(found_with(), {"Linux / Build": []}, set(), None, "")[1])
        self.assertNotIn("*Nodes: Something *new**", text)  # a title does not break the words around it

    def test_long_lists_are_cut(self) -> None:
        text = upstream.looked(found_with(both=[f"file{n}" for n in range(100)]))
        self.assertIn("100 files", text)
        self.assertIn("... and 70 more", text)


class GitHub:
    """What of GitHub ``upstream.py`` asks, and what it wrote there."""

    def __init__(self, failed: dict[str, list[str]], on_main: list[str], issue: dict[str, Any] | None) -> None:
        self.failed, self.on_main, self.issue = failed, on_main, issue
        self.wrote: list[tuple[str, str, dict[str, str]]] = []

    def __call__(self, path: str, method: str = "GET", **fields: str) -> Any:
        if method != "GET":
            self.wrote.append((method, path, fields))
            return None
        if path.startswith("actions/runs/7/jobs"):
            return {"jobs": [{"id": n, "name": name, "conclusion": "failure" if self.failed[name] else "cancelled"}
                             for n, name in enumerate(self.failed)]
                    + [{"id": 99, "name": "Tell", "conclusion": None}]}
        if path.startswith("actions/runs/6/jobs"):
            return {"jobs": [{"id": 50, "name": "Linux / Tests 1", "conclusion": "failure"}]}
        if path.startswith("check-runs/"):
            number = int(path.split("/")[1])
            tests = self.on_main if number == 50 else list(self.failed.values())[number]
            return [{"title": f"{test} (Linux, part 1)"} for test in tests] + [{"title": ".github"}, {"title": None}]
        if path.startswith("actions/workflows/agent.yml/runs"):
            return {"workflow_runs": [{"id": 6, "conclusion": "failure"}]}
        if path.startswith("actions/artifacts?"):
            return {"artifacts": [{"id": 3, "expired": False, "created_at": "2026-12-01"},
                                  {"id": 4, "expired": False, "created_at": "2026-12-18"},
                                  {"id": 5, "expired": True, "created_at": "2026-12-20"}]}
        if path == "actions/artifacts/4/zip":
            file = io.BytesIO()
            with zipfile.ZipFile(file, "w") as files:
                files.writestr(upstream.FOUND, json.dumps(found_with(tested=None)))  # there was no new one then
            return file.getvalue()
        if path.startswith("issues?"):
            return [{"number": 1, "body": None, "state": "open"}, *([self.issue] if self.issue else [])]
        if path == "actions/runs/7":
            return {"run_started_at": "2026-12-25T02:00:00Z"}
        if path.startswith("actions/caches"):
            return {"actions_caches": [
                {"id": 1, "key": "blender-linux-abc", "created_at": "2026-12-25T04:00:00Z"},
                {"id": 2, "key": "compiled-Linux-linux-abc-7-1", "created_at": "2026-12-25T04:00:00Z"},
                {"id": 3, "key": "blender-linux-abc", "created_at": "2026-12-24T04:00:00Z"},
                {"id": 4, "key": "blender-linux-def", "created_at": "2026-12-25T04:00:00Z"}]}
        raise AssertionError(path)


class Tell(Case):
    def tell(self, *args: str, failed: dict[str, list[str]] | None = None, on_main: list[str] | None = None,
             issue: str = "") -> GitHub:
        """What is written to GitHub after a run; ``issue``: the state of the one there is."""
        to = self.folder / "to"
        to.mkdir(exist_ok=True)
        (to / upstream.FOUND).write_text(json.dumps(found_with()), encoding="utf-8")
        github = GitHub(failed or {}, on_main or [], {"number": 8, "state": issue, "body": upstream.MARK} if issue else None)
        self.output, self.page = self.folder / "output", self.folder / "page"
        for file in (self.output, self.page):
            file.unlink(missing_ok=True)
        with (mock.patch.object(upstream, "github", github), contextlib.redirect_stdout(io.StringIO()),
              mock.patch.dict(os.environ, {
                  "GITHUB_RUN_ID": "7", "GITHUB_REPOSITORY": "a/b", "GITHUB_SERVER_URL": "https://example.com",
                  "GITHUB_OUTPUT": str(self.output), "GITHUB_STEP_SUMMARY": str(self.page)})):
            upstream.main(["tell", "--from", str(to), *args])
        return github

    def test_one_issue(self) -> None:
        tests = {"Linux / Tests 1": ["test_city", "test_toon"]}
        self.assertEqual(self.tell().wrote, [])
        self.assertEqual(self.output.read_text(encoding="utf-8"), "works=true\n")
        self.assertIn("Works with the newest Blender", self.page.read_text(encoding="utf-8"))
        self.assertEqual(self.tell(issue="closed").wrote, [])

        (method, path, fields), = self.tell(failed=tests, on_main=["test_toon"]).wrote
        self.assertEqual((method, path, fields["title"]), ("POST", "issues", "1 test fails with the newest Blender"))
        self.assertIn(upstream.MARK, fields["body"])
        self.assertIn(f"/compare/{'d' * 12}...", fields["body"])
        self.assertEqual(self.output.read_text(encoding="utf-8"), "works=false\n")

        (method, path, fields), = self.tell(failed=tests, issue="closed").wrote
        self.assertEqual((method, path, fields["state"]), ("PATCH", "issues/8", "open"))
        self.assertEqual([(method, path) for method, path, _ in self.tell(issue="open").wrote],
                         [("POST", "issues/8/comments"), ("PATCH", "issues/8")])

    def test_only_say(self) -> None:
        self.assertEqual(self.tell("--only-say", failed={"Linux / Build": []}).wrote, [])
        self.assertIn("does not build", self.page.read_text(encoding="utf-8"))
        self.assertEqual(self.tell("--only-say").wrote, [])
        self.assertEqual(self.output.read_text(encoding="utf-8"), "works=false\n")  # not the newest: nothing to compare with

    def test_tidy(self) -> None:
        github = GitHub({}, [], None)
        with (mock.patch.object(upstream, "github", github), contextlib.redirect_stdout(io.StringIO()),
              mock.patch.dict(os.environ, {"GITHUB_RUN_ID": "7"})):
            upstream.main(["tidy", "linux-abc"])
        self.assertEqual([path for _, path, _ in github.wrote], ["actions/caches/1", "actions/caches/2"])


if __name__ == "__main__":
    unittest.main()
