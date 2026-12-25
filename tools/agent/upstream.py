# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Whether this source still goes together with the newest Blender, which it is a changed copy of::

    python3 tools/agent/upstream.py look                   what is new there, and whether it can be merged
    python3 tools/agent/upstream.py look --to FOLDER       ... and the merge itself, for other checkouts to take
    python3 tools/agent/upstream.py tell --from FOLDER     what came of building and testing it, in an issue

Nothing is merged into your branch or your files: the merge is made beside them, among Git's objects.
``look`` needs the whole history (``git clone --filter=blob:none`` gets it without the old files) and
takes ``--commit`` for another of Blender's commits than the newest. When that one cannot be merged by
itself, ``look`` finds the first that cannot, and goes on with the one before.

GitHub's machines do both every week (``.github/workflows/agent_upstream.yml``): what ``look --to``
wrote is built and tested between them, and ``tell`` keeps one issue that says how it stands, open only
while something does not work.
"""

import argparse
import io
import json
import os
import re
import subprocess
import sys
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

SOURCE = Path(__file__).resolve().parents[2]
BLENDER = "https://github.com/blender/blender"
HEADER = "source/blender/blenkernel/BKE_blender_version.h"
#: The name the merge has in the file ``look`` writes, the files it writes, and what a good run is kept as.
REF = "refs/agent/upstream"
BUNDLE, FOUND, WORKS = "source.bundle", "found.json", "upstream-works"
#: How the issue is known again.
MARK = "<!-- agent-upstream -->"
#: The most files, or commits, or lines named one by one.
MOST = 30


# -- Git ------------------------------------------------------------------------------------------


def git(*args: str, fine: Sequence[int] = (0,), env: Mapping[str, str] | None = None) -> str:
    """What a git command prints. :raises SystemExit: When it ends with a code that is not ``fine``."""
    done = subprocess.run(["git", *args], cwd=SOURCE, check=False, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", env={**os.environ, **(env or {})})
    if done.returncode not in fine:
        raise SystemExit(f"git {args[0]} failed: {done.stderr.strip()[-2000:]}")
    return done.stdout.strip()


def lines(*args: str) -> list[str]:
    """What a git command prints, line by line."""
    return git(*args).splitlines()


def about(commit: str) -> dict[str, str]:
    """A commit's number, day and title."""
    number, day, title = git("log", "-1", "--format=%H%x09%cs%x09%s", commit).split("\t", 2)
    return {"commit": number, "date": day, "title": title}


def version(tree: str) -> str:
    """The version of Blender a tree is, such as ``"5.4"``."""
    found = re.search(r"^#define BLENDER_VERSION (\d+)$", git("show", f"{tree}:{HEADER}"), re.MULTILINE)
    return f"{int(found.group(1)) // 100}.{int(found.group(1)) % 100}" if found else "?"


def fetch(commit: str) -> str:
    """Get one of Blender's branches or commits, and the number of that commit."""
    if git("rev-parse", "--is-shallow-repository") == "true":
        raise SystemExit("this clone has only the last commits, and a merge needs the history back to Blender's: "
                         "git fetch --unshallow, or a new git clone --filter=blob:none")
    # In a clone without the old files, do not get them now either.
    partial = git("config", "--get-regexp", r"^remote\..*\.promisor$", fine=(0, 1))
    git("fetch", "--quiet", "--no-tags", *(["--filter=blob:none"] if partial else []), BLENDER, commit)
    return git("rev-parse", "FETCH_HEAD")


def merged(ours: str, theirs: str) -> tuple[str, list[str]]:
    """The files of two commits merged, as a tree, and those of them Git cannot merge by itself."""
    tree, *files = git("merge-tree", "--write-tree", "--name-only", "--no-messages", "-z", ours, theirs,
                       fine=(0, 1)).strip("\0").split("\0")
    return tree, files


def first_stop(ours: str, commits: Sequence[str]) -> int:
    """Which of Blender's commits, oldest first, is the first that cannot be merged; the last one cannot."""
    low, high = 0, len(commits) - 1
    while low < high:
        middle = (low + high) // 2
        if merged(ours, commits[middle])[1]:
            high = middle
        else:
            low = middle + 1
    return low


# -- Looking --------------------------------------------------------------------------------------


def look(commit: str = "main", to: Path | None = None) -> dict[str, Any]:
    """
    Merge one of Blender's commits with this source, nowhere but among Git's objects.

    :param to: Write what was found there (``found.json``), and the merge as one commit upon this
        source's (``source.bundle``), when there is something to test.
    :return: ``asked`` (``commit``), ``newest`` (the commit it is), ``ours``, ``base`` (the last of Blender's commits this
        source has), ``behind`` (how many it has not), ``version``, ``stop`` (the first commit that
        cannot be merged, with its ``files`` and who changed them here; None when all can),
        ``tested`` (the last that can; None when there is no new one) and ``both`` (the files changed
        there and here, which Git merged by itself).
    """
    theirs, ours = fetch(commit), git("rev-parse", "HEAD")
    base = git("merge-base", ours, theirs)
    # Blender's own line of commits: what a branch brought counts as its merge.
    commits = lines("rev-list", "--first-parent", "--reverse", f"{ours}..{theirs}")
    found: dict[str, Any] = {
        "asked": commit, "newest": about(theirs), "ours": about(ours), "base": about(base),
        "behind": int(git("rev-list", "--count", f"{ours}..{theirs}")),
        "version": version(ours), "stop": None, "tested": None, "both": []}
    tree, files = merged(ours, theirs) if commits else ("", [])
    last = theirs
    if files:
        at = first_stop(ours, commits)
        _, files = merged(ours, commits[at])
        found["stop"] = {**about(commits[at]), "files": {
            name: lines("log", "-3", "--no-merges", "--format=%h %s", f"{base}..{ours}", "--", name) for name in files}}
        last = commits[at - 1] if at else ""
        tree = merged(ours, last)[0] if last else ""
    if commits and last:
        changed = set(lines("diff", "--name-only", base, last))
        found |= {"tested": about(last), "version": version(tree),
                  "both": sorted(changed & set(lines("diff", "--name-only", base, ours)))}
    if to is not None:
        to.mkdir(parents=True, exist_ok=True)
        if found["tested"]:
            bundle(tree, ours, f"Blender's {last}, merged to be tested", to / BUNDLE)
        (to / FOUND).write_text(json.dumps(found, indent=1), encoding="utf-8")
    return found


def bundle(tree: str, ours: str, title: str, target: Path) -> None:
    """A tree as one commit upon ``ours``, in a file that a checkout of ``ours`` alone can fetch from."""
    who = {f"GIT_{role}_{what}": value for role in ("AUTHOR", "COMMITTER")
           for what, value in (("NAME", "BlenderAgent"), ("EMAIL", "agent@localhost"))}
    git("update-ref", REF, git("commit-tree", tree, "-p", ours, "-m", title, env=who))
    try:
        git("bundle", "create", "--quiet", str(target.resolve()), REF, f"^{ours}")
    finally:
        git("update-ref", "-d", REF)


def named(commit: Mapping[str, str]) -> str:
    """A commit of Blender's as one says it, with a link."""
    return f"[`{commit['commit'][:10]}`]({BLENDER}/commit/{commit['commit']}) of {commit['date']}, " \
           f"*{commit['title'].replace('*', '')}*"


def some(items: Sequence[str]) -> list[str]:
    """Not more of a list than one reads."""
    return [*items[:MOST], *([f"... and {len(items) - MOST} more"] if len(items) > MOST else [])]


def looked(found: Mapping[str, Any]) -> str:
    """What ``look`` found, in Markdown."""
    which = "newest commit" if found["asked"] == "main" else f"`{found['asked']}`"
    n = found["behind"]
    text = [f"Blender's {which} is {named(found['newest'])}. This source has {named(found['base'])}, and "
            f"{n} {'commits are' if n != 1 else 'commit is'} not in it yet." if n else
            f"This source has all of Blender up to {named(found['newest'])}."]
    stop = found["stop"]
    if stop:
        text += [f"**It cannot be merged by itself** from {named(stop)} on. Changed there and here:", "\n".join(
            f"- `{name}`{''.join(f'\n  - {each}' for each in ours)}" for name, ours in list(stop["files"].items())[:MOST])]
        text += [f"The last that can is {named(found['tested'])}."] if found["tested"] else []
    if found["both"]:
        text += ["<details><summary>Changed there and here, and merged by itself: the first places to look when "
                 f"something broke ({len(found['both'])} files)</summary>\n\n"
                 + "\n".join(f"- `{name}`" if not name.startswith("...") else name for name in some(found["both"]))
                 + "\n\n</details>"]
    return "\n\n".join(text)


# -- Telling --------------------------------------------------------------------------------------


def github(path: str, method: str = "GET", **fields: str) -> Any:
    """Ask GitHub's API about this repository; the bytes of a file, else what it says."""
    asked = ["gh", "api", "--method", method, f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}"]
    asked += [part for name, value in fields.items() for part in ("--raw-field", f"{name}={value}")]
    said = subprocess.run(asked, check=True, stdout=subprocess.PIPE).stdout
    return said if path.endswith("/zip") else json.loads(said or b"null")


def failures(run: str) -> dict[str, list[str]]:
    """The jobs of a run that failed, each with the tests that did."""
    failed: dict[str, list[str]] = {}
    for job in github(f"actions/runs/{run}/jobs?per_page=100")["jobs"]:
        # One that took too long counts as cancelled; when a person cancels the run, nothing is told.
        if job["conclusion"] in {"failure", "timed_out", "cancelled"}:
            notes = github(f"check-runs/{job['id']}/annotations?per_page=100")
            # run_tests.py notes each test that failed as "name (system, part)".
            failed[job["name"]] = sorted({str(note["title"]).split(" (")[0] for note in notes
                                          if str(note["title"]).startswith(("test_", "mcp_smoke"))})
    return failed


def on_main() -> set[str]:
    """The tests that fail in the last finished run on this source's own main: no news from Blender."""
    runs = github("actions/workflows/agent.yml/runs?branch=main&event=push&status=completed&per_page=1")["workflow_runs"]
    return {test for run in runs if run["conclusion"] == "failure" for tests in failures(str(run["id"])).values()
            for test in tests}


def last_good() -> dict[str, str] | None:
    """The last of Blender's commits that worked, from what that run kept."""
    kept = [each for each in github(f"actions/artifacts?name={WORKS}&per_page=5")["artifacts"] if not each["expired"]]
    if not kept:
        return None
    newest = max(kept, key=lambda each: each["created_at"])
    with zipfile.ZipFile(io.BytesIO(github(f"actions/artifacts/{newest['id']}/zip"))) as files:
        found = json.loads(files.read(FOUND))
    good: dict[str, str] = found["tested"] or found["base"]  # without a new one, the last that is in this source
    return good


def judged(found: Mapping[str, Any] | None, failed: Mapping[str, list[str]], known: set[str],
           good: Mapping[str, str] | None, page: str) -> tuple[str, str]:
    """
    What to say of a run.

    :param found: What ``look`` found, None when it did not come to an end.
    :param failed: The jobs that failed, with the tests that did.
    :param known: The tests that fail without the newest Blender too.
    :param good: The last of Blender's commits that worked.
    :param page: The run's address.
    :return: A title, empty when all is well, and the text.
    """
    if found is None:
        return "The check against the newest Blender did not run", f"See [the run]({page})."
    fresh = sorted({test for tests in failed.values() for test in tests} - known)
    old = sorted({test for tests in failed.values() for test in tests} & known)
    # A job that failed though none of its tests did: it did not get as far.
    broken = [job for job, tests in failed.items() if not tests]
    title = ("The newest Blender cannot be merged by itself" if found["stop"] else
             "This source does not build with the newest Blender" if any("Build" in job for job in broken) else
             f"{len(fresh)} test{'s fail' if len(fresh) != 1 else ' fails'} with the newest Blender" if fresh else
             "The check against the newest Blender failed" if broken else "")
    text = [looked(found)]
    tested = found["tested"]
    if tested and not failed:
        text.append(f"Built and tested with {named(tested)} (Blender {found['version']}): all passed.")
    elif tested:
        text.append(f"**Built and tested with {named(tested)}** (Blender {found['version']}):")
        told = [f"- `{test}` fails" for test in some(fresh)]
        told += [f"- *{job}* failed" for job in broken]
        told += [f"- not new: {', '.join(f'`{test}`' for test in some(old))} on this source's own main too"] if old else []
        text.append("\n".join(told))
        if good and good["commit"] != tested["commit"]:
            text.append(f"The last that worked was {named(good)}: "
                        f"[what changed since]({BLENDER}/compare/{good['commit'][:12]}...{tested['commit'][:12]}).")
    if title and tested:
        text.append("To have the same on your computer:\n\n```sh\n"
                    f"git fetch {BLENDER} {(found['stop'] or tested)['commit']}\ngit merge FETCH_HEAD\n```")
    elif title:
        text.append(f"To see it on your computer:\n\n```sh\ngit fetch {BLENDER} {found['stop']['commit']}\n"
                    "git merge FETCH_HEAD\n```")
    text.append(f"[The run]({page}) has the logs.")
    return title, "\n\n".join(text)


def tell(folder: Path, only_say: bool = False) -> str:
    """
    Judge this run, and bring the issue in line: opened or renewed when something is wrong, closed when not.

    :param only_say: Leave the issue alone: the run was to look for something.
    :return: What is wrong; empty when all is well.
    """
    run = os.environ["GITHUB_RUN_ID"]
    page = f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{run}"
    file = folder / FOUND
    found = json.loads(file.read_text(encoding="utf-8")) if file.is_file() else None
    failed = failures(run)
    title, text = judged(found, failed, on_main() if failed else set(), last_good() if failed else None, page)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with Path(summary).open("a", encoding="utf-8") as out:
            out.write(f"### {title or 'Works with the newest Blender'}\n\n{text}\n")
    if only_say:
        return title
    issues = [each for each in github("issues?state=all&creator=github-actions%5Bbot%5D&per_page=100")
              if MARK in (each["body"] or "")]
    body = f"{text}\n\n{MARK}"
    if title and issues:
        github(f"issues/{issues[0]['number']}", "PATCH", title=title, body=body, state="open")
    elif title:
        github("issues", "POST", title=title, body=body)
    elif issues and issues[0]["state"] == "open":
        github(f"issues/{issues[0]['number']}/comments", "POST", body=text)
        github(f"issues/{issues[0]['number']}", "PATCH", state="closed")
    return title


# -- Tidying --------------------------------------------------------------------------------------


def tidy(key: str) -> None:
    """
    Throw away what this run kept to build faster next time: GitHub has room for so much of a
    repository, and it would push out what pull requests are built with. What was there before the
    run, or came of another one, stays.
    """
    start = github(f"actions/runs/{os.environ['GITHUB_RUN_ID']}")["run_started_at"]
    for cache in github("actions/caches?per_page=100")["actions_caches"]:
        if key in cache["key"] and cache["created_at"] >= start:
            print("no longer kept:", cache["key"])
            github(f"actions/caches/{cache['id']}", "DELETE")


def output(name: str, value: bool) -> None:
    """Tell the steps of the run that come after."""
    file = os.environ.get("GITHUB_OUTPUT")
    if file:
        with Path(file).open("a", encoding="utf-8") as out:
            out.write(f"{name}={str(value).lower()}\n")


def main(args: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="See whether this source goes together with the newest Blender.")
    steps = parser.add_subparsers(dest="step", required=True)
    step = steps.add_parser("look", help="what is new in Blender, and whether it can be merged")
    step.add_argument("--commit", default="main", help="another of Blender's branches or commits than its main")
    step.add_argument("--to", type=Path, help="a folder for what was found, and for the merge itself")
    step = steps.add_parser("tell", help="on GitHub: what came of building and testing it, in an issue")
    step.add_argument("--from", dest="folder", type=Path, required=True, help="the folder look wrote to")
    step.add_argument("--only-say", action="store_true", help="on the run's page, and not in an issue")
    step = steps.add_parser("tidy", help="on GitHub: throw away what this run kept for the next")
    step.add_argument("key", help="the name of what was built (ci.py key)")
    chosen = parser.parse_args(args)
    if chosen.step == "look":
        found = look(chosen.commit, chosen.to)
        output("test", found["tested"] is not None)
        print(looked(found))
    elif chosen.step == "tell":
        title = tell(chosen.folder, chosen.only_say)
        output("works", not title and not chosen.only_say)
        print(title or "works")
    else:
        tidy(chosen.key)
    return 0


if __name__ == "__main__":
    sys.exit(main())
