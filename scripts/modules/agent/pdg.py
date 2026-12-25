# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Batch task graphs, as in Houdini's PDG (TOPs): tasks of work items, each item run by a Python
script in its own background Blender, several at once, with results cached by content, so a
rerun redoes only what changed and what depends on it.

A task script defines ``run(item, inputs)``: ``item`` is the work item's dict, ``inputs`` maps
each upstream task's name to the list of its items' results; it returns a dict (JSON-able), its
result. It runs with the folder ``<cache_dir>/<task>/files`` as its working directory::

    # export.py
    import bpy

    def run(item, inputs):
        bpy.ops.wm.open_mainfile(filepath=item["blend"])
        bpy.ops.export_scene.fbx(filepath=item["blend"].replace(".blend", ".fbx"))
        return {"fbx": item["blend"].replace(".blend", ".fbx")}
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import bpy

from ._numbers import finite, shown
from ._result import returns

__all__ = (
    "RUNNER_VERSION",
    "STATUSES",
    "Task",
    "run_graph",
)

#: Part of every cache key: bump it when the worker protocol changes.
RUNNER_VERSION = "1"
#: A work item's status: ``done`` (ran now), ``cached`` (an identical run's result), ``failed``
#: (an error, a non-zero exit or a timeout, after its retries), ``skipped`` (an upstream failed).
STATUSES: tuple[str, ...] = ("done", "cached", "failed", "skipped")

_RUNNER = Path(__file__).with_name("_pdg_runner.py")
_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}")
_TAIL = 4000  # characters of a failed run's output kept in the manifest
_MAX_ITEMS = 100_000


@dataclass(frozen=True)
class Task:
    """
    A task: ``script``'s ``run(item, inputs)`` for each work item.

    :param name: Unique in the graph; letters, digits, ``_ . -`` (it names a folder).
    :param script: Path of the task's ``.py`` file.
    :param items: The work items (JSON-able dicts); default one empty item. Not with ``for_each``.
    :param upstream: Tasks (or their names) whose every item must finish first; their results
        are the ``inputs``.
    :param timeout: Seconds a run may take before it is killed (and fails).
    :param retries: Runs after a failure before the item counts as failed (0 to 10).
    :param for_each: The name of an upstream task: one work item per result of its items (the
        result is the item), instead of ``items``.
    """

    name: str
    script: str | Path
    items: Sequence[Mapping[str, Any]] | None = None
    upstream: Sequence[str | Task] = ()
    timeout: float = 600.0
    retries: int = 0
    for_each: str | None = None

    @property
    def upstream_names(self) -> list[str]:
        return [u if isinstance(u, str) else u.name for u in self.upstream]


@dataclass
class _Item:
    task: str
    index: int
    item: dict[str, Any]
    key: str = ""
    status: str = ""
    result: dict[str, Any] | None = None
    seconds: float = 0.0
    attempts: int = 0
    error: str = ""
    entry: str = ""


@dataclass
class _Run:
    """One graph run's settings, shared with the worker threads (which never touch bpy)."""

    folder: Path
    binary: Path
    environment: dict[str, str]
    runner: str
    scripts: dict[str, str] = field(default_factory=dict)  # task: script hash
    paths: dict[str, str] = field(default_factory=dict)  # task: script path, absolute


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json(value: Any, what: str) -> str:
    try:
        return json.dumps(value, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as ex:
        raise ValueError(f"{what} is not JSON-able: {ex}") from ex


def _check(tasks: Sequence[Task]) -> dict[str, Task]:
    """The tasks by name, validated, in an order where every task follows its upstream."""
    graph: dict[str, Task] = {}
    for task in tasks:
        if not isinstance(task, Task):  # pyright: ignore[reportUnnecessaryIsInstance]  # (callers over MCP are untyped)
            raise TypeError(f"tasks must be pdg.Task, not {type(task).__name__}")
        if not _NAME.fullmatch(task.name) or task.name in (".", "..", "manifest.json"):
            raise ValueError(f"task name {task.name!r}: 1 to 64 letters, digits, '_', '.' or '-', "
                             "and not manifest.json")
        if task.name in graph:
            raise ValueError(f"two tasks are named {task.name!r}")
        script = Path(bpy.path.abspath(str(task.script)))
        if script.suffix != ".py" or not script.is_file():
            raise ValueError(f"task {task.name!r}: script {str(script)!r} is not a .py file")
        if not (finite(task.timeout) and task.timeout > 0.0):
            raise ValueError(f"task {task.name!r}: timeout must be above 0 seconds, not {shown(task.timeout)}")
        if not 0 <= task.retries <= 10:
            raise ValueError(f"task {task.name!r}: retries must be 0 to 10, not {task.retries}")
        if task.for_each is not None:
            if task.items is not None:
                raise ValueError(f"task {task.name!r}: give items or for_each, not both")
            if task.for_each not in task.upstream_names:
                raise ValueError(f"task {task.name!r}: for_each {task.for_each!r} is not one of its upstream tasks")
        if task.items is not None:
            if len(task.items) > _MAX_ITEMS:
                raise ValueError(f"task {task.name!r}: at most {_MAX_ITEMS} items, not {len(task.items)}")
            for index, item in enumerate(task.items):
                if not isinstance(item, Mapping):  # pyright: ignore[reportUnnecessaryIsInstance]
                    raise TypeError(f"task {task.name!r}: item {index} is a {type(item).__name__}, not a dict")
                _ = _json(dict(item), f"task {task.name!r} item {index}")
        graph[task.name] = task
    for task in graph.values():
        for name in task.upstream_names:
            if name not in graph:
                raise ValueError(f"task {task.name!r}: unknown upstream task {name!r}")
    order: list[str] = []
    state: dict[str, int] = {}  # 1 visiting, 2 done

    def visit(name: str, path: list[str]) -> None:
        if state.get(name) == 2:
            return
        if state.get(name) == 1:
            cycle = path[path.index(name):] + [name]
            raise ValueError(f"the task graph has a cycle: {' -> '.join(cycle)}")
        state[name] = 1
        for upstream in graph[name].upstream_names:
            visit(upstream, [*path, name])
        state[name] = 2
        order.append(name)

    for name in graph:
        visit(name, [])
    return {name: graph[name] for name in order}


def _tail(text: str | bytes | None) -> str:
    if text is None:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    return text[-_TAIL:]


def _load(entry: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(entry.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    result = data.get("result") if isinstance(data, dict) else None
    return result if isinstance(result, dict) else None


def _write(path: Path, text: str) -> None:
    """Write ``path`` atomically. Its own temporary name: equal items share a cache entry and may
    finish together."""
    handle, partial = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".partial", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            _ = stream.write(text)
        os.replace(partial, path)
    except BaseException:
        Path(partial).unlink(missing_ok=True)
        raise


def _execute(run: _Run, task: Task, item: _Item, inputs: dict[str, list[dict[str, Any] | None]]) -> _Item:
    """Run one work item in a worker Blender, retrying; fills in its status (a worker thread: no bpy)."""
    try:
        return _attempts(run, task, item, inputs)
    except Exception as ex:  # noqa: BLE001 (an item's failure, such as a full disk, is reported, not raised)
        item.status, item.error = "failed", f"{type(ex).__name__}: {ex}"
        return item


def _attempts(run: _Run, task: Task, item: _Item, inputs: dict[str, list[dict[str, Any] | None]]) -> _Item:
    jobs = run.folder / ".jobs" / task.name
    files = run.folder / task.name / "files"
    jobs.mkdir(parents=True, exist_ok=True)
    files.mkdir(parents=True, exist_ok=True)
    job, result = jobs / f"{item.index}.json", jobs / f"{item.index}.result.json"
    script = run.paths[task.name]
    _write(job, json.dumps({"script": script, "item": item.item, "inputs": inputs, "result": str(result)}))
    command = [str(run.binary), "--background", "--factory-startup", "--python-exit-code", "1",
               "--python", str(_RUNNER), "--", str(job)]
    error = ""
    for attempt in range(task.retries + 1):
        item.attempts = attempt + 1
        result.unlink(missing_ok=True)
        start = time.monotonic()
        try:
            process = subprocess.run(command, cwd=files, env=run.environment, stdin=subprocess.DEVNULL,
                                     capture_output=True, text=True, errors="replace", timeout=task.timeout, check=False)
        except subprocess.TimeoutExpired as ex:
            error = f"timed out after {task.timeout:g} s\n{_tail(ex.stderr) or _tail(ex.stdout)}"
            continue
        except OSError as ex:
            error = f"could not start {run.binary}: {ex}"
            break
        finally:
            item.seconds += time.monotonic() - start
        if process.returncode != 0 or not result.is_file():
            error = f"exit code {process.returncode}\n{_tail(process.stderr) or _tail(process.stdout)}"
            continue
        try:
            data = json.loads(result.read_text(encoding="utf-8"))
        except (OSError, ValueError) as ex:
            error = f"the result could not be read: {ex}"
            continue
        if not isinstance(data, dict):
            error = "the result is not a JSON object"
            continue
        item.result, item.status, item.error = data, "done", ""
        try:
            _write(Path(item.entry), json.dumps({"result": data, "item": item.item, "task": task.name,
                                                 "script": script, "runner": run.runner}))
        except OSError as ex:  # the item ran; only the cache lacks it (it runs again next time)
            item.error = f"done, but not cached: {ex}"
        result.unlink(missing_ok=True)
        return item
    item.status, item.error = "failed", error.strip()
    return item


@returns("tasks", "counts", "manifest", "seconds",
          nested={"tasks.*": ("status", "items", "results"), "counts": ("*",)})
def run_graph(
    tasks: Sequence[Task],
    *,
    cache_dir: str | Path,
    workers: int = 4,
    blender: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """
    Run a task graph: every task's work items in worker Blenders
    (``blender -b --factory-startup``), up to ``workers`` at once, each task once its upstream
    tasks have finished. A work item whose cache key (SHA-256 of the script's bytes, the item,
    its inputs and the runner's version) has a result in ``cache_dir`` is not run again
    (``cached``). An item that fails does not stop the others; tasks downstream of it are
    ``skipped``. ``<cache_dir>/manifest.json`` records every item's status, key, time, attempts
    and (failed) the end of its error output.

    :param workers: Worker Blenders at once (1 to 64).
    :param blender: The Blender to run; default this one (and its configuration).
    :param env: Extra environment variables for the workers.
    :return: ``tasks`` (name: ``status`` (the worst of its items': ``done`` if all ran or were
        cached with any run, ``cached`` if all were cached), ``results`` (one per item, None
        unless done or cached) and ``items`` (as in the manifest)), ``counts`` (per status),
        ``manifest`` (its path) and ``seconds``.
    :raises ValueError: For a bad task (name, script, items, timeout, retries), an unknown
        upstream task, a cycle, or bad settings. Nothing runs.
    :raises TypeError: For tasks that are not ``Task``, items that are not dicts, or ``env``
        values that are not text.
    """
    start = time.monotonic()
    graph = _check(tasks)
    if not 1 <= workers <= 64:
        raise ValueError(f"workers must be 1 to 64, not {workers}")
    binary = Path(bpy.path.abspath(str(blender))) if blender is not None else Path(bpy.app.binary_path)
    if not (binary.is_file() and os.access(binary, os.X_OK)):
        raise ValueError(f"{str(binary)!r} is not an executable Blender")
    extra = dict(env or {})
    for key, value in extra.items():
        if not (isinstance(key, str) and isinstance(value, str)):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"env must map text to text, not {key!r}: {value!r}")
    folder = Path(bpy.path.abspath(str(cache_dir)))
    folder.mkdir(parents=True, exist_ok=True)
    run = _Run(folder, binary, {**os.environ, **extra}, f"{RUNNER_VERSION}:{_digest(_RUNNER.read_bytes())}:{binary}")
    for name, task in graph.items():
        run.paths[name] = str(Path(bpy.path.abspath(str(task.script))))
        run.scripts[name] = _digest(Path(run.paths[name]).read_bytes())

    items: dict[str, list[_Item]] = {}
    finished: set[str] = set()
    skipped: set[str] = set()
    dependents = {name: [other for other, t in graph.items() if name in t.upstream_names] for name in graph}
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
    running: dict[concurrent.futures.Future[_Item], str] = {}

    def begin(name: str) -> None:
        task = graph[name]
        upstream = task.upstream_names
        if any(i.status in ("failed", "skipped") for u in upstream for i in items[u]):
            work = [dict(i) for i in task.items] if task.items is not None else [] if task.for_each else [{}]
            items[name] = [_Item(name, k, w, status="skipped", error="an upstream task failed")
                           for k, w in enumerate(work)]
            skipped.add(name)
            end(name)
            return
        inputs = {u: [i.result for i in items[u]] for u in upstream}
        if task.for_each is not None:
            work = [dict(r) for r in inputs[task.for_each] if r is not None]
        else:
            work = [dict(i) for i in task.items] if task.items is not None else [{}]
        (folder / name).mkdir(exist_ok=True)
        items[name] = []
        for index, data in enumerate(work):
            key = _digest(_json({"script": run.scripts[name], "item": data, "inputs": inputs, "runner": run.runner},
                                f"task {name!r} item {index}").encode())
            entry = folder / name / f"{key}.json"
            item = _Item(name, index, data, key=key, entry=str(entry))
            items[name].append(item)
            cached = _load(entry)
            if cached is not None:
                item.status, item.result = "cached", cached
            else:
                running[executor.submit(_execute, run, task, item, inputs)] = name
        if all(i.status for i in items[name]):
            end(name)

    def end(name: str) -> None:
        finished.add(name)
        for other in dependents[name]:
            if other not in finished and other not in items and all(u in finished for u in graph[other].upstream_names):
                begin(other)

    try:
        for name, task in graph.items():
            if not task.upstream_names and name not in items:
                begin(name)
        while running:
            done, _ = concurrent.futures.wait(running, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                name = running.pop(future)
                _ = future.result()
                if name not in finished and all(i.status for i in items[name]):
                    end(name)
    finally:
        executor.shutdown(wait=True, cancel_futures=True)

    report: dict[str, Any] = {}
    counts = dict.fromkeys(STATUSES, 0)
    for name in graph:
        records = []
        for item in items.get(name, []):
            counts[item.status] += 1
            record: dict[str, Any] = {"index": item.index, "status": item.status, "key": item.key,
                                      "seconds": round(item.seconds, 3), "attempts": item.attempts}
            if item.error:
                record["error"] = item.error
            if item.status in ("done", "cached"):
                record["result_file"] = item.entry
            records.append(record)
        statuses = {i.status for i in items.get(name, [])}
        status = ("skipped" if name in skipped else "failed" if "failed" in statuses
                  else "cached" if statuses == {"cached"} else "done")
        report[name] = {"status": status, "items": records, "results": [i.result for i in items.get(name, [])]}
    seconds = round(time.monotonic() - start, 3)
    manifest = folder / "manifest.json"
    _write(manifest, json.dumps({
        "runner": RUNNER_VERSION, "blender": str(binary), "workers": workers, "seconds": seconds, "counts": counts,
        "tasks": {name: {"status": r["status"], "script": run.paths[name],
                         "upstream": graph[name].upstream_names, "items": r["items"]} for name, r in report.items()},
    }, indent=1))
    return {"tasks": report, "counts": counts, "manifest": str(manifest), "seconds": seconds}
