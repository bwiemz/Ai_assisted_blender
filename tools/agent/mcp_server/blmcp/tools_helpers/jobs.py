# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Long jobs: Python code run in background Blender processes, apart from the live session, with
progress, a log, saved outputs and a result.

A job runs ``blender-agent --background [input] --python-expr <runner>``, the runner the
``*_for_cli`` tools use, so its code sets ``result`` the same way. Each job has a private folder
(``BLENDER_AGENT_JOBS_DIR``, relative to the server's folder when relative, by default
``$XDG_CACHE_HOME/blender-agent/jobs/<job_id>``) holding
``code.py``, ``log.txt``, ``result.json`` and the files ``agent.job.save`` writes; the last 20
finished jobs are kept. At most ``BLENDER_AGENT_MAX_JOBS`` (2) run at once; the rest wait in
order. Jobs end with the server, even when it is killed outright; queued ones then never start.
"""

__all__ = (
    "cancel",
    "result",
    "start",
    "status",
)

import atexit
import collections
import json
import math
import os
import re
import secrets
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

from . import bridge_process
from .blender_cli import ERROR_PREFIX, RESULT_PREFIX, error_text, runner_script
from .child_process import spawn
from .connection import send_code
from .environment import blender_path, get_connection_params

#: Line prefixes `agent.job` prints; keep in step with ``scripts/modules/agent/job.py``.
PROGRESS_PREFIX = "__AGENT_JOB_PROGRESS__ "
OUTPUT_PREFIX = "__AGENT_JOB_OUTPUT__ "

_KEPT_FINISHED = 20
_TAIL_LINES = 20
_KILL_AFTER_SECONDS = 5.0
_ABANDONED_SECONDS = 24 * 3600.0
_JOB_NAME = re.compile(r"^job_[0-9a-f]{8}$")
_ACTIVE = ("QUEUED", "RUNNING")


@dataclass
class _Job:
    job_id: str
    label: str | None
    folder: Path
    command: list[str]
    timeout: float
    blend_file: str | None
    snapshot: bool
    state: str = "QUEUED"
    started: float | None = None
    finished: float | None = None
    progress: float | None = None
    message: str = ""
    outputs: list[str] = field(default_factory=list[str])
    result: Any = None
    error: str | None = None
    ended_by: str | None = None
    tail: collections.deque[str] = field(default_factory=lambda: collections.deque(maxlen=_TAIL_LINES))
    proc: subprocess.Popen[bytes] | None = None
    timer: threading.Timer | None = None
    settled: threading.Event = field(default_factory=threading.Event)


_lock = threading.RLock()
_jobs: dict[str, _Job] = {}
_queue: collections.deque[str] = collections.deque()
_atexit_registered = False
_stopping = False  # The server is exiting: start nothing more.


def _root() -> Path:
    configured = os.environ.get("BLENDER_AGENT_JOBS_DIR")
    if configured:
        # Absolute: each job runs in its own folder, where a relative path would mean another place.
        return Path(configured).expanduser().absolute()
    # Not $XDG_RUNTIME_DIR: that is memory (tmpfs), and a job's copy of the live file can be large.
    # A relative XDG_CACHE_HOME is invalid, and the XDG Base Directory spec says to ignore it.
    cache = Path(os.environ.get("XDG_CACHE_HOME", ""))
    return (cache if cache.is_absolute() else Path.home() / ".cache") / "blender-agent" / "jobs"


def _max_jobs() -> int:
    try:
        return max(1, int(os.environ.get("BLENDER_AGENT_MAX_JOBS", "2")))
    except ValueError:
        return 2


def _boot_id() -> str:
    """This boot of the machine (Linux), so a process id from before a restart counts as ended."""
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
    except OSError:
        return ""


def _new_folder() -> tuple[str, Path]:
    root = _root()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    while True:
        job_id = "job_" + secrets.token_hex(4)
        folder = root / job_id
        try:
            folder.mkdir(mode=0o700)
        except FileExistsError:
            continue
        # Which server owns the folder: other servers sharing the root leave it alone while it runs.
        _ = (folder / "owner").write_text(f"{os.getpid()} {_boot_id()}", encoding="ascii")
        return job_id, folder


def _snapshot_live(folder: Path) -> str | None:
    """Save the live file into ``folder`` when a bridge answers; None when there is none."""
    host, port = get_connection_params()
    state = bridge_process.probe(host, port)
    if state == "none":
        return None
    if state == "busy":
        raise RuntimeError(f"the live bridge on port {port} is busy (running other code), so its file cannot "
                           + "be copied for the job now: wait for it, or pass from_live=False or a blend_file")
    path = folder / "input.blend"
    save = f"import bpy\nbpy.ops.wm.save_as_mainfile(filepath={str(path)!r}, copy=True, relative_remap=True)\n"
    response = send_code(
        save + "result = {}\n",
        strict_json=True,
        autostart=False,
    )
    if response.get("status") != "ok":
        raise RuntimeError(f"could not save the live file for the job: {response.get('message')}")
    return str(path)


def start(code: str, blend_file: str | None = None, from_live: bool = True, timeout: float = 3600.0,
          label: str | None = None) -> dict[str, Any]:
    """Queue a job; it starts at once unless ``BLENDER_AGENT_MAX_JOBS`` are running."""
    global _atexit_registered
    if not code.strip():
        raise ValueError("code is empty")
    if math.isnan(timeout) or timeout <= 0:
        raise ValueError(f"timeout must be more than 0 seconds, not {timeout}")
    if blend_file is not None:
        given = Path(blend_file).expanduser()
        if not given.is_file():
            raise ValueError(f"blend_file {blend_file!r} is not a file")
        blend_file = str(given.resolve())
    job_id, folder = _new_folder()
    code_path = folder / "code.py"
    snapshot = False
    try:
        _ = code_path.write_text(code, encoding="utf-8")
        if blend_file is None and from_live:
            blend_file = _snapshot_live(folder)
            snapshot = blend_file is not None
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    command = [blender_path(), "--background", *([blend_file] if blend_file else []), "--python-expr",
               runner_script(f"open({str(code_path)!r}, encoding='utf-8').read()", filename=str(code_path),
                             empty_file=blend_file is None)]
    job = _Job(job_id=job_id, label=label, folder=folder, command=command, timeout=float(timeout),
               blend_file=blend_file, snapshot=snapshot)
    with _lock:
        if not _atexit_registered:
            _ = atexit.register(_stop_all)
            _atexit_registered = True
        _jobs[job_id] = job
        _queue.append(job_id)
        _pump()
        return {"job_id": job_id, "state": job.state, "blend_file": blend_file}


def _pump() -> None:
    """Start queued jobs while fewer than the limit run. Call with the lock held."""
    # Counted afresh each time: a job that cannot start settles at once, and its _finish pumps too.
    while _queue and not _stopping and sum(job.state == "RUNNING" for job in _jobs.values()) < _max_jobs():
        _run(_jobs[_queue.popleft()])


def _run(job: _Job) -> None:
    env = {**os.environ, "AGENT_JOB_ID": job.job_id, "AGENT_JOB_DIR": str(job.folder)}
    try:
        job.proc = spawn(job.command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, env=env, cwd=str(job.folder))
    except OSError as ex:
        job.error = f"could not start {job.command[0]}: {ex}"
        _finish(job)
        return
    job.state = "RUNNING"
    job.started = time.monotonic()
    # A longer wait than TIMEOUT_MAX (centuries) raises in the timer's thread.
    job.timer = threading.Timer(min(job.timeout, threading.TIMEOUT_MAX), _end, args=(job.job_id, "TIMED_OUT"))
    job.timer.daemon = True
    job.timer.start()
    threading.Thread(target=_read_output, args=(job,), name=f"job-{job.job_id}", daemon=True).start()


def _read_line(job: _Job, line: str) -> None:
    """Take in one line of the job's output. Call with the lock held."""
    try:
        if line.startswith(PROGRESS_PREFIX):
            data = json.loads(line[len(PROGRESS_PREFIX):])
            job.progress = min(1.0, max(0.0, float(data["fraction"])))
            job.message = str(data.get("message", ""))
            return
        if line.startswith(OUTPUT_PREFIX):
            job.outputs.append(line[len(OUTPUT_PREFIX):])
            return
        if line.startswith(RESULT_PREFIX):
            job.result = json.loads(line[len(RESULT_PREFIX):])
            return
        if line.startswith(ERROR_PREFIX):
            job.error = error_text(json.loads(line[len(ERROR_PREFIX):]))
            return
    except (ValueError, KeyError, TypeError):
        pass  # Not one of ours after all (code printing the prefix): an ordinary line.
    job.tail.append(line)


def _read_output(job: _Job) -> None:
    """Read the job's output to the end, writing ``log.txt``, then settle the job."""
    proc = job.proc
    assert proc is not None and proc.stdout is not None
    log: IO[str] | None
    try:
        log = (job.folder / "log.txt").open("w", encoding="utf-8", buffering=1)
    except OSError:
        log = None
    try:
        for raw in proc.stdout:  # Read on to the end even without a log, or the child blocks.
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if log is not None:
                try:
                    _ = log.write(line + "\n")
                except OSError:  # A full disk: keep the tail in memory only.
                    log.close()
                    log = None
            with _lock:
                _read_line(job, line)
    finally:
        if log is not None:
            log.close()
        _ = proc.wait()
        with _lock:
            _finish(job)


def _finish(job: _Job) -> None:
    """Settle a job that ended, then start the next. Call with the lock held."""
    if job.timer is not None:
        job.timer.cancel()
    job.finished = time.monotonic()
    returncode = job.proc.returncode if job.proc is not None else None
    if job.ended_by is not None:
        job.state = job.ended_by
    elif job.error is None and isinstance(job.result, dict):
        job.state = "DONE"  # Its result is in, whatever happened as Blender quit.
        if returncode != 0:
            job.tail.append(f"(Blender exited with {returncode} after giving the result)")
    else:
        job.state = "FAILED"
        if job.error is None:
            job.error = f"Blender exited with {returncode} before giving a result"
    try:
        _ = (job.folder / "result.json").write_text(json.dumps(result(job.job_id), default=repr), encoding="utf-8")
        if job.snapshot:  # A copy of the live file: only the outputs are worth keeping.
            for path in (job.folder / "input.blend", job.folder / "input.blend1"):
                path.unlink(missing_ok=True)
    except OSError:
        pass  # The folder was removed under the job; its record still answers.
    job.settled.set()
    _prune()
    _pump()


def _end(job_id: str, state: str) -> None:
    """Stop a running job: SIGTERM, then SIGKILL if it is still there after a few seconds."""
    with _lock:
        job = _jobs.get(job_id)
        if job is None or job.state != "RUNNING" or job.proc is None or job.ended_by is not None:
            return
        job.ended_by = state
        proc = job.proc
    proc.terminate()
    killer = threading.Timer(_KILL_AFTER_SECONDS, _kill_if_running, args=(proc,))
    killer.daemon = True
    killer.start()


def _kill_if_running(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        proc.kill()


def _owner_running(folder: Path) -> bool:
    """The server that made ``folder`` still runs."""
    try:
        pid_text, _, boot = (folder / "owner").read_text(encoding="ascii").partition(" ")
        pid = int(pid_text)
    except (OSError, ValueError):
        # No owner: its server died making it (one being made now is far younger than a day).
        return False
    if boot.strip() != _boot_id():
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _last_change(folder: Path) -> float:
    try:
        return max([folder.stat().st_mtime, *(entry.stat().st_mtime for entry in folder.iterdir())])
    except OSError:
        return time.time()


def _prune() -> None:
    """
    Keep the folders of this server's last 20 finished jobs, and remove those of servers that
    ended (left a day after their last change). Another running server's folders are its own
    to prune. Call with the lock held.
    """
    finished = sorted((job for job in _jobs.values() if job.state not in _ACTIVE),
                      key=lambda job: job.finished or 0.0, reverse=True)
    for job in finished[_KEPT_FINISHED:]:
        shutil.rmtree(job.folder, ignore_errors=True)
        del _jobs[job.job_id]
    try:
        others = [p for p in _root().iterdir() if _JOB_NAME.match(p.name) and p.name not in _jobs]
    except OSError:
        return
    now = time.time()
    for folder in others:
        if not _owner_running(folder) and now - _last_change(folder) > _ABANDONED_SECONDS:
            shutil.rmtree(folder, ignore_errors=True)


def _stop_all() -> None:
    """At exit: cancel the queued jobs, so none starts as the running ones end, then stop those."""
    global _stopping
    with _lock:
        _stopping = True
        while _queue:
            job = _jobs[_queue.popleft()]
            job.ended_by = "CANCELLED"
            _finish(job)
        procs = [job.proc for job in _jobs.values() if job.state == "RUNNING" and job.proc is not None]
        for job in _jobs.values():
            if job.state == "RUNNING":
                job.ended_by = "CANCELLED"
    for proc in procs:
        proc.terminate()
    for proc in procs:
        try:
            _ = proc.wait(timeout=_KILL_AFTER_SECONDS)
        except subprocess.TimeoutExpired:
            proc.kill()


def _get(job_id: str) -> _Job:
    job = _jobs.get(job_id)
    if job is None:
        known = ", ".join(_jobs) or "none"
        raise ValueError(f"no job {job_id!r} (jobs: {known})")
    return job


def _entry(job: _Job) -> dict[str, Any]:
    now = time.monotonic()
    elapsed = 0.0 if job.started is None else (job.finished or now) - job.started
    return {
        "job_id": job.job_id,
        "label": job.label,
        "state": job.state,
        "progress": job.progress,
        "message": job.message,
        "elapsed": round(elapsed, 3),
        "log_tail": list(job.tail),
    }


def status(job_id: str | None = None) -> dict[str, Any]:
    """One job's state, or ``{"jobs": [...]}`` for every job, oldest first."""
    with _lock:
        if job_id is not None:
            return _entry(_get(job_id))
        return {"jobs": [_entry(job) for job in _jobs.values()]}


def result(job_id: str) -> dict[str, Any]:
    """A job's result: ``result`` stays None until it is DONE."""
    with _lock:
        job = _get(job_id)
        return {
            "job_id": job.job_id,
            "state": job.state,
            "result": job.result if job.state == "DONE" else None,
            "outputs": list(job.outputs),
            "stdout_tail": list(job.tail),
            "error": job.error,
        }


def cancel(job_id: str) -> dict[str, Any]:
    """Cancel a queued or running job (a finished one is left as it is), and its state."""
    with _lock:
        job = _get(job_id)
        if job.state == "QUEUED":
            _queue.remove(job_id)
            job.ended_by = "CANCELLED"
            _finish(job)
            return _entry(job)
        if job.state != "RUNNING":
            return _entry(job)
    _end(job_id, "CANCELLED")
    # Answer with the job ended when it ends promptly; a SIGKILL follows SIGTERM after 5 s.
    _ = job.settled.wait(_KILL_AFTER_SECONDS + 1.0)
    return status(job_id)
