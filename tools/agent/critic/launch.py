# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Start and stop the critic worker under a RAM cap (stdlib only).

``start`` runs ``worker.py`` in a transient systemd user scope (``agent-critic-<port>``) with
``MemoryMax`` set to the cap (``policy.memory_cap``: ``BLENDER_AGENT_CRITIC_MEMORY``, 6G-8G, 8G
by default) and no swap, so the kernel stops the worker, not the machine, if it outgrows it. The
scope is collected even when it fails, so a worker killed at the cap can be started again. It
refuses to start when the machine's available memory less the cap would leave under 16 GiB
(``policy.memory_ok``). The worker runs with the install's venv (``.venv`` beside this file), or
this Python when there is none; it logs to ``labels_dir()/critic/worker-<port>.log`` and finds the
weights in ``HF_HOME`` (``fetch.MODELS_DIR`` unless set).

    launch.py start [--port P] [--mode RESIDENT|PER_ASSET]
    launch.py stop [--port P]
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

HERE = Path(__file__).resolve().parent
MODULES = HERE.parents[2] / "scripts" / "modules"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if (MODULES / "agent_labels").is_dir() and str(MODULES) not in sys.path:  # in the source tree
    sys.path.append(str(MODULES))

import client  # beside this file
import fetch  # beside this file
import policy  # beside this file
from agent_labels import (
    labels_dir,  # beside this file once installed, else scripts/modules
)

__all__ = ("START_WAIT", "main", "start", "stop", "unit")

#: Seconds ``start`` waits for the worker to answer ``/health``.
START_WAIT = 60.0
_STOP_WAIT = 10.0
#: Workers this process started, by port: ``stop`` reaps them once they exit.
_STARTED: dict[int, subprocess.Popen[bytes]] = {}


def _meminfo() -> str:
    return Path("/proc/meminfo").read_text(encoding="utf-8")


def _python() -> str:
    venv = HERE / ".venv" / "bin" / "python"
    return str(venv) if venv.is_file() else sys.executable


def unit(port: int) -> str:
    """The worker's systemd scope for ``port``."""
    return f"agent-critic-{port}"


def _port(port: object) -> int:
    if port is None:
        return client.port()
    if isinstance(port, bool) or not isinstance(port, int):
        raise TypeError(f"port must be an int, not {type(port).__name__}")
    if not 0 < port < 65536:
        raise ValueError(f"port must be from 1 to 65535, not {port}")
    if port in client.RESERVED_PORTS:
        raise ValueError(f"port {port} is reserved (the Blender MCP bridges' or Zen's): the critic never uses it")
    return port


def start(*, port: int | None = None, mode: str | None = None, wait: float = START_WAIT) -> dict[str, Any]:
    """
    Start the worker unless one answers on ``port`` already (module notes).

    :param port: None: ``client.port()``.
    :param mode: ``RESIDENT`` or ``PER_ASSET``; None: the worker decides from the GPU.
    :param wait: Seconds to wait for it to answer.
    :returns: ``{"started": True, "port", "pid", "mode", "unit", "log"}``;
        ``{"started": False, "running": True, "port", "mode"}`` when one already answers;
        ``{"started": False, "reason"}`` when it may not or did not start.
    :raises TypeError: For a ``port`` or ``wait`` of the wrong type.
    :raises ValueError: For a port, mode or wait out of range, or a cap outside 6G-8G.
    """
    at = _port(port)
    if mode is not None and mode not in (policy.RESIDENT, policy.PER_ASSET):
        raise ValueError(f"mode must be {policy.RESIDENT!r}, {policy.PER_ASSET!r} or None, not {mode!r}")
    if isinstance(wait, bool) or not isinstance(cast(object, wait), int | float):
        raise TypeError(f"wait must be seconds, not {type(wait).__name__}")
    if not 0.0 < wait < float("inf"):
        raise ValueError(f"wait must be a positive number of seconds, not {wait!r}")
    running = client.health(port=at)
    if running["available"]:
        return {"started": False, "running": True, "port": at, "mode": running.get("mode")}
    cap = policy.memory_cap()
    ok, reason = policy.memory_ok(policy.read_meminfo(_meminfo()), cap)
    if not ok:
        return {"started": False, "reason": f"the critic worker was not started: {reason}"}
    folder = labels_dir() / "critic"
    folder.mkdir(mode=0o700, exist_ok=True)
    log = folder / f"worker-{at}.log"
    command = ["systemd-run", "--user", "--scope", "--quiet", "--collect", f"--unit={unit(at)}", "-p",
               f"MemoryMax={cap}", "-p", "MemorySwapMax=0", _python(), str(HERE / "worker.py"), "--port", str(at)]
    if mode is not None:
        command += ["--mode", mode]
    env = {**os.environ, fetch.HOME_VARIABLE: str(fetch.models_dir())}
    with log.open("ab") as stream:
        try:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                       env=env, start_new_session=True)
        except OSError as error:
            return {"started": False, "reason": f"the critic worker was not started: {error}"}
    deadline = time.monotonic() + float(wait)
    while time.monotonic() < deadline:
        state = client.health(port=at, timeout=1.0)
        if state["available"]:
            _STARTED[at] = process
            return {"started": True, "port": at, "pid": process.pid, "mode": state.get("mode"), "unit": unit(at),
                    "log": str(log)}
        code = process.poll()
        if code is not None:
            return {"started": False, "reason": f"the critic worker exited with code {code}; see {log}"}
        time.sleep(0.1)
    process.kill()
    return {"started": False, "reason": f"the critic worker did not answer within {wait:g} s; see {log}"}


def stop(*, port: int | None = None) -> dict[str, Any]:
    """
    Stop the worker on ``port``: ``/shutdown``, then its scope if it is still there.

    :returns: ``{"stopped": True}`` once nothing answers on the port, else ``{"stopped": False,
        "reason"}``.
    """
    at = _port(port)
    _ = client.shutdown(port=at)
    deadline = time.monotonic() + _STOP_WAIT
    while client.health(port=at, timeout=0.5)["available"] and time.monotonic() < deadline:
        time.sleep(0.1)
    if client.health(port=at, timeout=0.5)["available"]:
        _ = subprocess.run(["systemctl", "--user", "stop", f"{unit(at)}.scope"], capture_output=True, check=False,
                           timeout=30)
    if client.health(port=at, timeout=0.5)["available"]:
        return {"stopped": False, "reason": f"a critic worker still answers on port {at}"}
    started = _STARTED.pop(at, None)
    if started is not None:
        with contextlib.suppress(subprocess.TimeoutExpired):
            _ = started.wait(_STOP_WAIT)
    return {"stopped": True}


def main(argv: Sequence[str] | None = None) -> int:
    """``start`` or ``stop`` from the command line; prints the result as JSON."""
    parser = argparse.ArgumentParser(description="Start or stop BlenderAgent's critic worker.")
    _ = parser.add_argument("action", choices=("start", "stop"))
    _ = parser.add_argument("--port", type=int, default=None)
    _ = parser.add_argument("--mode", choices=(policy.RESIDENT, policy.PER_ASSET), default=None)
    args = parser.parse_args(argv)
    port = cast(int | None, args.port)
    if args.action == "start":
        found = start(port=port, mode=cast(str | None, args.mode))
        ok = bool(found["started"] or found.get("running"))
    else:
        found = stop(port=port)
        ok = bool(found["stopped"])
    print(json.dumps(found))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
