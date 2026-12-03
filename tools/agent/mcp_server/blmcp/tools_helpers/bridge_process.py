# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
A headless Agent MCP Bridge started by this MCP server when none answers.

Live tools need a running bridge. When nobody has opened BlenderAgent, the server starts
``blender-agent --background --command agent_bridge`` itself (unless
``BLENDER_AGENT_AUTOSTART=0``), owns that process, and ends it when the server ends, even
when the server is killed outright (Linux parent-death signal). A bridge somebody else
started is used as it is and never stopped from here.
"""

__all__ = (
    "autostart_enabled",
    "ensure_bridge",
    "no_bridge_message",
    "running",
    "status",
    "stop_own_bridge",
    "take_notice",
)

import atexit
import collections
import ctypes
import functools
import os
import queue
import signal
import socket
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .environment import blender_path, get_connection_params, token_path

_POLL_SECONDS = 0.2
_STOP_WAIT_SECONDS = 10.0
_OUTPUT_LINES = 20
_PR_SET_PDEATHSIG = 1


@dataclass
class _Child:
    proc: subprocess.Popen[bytes]
    port: int
    blend_file: str | None
    output: collections.deque[str] = field(default_factory=lambda: collections.deque(maxlen=_OUTPUT_LINES))


_lock = threading.Lock()
_child: _Child | None = None
_notice: str | None = None
_atexit_registered = False


def autostart_enabled() -> bool:
    """False when ``BLENDER_AGENT_AUTOSTART`` is ``0``."""
    return os.environ.get("BLENDER_AGENT_AUTOSTART", "1").strip() != "0"


def no_bridge_message(port: int) -> str:
    """What to do when no bridge answers on ``port``."""
    return (
        "No Agent MCP Bridge answers on port {port:d}. Either open BlenderAgent (`blender-agent`); "
        "or start one headless: `blender-agent --background [file.blend] --command agent_bridge "
        "--port {port:d}`; or call agent_bridge(action=\"start\"). The *_for_cli tools need no "
        "bridge."
    ).format(port=port)


def running(host: str, port: int) -> bool:
    """A bridge answers on ``port``: its token file exists and the port accepts a connection."""
    if not token_path(port).exists():
        return False
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


# Parent-death signals go to the child when the *thread* that started it ends, so children are
# started from one thread that lives as long as the server.
_launch_requests: queue.Queue[tuple[list[str], queue.Queue[subprocess.Popen[bytes] | BaseException]]]
_launch_requests = queue.Queue()
_launcher: threading.Thread | None = None


def _prctl() -> Any:
    try:
        return ctypes.CDLL(None, use_errno=True).prctl
    except (OSError, AttributeError):
        return None


_PRCTL = _prctl()


def _die_with_parent(parent: int) -> None:
    # Runs in the child between fork and exec: no imports, no locks.
    if _PRCTL is not None:
        _PRCTL(_PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0)
    if os.getppid() != parent:  # The server already died.
        os._exit(1)


def _launch_loop() -> None:
    while True:
        command, reply = _launch_requests.get()
        parent = os.getpid()
        try:
            proc = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                preexec_fn=functools.partial(_die_with_parent, parent))  # noqa: PLW1509 (see _die_with_parent)
        except BaseException as ex:  # Handed back to the caller's thread.
            reply.put(ex)
        else:
            reply.put(proc)


def _launch(command: list[str]) -> subprocess.Popen[bytes]:
    global _launcher
    if _launcher is None:
        _launcher = threading.Thread(target=_launch_loop, name="bridge-launcher", daemon=True)
        _launcher.start()
    reply: queue.Queue[subprocess.Popen[bytes] | BaseException] = queue.Queue()
    _launch_requests.put((command, reply))
    result = reply.get()
    if isinstance(result, BaseException):
        raise result
    return result


def _collect_output(child: _Child) -> None:
    stream = child.proc.stdout
    if stream is None:
        return
    for raw in stream:
        child.output.append(raw.decode("utf-8", "replace").rstrip())


def _own_child() -> _Child | None:
    """The bridge this server started, if it is still running."""
    global _child
    if _child is not None and _child.proc.poll() is not None:
        _child = None
    return _child


def _stop(child: _Child) -> None:
    # SIGTERM: the bridge's CLI turns it into a clean stop that removes its token file.
    if child.proc.poll() is None:
        child.proc.terminate()
        try:
            _ = child.proc.wait(timeout=_STOP_WAIT_SECONDS)
        except subprocess.TimeoutExpired:
            child.proc.kill()
            _ = child.proc.wait(timeout=_STOP_WAIT_SECONDS)


def _stop_at_exit() -> None:
    with _lock:
        child = _own_child()
        if child is not None:
            _stop(child)


def ensure_bridge(host: str, port: int, *, blend_file: str | None = None,
                  timeout: float = 60.0) -> dict[str, Any]:
    """
    Make sure a bridge answers on ``port``, starting a headless one when none does.

    :return: ``{"started", "pid", "headless", "blend_file"}``. ``pid`` and ``headless`` are
        None for a bridge this server did not start.
    :raises ConnectionError: When the new bridge exits or does not answer within ``timeout``.
    """
    global _child, _notice, _atexit_registered
    with _lock:
        own = _own_child()
        if running(host, port):
            mine = own is not None and own.port == port
            return {"started": False, "pid": own.proc.pid if mine and own else None,
                    "headless": True if mine else None, "blend_file": own.blend_file if mine and own else None}
        if own is not None:  # Ours, but on another port or not answering: replace it.
            _stop(own)
            _child = None
        if blend_file is not None and not Path(blend_file).is_file():
            raise ValueError(f"blend_file {blend_file!r} is not a file")
        command = [blender_path(), "--background", *([blend_file] if blend_file else []),
                   "--online-mode", "--command", "agent_bridge", "--host", host, "--port", str(port)]
        try:
            proc = _launch(command)
        except OSError as ex:
            raise ConnectionError("Could not start {:s}: {:s}. {:s}".format(
                command[0], str(ex), no_bridge_message(port))) from ex
        child = _Child(proc=proc, port=port, blend_file=blend_file)
        threading.Thread(target=_collect_output, args=(child,), name="bridge-output", daemon=True).start()
        if not _atexit_registered:
            _ = atexit.register(_stop_at_exit)
            _atexit_registered = True

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            if running(host, port):
                _child = child
                _notice = (
                    "Started a headless BlenderAgent bridge (pid {:d}, {:s}). It has no window: "
                    "screenshot tools are unavailable; use agent_snapshot."
                ).format(proc.pid, blend_file or "the startup file")
                return {"started": True, "pid": proc.pid, "headless": True, "blend_file": blend_file}
            time.sleep(_POLL_SECONDS)
        _stop(child)
        what = "exited with {:d}".format(proc.returncode) if proc.returncode is not None else (
            "did not answer within {:g} s".format(timeout))
        raise ConnectionError("The headless bridge {:s}. Its last output:\n{:s}\n{:s}".format(
            what, "\n".join(child.output), no_bridge_message(port)))


def stop_own_bridge() -> bool:
    """Stop the bridge this server started. Return False when there is none."""
    global _child
    with _lock:
        child = _own_child()
        if child is None:
            return False
        _stop(child)
        _child = None
        return True


def take_notice() -> str | None:
    """The notice about a bridge just started, once."""
    global _notice
    with _lock:
        notice, _notice = _notice, None
    return notice


def status() -> dict[str, Any]:
    """
    ``{"connected", "started_by_server", "pid", "headless", "blend_file", "port",
    "server_pid"}``. ``headless`` is None for a bridge this server did not start.
    """
    host, port = get_connection_params()
    with _lock:
        own = _own_child()
        mine = own if own is not None and own.port == port else None
    return {
        "connected": running(host, port),
        "started_by_server": mine is not None,
        "pid": mine.proc.pid if mine else None,
        "headless": True if mine else None,
        "blend_file": mine.blend_file if mine else None,
        "port": port,
        "server_pid": os.getpid(),
    }
