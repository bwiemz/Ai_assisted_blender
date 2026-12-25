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
    "probe",
    "running",
    "status",
    "stop_own_bridge",
    "take_notice",
)

import atexit
import collections
import os
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .child_process import spawn
from .environment import blender_path, get_connection_params, token_path

_POLL_SECONDS = 0.2
_PROBE_SECONDS = 0.5
_STOP_WAIT_SECONDS = 10.0
_OUTPUT_LINES = 20


@dataclass
class _Child:
    proc: subprocess.Popen[bytes]
    port: int
    blend_file: str | None
    output: collections.deque[str] = field(default_factory=lambda: collections.deque(maxlen=_OUTPUT_LINES))


_lock = threading.Lock()  # Guards _child, _starting and _notice; held only briefly.
_start_lock = threading.Lock()  # One start or stop at a time; held while a new bridge comes up.
_child: _Child | None = None
_starting: _Child | None = None  # A bridge being started, not answering yet.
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


def probe(host: str, port: int) -> Literal["none", "answering", "busy"]:
    """
    Whether a bridge is on ``port``: ``answering`` (its token file exists and the port accepts a
    connection), ``busy`` (the connection timed out: a bridge whose main thread runs long code
    stops accepting, and its queue fills up), or ``none``.
    """
    if not token_path(port).exists():
        return "none"
    try:
        with socket.create_connection((host, port), timeout=_PROBE_SECONDS):
            return "answering"
    except TimeoutError:
        return "busy"
    except OSError:  # Refused: the token file outlived its bridge.
        return "none"


def running(host: str, port: int) -> bool:
    """A bridge answers on ``port``: its token file exists and the port accepts a connection."""
    return probe(host, port) == "answering"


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
        # Killed, as every process is that is stopped on Windows, it could not do this itself.
        token_path(child.port).unlink(missing_ok=True)


def _stop_at_exit() -> None:
    with _lock:  # Not _start_lock: exit does not wait out a start.
        children = [child for child in (_own_child(), _starting) if child is not None]
    for child in children:
        _stop(child)


def ensure_bridge(host: str, port: int, *, blend_file: str | None = None,
                  timeout: float = 60.0) -> dict[str, Any]:
    """
    Make sure a bridge answers on ``port``, starting a headless one when none does.

    :return: ``{"started", "pid", "headless", "blend_file"}``, and ``"busy": True`` for a
        bridge that is there but not accepting connections now (it is never replaced: that
        would lose its unsaved work). ``pid`` and ``headless`` are None for a bridge this server
        did not start.
    :raises ConnectionError: When the new bridge exits or does not answer within ``timeout``.
    """
    global _child, _notice, _atexit_registered, _starting
    with _start_lock:
        with _lock:
            own = _own_child()
        state = probe(host, port)
        if state != "none":
            mine = own is not None and own.port == port
            found = {"started": False, "pid": own.proc.pid if mine and own else None,
                     "headless": True if mine else None, "blend_file": own.blend_file if mine and own else None}
            return {**found, "busy": True} if state == "busy" else found
        if own is not None:  # Ours, but on another port or refusing connections: replace it.
            _stop(own)
            with _lock:
                _child = None
        if blend_file is not None and not Path(blend_file).is_file():
            raise ValueError(f"blend_file {blend_file!r} is not a file")
        command = [blender_path(), "--background", *([blend_file] if blend_file else []),
                   "--online-mode", "--command", "agent_bridge", "--host", host, "--port", str(port)]
        if sys.platform == "darwin":  # the other systems end it with this process (child_process)
            command += ["--parent", str(os.getpid())]
        try:
            proc = spawn(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        except OSError as ex:
            raise ConnectionError("Could not start {:s}: {:s}. {:s}".format(
                command[0], str(ex), no_bridge_message(port))) from ex
        child = _Child(proc=proc, port=port, blend_file=blend_file)
        threading.Thread(target=_collect_output, args=(child,), name="bridge-output", daemon=True).start()
        with _lock:
            _starting = child
            if not _atexit_registered:
                _ = atexit.register(_stop_at_exit)
                _atexit_registered = True
        # Polled without _lock, so status() and take_notice() answer while the bridge comes up.
        try:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    break
                if running(host, port):
                    with _lock:
                        _child = child
                        _notice = (
                            "Started a headless BlenderAgent bridge (pid {:d}, {:s}). It has no window: "
                            "screenshot tools are unavailable; use agent_snapshot."
                        ).format(proc.pid, blend_file or "the startup file")
                    return {"started": True, "pid": proc.pid, "headless": True, "blend_file": blend_file}
                time.sleep(_POLL_SECONDS)
        finally:
            with _lock:
                _starting = None
        _stop(child)
        what = "exited with {:d}".format(proc.returncode) if proc.returncode is not None else (
            "did not answer within {:g} s".format(timeout))
        raise ConnectionError("The headless bridge {:s}. Its last output:\n{:s}\n{:s}".format(
            what, "\n".join(child.output), no_bridge_message(port)))


def stop_own_bridge() -> bool:
    """Stop the bridge this server started. Return False when there is none."""
    global _child
    with _start_lock:  # After a start in progress, never during it.
        with _lock:
            child = _own_child()
            _child = None
        if child is None:
            return False
        _stop(child)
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
