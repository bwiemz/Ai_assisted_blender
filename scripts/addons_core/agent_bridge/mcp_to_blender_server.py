# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Non-blocking TCP socket server that runs inside Blender.

Listens for null-byte-delimited JSON requests, executes Python code
directly in the calling thread, and returns JSON responses.
All socket operations are non-blocking so the server never blocks
Blender's main thread.

Requests run arbitrary code, so the server only listens on the loopback interface, and only
runs requests that carry this session's token. ``start`` writes a fresh random token to
``token_path(port)``, a file only this user can read (in ``$XDG_RUNTIME_DIR``, or a private
folder in the temporary directory), and ``stop`` removes it. The MCP server reads it from there.
Processes that can reach the port but cannot read the user's files are refused.
"""

__all__ = (
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "TIMER_INTERVAL_ACTIVE",
    "is_running",
    "poll",
    "poll_blocking",
    "port",
    "start",
    "stop",
    "timer_idle_interval",
    "timer_idle_reset",
    "timer_internal_vars_calc",
    "token_path",
    "use_log",
)

import hmac
import json
import math
import os
import secrets
import tempfile
from pathlib import Path
import select
import socket
import sys
import time
import traceback
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple, cast

if TYPE_CHECKING:
    from .op_recorder import OpCall

DEFAULT_HOST = "localhost"
# Hosts the server may listen on: it runs the code it is sent, so never beyond this machine.
_LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")
# Not 9876: that is the stock Blender MCP add-on's port, and both may run at once.
DEFAULT_PORT = 9877

# Seconds between main-thread timer ticks. A request waits for the next one, and a tick with
# nothing to do takes microseconds, in a main loop that wakes 200 times a second anyway.
TIMER_INTERVAL_ACTIVE = 0.02
# Seconds between main-thread timer ticks while idle (no pending work).
_TIMER_INTERVAL_IDLE = 0.05
# Seconds of inactivity before switching to the idle interval.
_TIMER_INTERVAL_IDLE_DELAY = 5.0


class _TimerState:
    """
    Mutable singleton holding timer-related runtime state.

    This is manipulated from the preferences and updated via ``timer_internal_vars_calc``.
    """

    __slots__ = (
        "interval_active",
        "interval_idle",
        "interval_idle_delay",
        "idle_countdown_reset",
        "idle_countdown",
    )

    def __init__(self) -> None:
        self.interval_active: float = TIMER_INTERVAL_ACTIVE
        self.interval_idle: float = _TIMER_INTERVAL_IDLE
        self.interval_idle_delay: float = _TIMER_INTERVAL_IDLE_DELAY
        # Number of active-rate ticks before switching to idle.
        self.idle_countdown_reset: int = 0
        # Current countdown. When zero, `timer_idle_interval` returns idle.
        self.idle_countdown: int = 0


_timer = _TimerState()


def timer_internal_vars_calc(
        active: float | None = None,
        idle: float | None = None,
        idle_delay: float | None = None,
) -> None:
    """
    Optionally update ``TIMER_*`` constants and recalculate internal variables.

    When keyword arguments are provided they replace the corresponding
    module-level ``TIMER_*`` value. Pass ``None`` (the default) to leave
    a value unchanged.
    """
    if active is not None:
        _timer.interval_active = active
    if idle is not None:
        _timer.interval_idle = idle
    if idle_delay is not None:
        _timer.interval_idle_delay = idle_delay
    # Round up so the delay is never shorter than requested.
    _timer.idle_countdown_reset = math.ceil(_timer.interval_idle_delay / _timer.interval_active)
    _timer.idle_countdown = _timer.idle_countdown_reset


def timer_idle_reset() -> None:
    """
    Signal that work was processed, resetting the idle countdown.
    """
    _timer.idle_countdown = _timer.idle_countdown_reset


def timer_idle_interval() -> float:
    """
    Return the appropriate timer interval, decrementing the idle countdown.

    Returns ``TIMER_INTERVAL_ACTIVE`` while the countdown is positive,
    then ``_TIMER_INTERVAL_IDLE`` once it reaches zero.
    """
    if _timer.idle_countdown > 0:
        _timer.idle_countdown -= 1
        return _timer.interval_active
    return _timer.interval_idle


# When True, print every request and response status to STDERR.
use_log: bool = False

_MAX_REQUEST_BYTES = 10 * 1024 * 1024  # 10 MiB.
# Maximum number of queued incoming connections.
_LISTEN_BACKLOG = 5
_RECV_BUFFER_SIZE = 65536
# Seconds before a client that has not sent a complete request is closed.
_CLIENT_TIMEOUT = 10.0
# How often `poll_blocking` checks for shutdown.
_POLL_BLOCKING_TIMEOUT = 1.0
# Name of the checkpoint taken for a request that asks for rollback.
_REQUEST_CHECKPOINT = "__agent_bridge_request__"
# Most data-blocks a response's `changes` lists.
_CHANGES_LISTED = 50
_DEFERRED_UNSUPPORTED_MESSAGE = (
    "Deferred responses via `check_is_finished` are only supported "
    "by the interactive addon server, and are not available in "
    "background mode. Finish the request synchronously instead."
)

timer_internal_vars_calc()


# ---------------------------------------------------------------------------
# Client connection state.

class _Client:
    """
    Per-connection state for a client (the MCP server process) that has not yet sent a complete request.
    """

    __slots__ = (
        "conn",
        "buffer",
        "deadline",
    )

    def __init__(self, conn: socket.socket) -> None:
        self.conn: socket.socket = conn
        # Accumulates data until the null-byte delimiter is received.
        self.buffer: bytearray = bytearray()
        # When this client is evicted, if it has not sent a complete request.
        self.deadline: float = time.monotonic() + _CLIENT_TIMEOUT


# ---------------------------------------------------------------------------
# Server state.

class _State:
    """
    Mutable singleton holding the runtime state of this socket server (the Blender add-on side).
    """

    __slots__ = (
        "sock",
        "clients",
        "token",
        "token_file",
    )

    def __init__(self) -> None:
        # The listening socket, or `None` when not running.
        self.sock: socket.socket | None = None
        # Connected clients that have not yet sent a complete request.
        self.clients: list[_Client] = []
        # This session's token (requests without it are refused), and the file holding it.
        self.token: str | None = None
        self.token_file: Path | None = None


_state = _State()


class _ExecResult(NamedTuple):
    """
    Result of executing tool-code.

    When *check_fn* is not ``None``, the caller must defer the response
    and poll the callable for completion (see ``deferred_tool``).
    Otherwise *response* is the final result to send.
    """

    response: dict[str, object]
    check_fn: Callable[[], dict[str, object] | None] | None = None


def _encode_response(response: dict[str, object]) -> bytes:
    """
    Serialize a response dict as null-byte-delimited JSON bytes.
    """
    return (json.dumps(response) + "\0").encode("utf-8")


def _send_response(conn: socket.socket, response: dict[str, object]) -> None:
    """
    Send a whole response. Interactive clients are polled without blocking, but ``sendall`` on a
    non-blocking socket stops part way through a large response (a contact sheet is megabytes),
    so writes block, with a timeout.
    """
    conn.settimeout(_CLIENT_TIMEOUT)
    conn.sendall(_encode_response(response))


def _drop_checkpoint(checkpoint: str) -> None:
    import agent.checkpoint

    try:
        agent.checkpoint.drop(checkpoint)
    except KeyError:
        pass  # The code itself may have called agent.checkpoint.clear().


def _changes(checkpoint: str, response: dict[str, object]) -> None:
    """Put what the request changed since ``checkpoint`` in ``response["changes"]``."""
    import agent.checkpoint

    try:
        response["changes"] = agent.checkpoint.diff(checkpoint, limit=_CHANGES_LISTED)
    except KeyError:
        pass  # The code itself may have called agent.checkpoint.clear().
    except Exception as ex:  # pylint: disable=broad-exception-caught
        # The request succeeded; say why its changes are missing instead of failing it.
        traceback.print_exc()
        _add_warnings(response, ["could not list the changes: {:s}: {:s}".format(type(ex).__name__, str(ex))])


def _add_warnings(response: dict[str, object], warnings: list[str]) -> None:
    if warnings:
        existing = response.get("warnings")
        response["warnings"] = (existing if isinstance(existing, list) else []) + warnings


def _add_operators(response: dict[str, object], calls: "list[OpCall]") -> None:
    """The operators the request called: those that did not just finish, and the count."""
    from .op_recorder import summarize

    fields, warnings = summarize(calls)
    response.update(fields)
    _add_warnings(response, warnings)


def _rollback(checkpoint: str) -> bool:
    """
    Restore and free the request checkpoint. Return False (and keep going) if that fails, so
    the caller still reports the original error.
    """
    import agent.checkpoint

    try:
        agent.checkpoint.restore(checkpoint)
    except Exception:  # pylint: disable=broad-exception-caught
        traceback.print_exc()
        return False
    finally:
        _drop_checkpoint(checkpoint)
    return True


def _execute_code(
        code: str,
        strict_json: bool,
        checkpoint: bool = False,
) -> _ExecResult:
    """
    Execute *code* and return an ``_ExecResult``.

    :param checkpoint: Snapshot the file first and restore it when the response is an error
        (the code raised, or its ``result`` cannot be returned); the response then carries
        ``rolled_back`` (True when the file is back as it was). A response that is not an
        error carries ``changes`` instead: ``agent.checkpoint.diff`` against that snapshot.

    Every ``bpy.ops`` call the code makes is recorded. When any ran, the response carries
    ``operators_total`` and ``operators`` (the calls that did not just finish, or that made
    reports; see ``op_recorder``), and ``warnings`` names each CANCELLED without a reason.

    :param strict_json: When true, the response *must* be serializable.
        Should always be true, when executing Python code we have full-control over,
        because any non-serializable data is effectively a bug.

        Only allow it to be false when executing arbitrary LLM generated code,
        in this case it's not worth the overhead of correcting the LLM mistake,
        just ``__repr__`` the value so it can fumble its way forward.
    """
    from .capture_output import CaptureOutput
    from .op_recorder import recording
    from .weak_sandbox import WeakSandboxForLLM

    checkpoint_name: str | None = None
    if checkpoint:
        import agent.checkpoint
        checkpoint_name = agent.checkpoint.push(_REQUEST_CHECKPOINT)

    namespace: dict[str, object] = {"result": {}}
    with CaptureOutput() as captured, WeakSandboxForLLM(), recording() as calls:
        try:
            exec(code, namespace)
        except Exception:  # pylint: disable=broad-exception-caught
            response: dict[str, object] = {"status": "error", "message": traceback.format_exc()}
            _add_operators(response, calls)
            if checkpoint_name is not None:
                response["rolled_back"] = _rollback(checkpoint_name)
            if captured.stdout:
                response["stdout"] = captured.stdout
            if captured.stderr:
                response["stderr"] = captured.stderr
            return _ExecResult(response)
        except BaseException:
            # SystemExit, KeyboardInterrupt: undo, free the checkpoint, and let it propagate.
            if checkpoint_name is not None:
                _rollback(checkpoint_name)
            raise

    # Check for a deferred response (background job in progress).
    check_fn_raw = namespace.get("check_is_finished")
    if check_fn_raw is not None and callable(check_fn_raw):
        if checkpoint_name is not None:
            # The job keeps running after this request: its changes cannot be rolled back.
            _drop_checkpoint(checkpoint_name)
        check_fn = cast("Callable[[], dict[str, object] | None]", check_fn_raw)
        response = {}
        _add_operators(response, calls)
        if captured.stdout:
            response["stdout"] = captured.stdout
        if captured.stderr:
            response["stderr"] = captured.stderr
        return _ExecResult(response, check_fn)

    result = namespace.get("result")
    if not isinstance(result, dict):
        response = {
            "status": "error",
            "message": (
                "The `result` variable must be a dict, not {:s}. "
                "Wrap your return value: `result = {{\"key\": value}}`"
            ).format(type(result).__name__),
        }
    else:
        # Guard against LLM-generated code storing non-serializable values
        # such as Blender objects, e.g. `result = {"obj": bpy.context.active_object}`.
        # Without this, `json.dumps` fails inside `_encode_response`.
        if strict_json:
            try:
                json.dumps(result)
            except (TypeError, ValueError) as ex:
                response = {
                    "status": "error",
                    "message": "The `result` value is not JSON-serializable: {:s}".format(str(ex)),
                }
            else:
                response = {"status": "ok", "result": result}
        else:
            # Use `repr` as a fallback so non-serializable objects
            # (e.g. Blender ID types) appear as their string representation.
            # Keys `repr` cannot fix (tuples, vectors) and circular references still fail.
            try:
                result = json.loads(json.dumps(result, default=repr))
            except (TypeError, ValueError, RecursionError) as ex:
                response = {
                    "status": "error",
                    "message": "The `result` value is not JSON-serializable: {:s}".format(str(ex)),
                }
            else:
                response = {"status": "ok", "result": result}
    _add_operators(response, calls)
    if checkpoint_name is not None:
        if response.get("status") == "error":
            # The caller only sees an error, so the file must be as it was.
            response["rolled_back"] = _rollback(checkpoint_name)
        else:
            _changes(checkpoint_name, response)
            _drop_checkpoint(checkpoint_name)
    if captured.stdout:
        response["stdout"] = captured.stdout
    if captured.stderr:
        response["stderr"] = captured.stderr
    return _ExecResult(response)


def _execute_code_from_request(
        data: bytes,
) -> tuple[_ExecResult, bool]:
    """
    Parse a raw request and execute it.

    Return ``(exec_result, strict_json)``.
    """

    # NOTE: This function is not expected to raise exceptions because we control the MCP server, tool-code and add-on.
    # If there is an error, it will be handled by the caller (the LLM will get the stack trace).
    #
    # Even so, if a tool is misbehaving, or a change in the code causes an error,
    # give a "helpful" response - to avoid the hassles of searching about for the root cause.

    # Invalid JSON is not expected since the MCP server serializes requests with `json.dumps`.
    # Any error should be rare, the "default" exception path is fine.
    request = json.loads(data)

    sent = request.get("token")
    if _state.token is None or not isinstance(sent, str) or not hmac.compare_digest(sent, _state.token):
        return _ExecResult({
            "status": "error",
            "message": (
                "Refused: the request does not carry this bridge's session token "
                "(the MCP server reads it from {:s})".format(str(token_path(port())))
            ),
        }), False

    if request.get("type") != "execute":
        return _ExecResult({
            "status": "error",
            "message": "Unknown request type: {!r}".format(request.get("type")),
        }), False
    code = request.get("code", "")

    # Not expected in normal use, but a clear message beats a cryptic trace-back,
    # Also make it clear where the error should be addressed.
    strict_json = request.get("strict_json")
    if not isinstance(strict_json, bool):
        return (
            _ExecResult({
                "status": "error",
                "message": (
                    "Internal error: an agent MCP tool sent a request without the required 'strict_json' boolean key. "
                    "This is a bug in the tool that generated this code"
                ),
            }),
            False,
        )

    checkpoint = request.get("checkpoint", False)
    if not isinstance(checkpoint, bool):
        return (
            _ExecResult({"status": "error", "message": "Internal error: 'checkpoint' must be a boolean"}),
            False,
        )

    if use_log:
        print("request:\n{:s}".format(code), file=sys.stderr)
    started = time.perf_counter()
    exec_result = _execute_code(code, strict_json=strict_json, checkpoint=checkpoint)
    if exec_result.check_fn is None and exec_result.response.get("status") == "ok":
        from agent import _ran

        _ran.record(code, time.perf_counter() - started)  # for agent.recipes, to keep what worked
    if use_log:
        if exec_result.check_fn is not None:
            print("response: deferred", file=sys.stderr)
        else:
            print("response: {:s}".format(json.dumps(exec_result.response, indent=2)), file=sys.stderr)

    return exec_result, strict_json


def _close_client(client: _Client) -> None:
    """
    Close a client connection and remove it from the active list.
    """
    try:
        client.conn.close()
    except Exception:  # pylint: disable=broad-exception-caught
        pass
    try:
        _state.clients.remove(client)
    except ValueError:
        pass


# ---------------------------------------------------------------------------
# Polling (called from the execution modules).

def _accept_clients() -> None:
    """
    Accept all pending connections on the listening socket.
    """
    if _state.sock is None:
        return
    while True:
        try:
            conn, _addr = _state.sock.accept()
            conn.setblocking(False)
            _state.clients.append(_Client(conn))
        except BlockingIOError:
            break
        except OSError:
            break


def _service_clients() -> bool:
    """
    Read from all connected clients, execute complete requests.

    Return ``True`` if at least one request was executed.
    """
    did_work = False
    # Iterate over a copy since clients may be removed during the loop.
    for client in _state.clients[:]:
        # Everything that has arrived, so a large request does not take a tick for each chunk.
        chunk = None
        try:
            while b"\0" not in client.buffer[-_RECV_BUFFER_SIZE:] and len(client.buffer) <= _MAX_REQUEST_BYTES:
                chunk = client.conn.recv(_RECV_BUFFER_SIZE)
                if not chunk:
                    break
                client.buffer.extend(chunk)
        except BlockingIOError:
            pass
        except OSError:
            chunk = b""

        if chunk is not None and not chunk:
            # Client disconnected.
            _close_client(client)
            continue

        # Evict clients that have not sent a complete request in time.
        if b"\0" not in client.buffer and time.monotonic() > client.deadline:
            try:
                err: dict[str, object] = {
                    "status": "error",
                    "message": "Client timed out",
                }
                _send_response(client.conn, err)
            except OSError:
                pass
            _close_client(client)
            continue

        # Guard against unbounded input from a misbehaving client.
        if len(client.buffer) > _MAX_REQUEST_BYTES:
            try:
                err = {
                    "status": "error",
                    "message": "Request exceeds {:d} byte limit".format(_MAX_REQUEST_BYTES),
                }
                _send_response(client.conn, err)
            except OSError:
                pass
            _close_client(client)
            continue

        if b"\0" not in client.buffer:
            # Request not yet complete.
            continue

        # Execute the request and send the response.
        request_data = bytes(client.buffer[:client.buffer.index(b"\0")])
        try:
            exec_result, strict_json = _execute_code_from_request(request_data)
        except Exception:  # pylint: disable=broad-exception-caught
            exec_result = _ExecResult({"status": "error", "message": traceback.format_exc()})
            strict_json = False

        if exec_result.check_fn is not None:
            # Deferred response: hand the connection to deferred_tool.
            from . import deferred_tool
            deferred_tool.add(
                client.conn,
                exec_result.check_fn,
                strict_json,
                str(exec_result.response.get("stdout", "")),
                str(exec_result.response.get("stderr", "")),
            )
            # Remove from clients without closing the socket.
            try:
                _state.clients.remove(client)
            except ValueError:
                pass
        else:
            try:
                _send_response(client.conn, exec_result.response)
            except OSError:
                pass
            _close_client(client)
        did_work = True

    return did_work


def poll() -> bool:
    """
    Non-blocking poll: accept new connections, service existing clients,
    and check deferred responses.

    Return ``True`` if work was done, a request is still arriving or deferred clients are pending.
    """
    from . import deferred_tool
    _accept_clients()
    did_work = _service_clients()
    if deferred_tool.poll():
        did_work = True
    # Stay in active polling mode while deferred clients exist, or a request is still arriving.
    if deferred_tool.has_pending() or _state.clients:
        did_work = True
    return did_work


def _handle_blocking_client(conn: socket.socket) -> bool:
    """
    Handle a single client connection synchronously with blocking I/O.

    Return ``True`` if a request was executed.
    """
    conn.settimeout(_CLIENT_TIMEOUT)
    try:
        buf = bytearray()
        while b"\0" not in buf:
            chunk = conn.recv(_RECV_BUFFER_SIZE)
            if not chunk:
                # Client disconnected.
                return False
            buf.extend(chunk)
            if len(buf) > _MAX_REQUEST_BYTES:
                err: dict[str, object] = {
                    "status": "error",
                    "message": "Request exceeds {:d} byte limit".format(_MAX_REQUEST_BYTES),
                }
                conn.sendall(_encode_response(err))
                return False

        request_data = bytes(buf[:buf.index(b"\0")])
        try:
            exec_result, _strict_json = _execute_code_from_request(request_data)
            if exec_result.check_fn is not None:
                # Unpack to preserve stdout/stderr captured before the deferred handler was set up.
                response = {**exec_result.response, "status": "error", "message": _DEFERRED_UNSUPPORTED_MESSAGE}
                exec_result = _ExecResult(response)
        except Exception:  # pylint: disable=broad-exception-caught
            exec_result = _ExecResult({"status": "error", "message": traceback.format_exc()})
        conn.sendall(_encode_response(exec_result.response))
        return True
    except socket.timeout:
        try:
            err = {"status": "error", "message": "Client timed out"}
            conn.sendall(_encode_response(err))
        except OSError:
            pass
        return False
    except OSError:
        return False
    finally:
        conn.close()


def poll_blocking(timeout: float = _POLL_BLOCKING_TIMEOUT) -> bool:
    """
    Block until a connection arrives (up to *timeout* seconds), then
    handle it synchronously with blocking I/O.

    For use in background mode where the GUI is not running.
    Return ``True`` if a request was executed.
    """
    if _state.sock is None:
        return False

    try:
        readable, _writable, _errored = select.select([_state.sock], [], [], timeout)
    except (OSError, ValueError):
        return False

    if not readable:
        return False

    try:
        conn, _addr = _state.sock.accept()
    except (BlockingIOError, OSError):
        return False

    return _handle_blocking_client(conn)


# ---------------------------------------------------------------------------
# Session token.

def _private_dir(path: Path) -> bool:
    """Whether ``path`` is a folder owned by this user that no one else can enter."""
    try:
        info = path.stat()
    except OSError:
        return False
    if os.name == "nt":  # has no such modes: what is in %LOCALAPPDATA% is the user's alone
        return path.is_dir()
    return path.is_dir() and info.st_uid == os.getuid() and (info.st_mode & 0o077) == 0


def token_path(port: int) -> Path:
    """
    The file holding the session token of the server on ``port``: in ``$XDG_RUNTIME_DIR`` when
    that is a private folder, else in a private ``blender-agent-<uid>`` folder in the temporary
    directory, and on Windows in ``%LOCALAPPDATA%\\blender-agent``. The MCP server's ``tools_helpers/environment.py`` computes the same path; keep
    them in step.
    """
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "blender-agent"
    elif runtime and _private_dir(Path(runtime)):
        base = Path(runtime)
    else:
        base = Path(tempfile.gettempdir()) / "blender-agent-{:d}".format(os.getuid())
    return base / "blender-agent-bridge-{:d}.token".format(port)


def port() -> int:
    """The port it listens on, or the usual one when it does not."""
    sock = _state.sock
    return int(sock.getsockname()[1]) if sock is not None else DEFAULT_PORT


def _write_token(port: int) -> tuple[str, Path]:
    """Write a fresh token for ``port``, readable by this user only, and return it with its file."""
    path = token_path(port)
    if not path.parent.exists():
        path.parent.mkdir(mode=0o700, parents=True)
    if not _private_dir(path.parent):
        raise RuntimeError(
            "Cannot keep the bridge token private: {:s} is not a folder only this user can open".format(
                str(path.parent))
        )
    token = secrets.token_urlsafe(32)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        os.write(fd, token.encode("ascii"))
    finally:
        os.close(fd)
    return token, path


def _remove_token() -> None:
    path, token = _state.token_file, _state.token
    _state.token = None
    _state.token_file = None
    if path is None or token is None:
        return
    try:
        # Another instance may have taken the port (and the file) since: leave its token alone.
        if path.read_text(encoding="ascii") == token:
            path.unlink()
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Public API.

def start(host: str, port: int) -> None:
    """
    Bind the listening socket and begin accepting connections.

    This does not block. The caller must arrange for ``poll`` to be
    called periodically (see ``execute_interactive`` and
    ``execute_blocking``).

    Callers should catch ``Exception`` broadly rather than specific types,
    since failures may be:
    - ``RuntimeError``, e.g. server already running.
    - ``OSError``, e.g. address already in use.
    - ``ValueError``, a host beyond this machine.
    ...other exceptions that are difficult to predict exhaustively.
    """
    if is_running():
        raise RuntimeError("Server is already running")
    if host not in _LOOPBACK_HOSTS:
        raise ValueError(
            "The bridge runs the code it is sent, so it only listens on this machine "
            "({:s}), not on {!r}".format(", ".join(_LOOPBACK_HOSTS), host)
        )

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setblocking(False)
        sock.bind((host, port))
        # Before listening, so a client that can connect also finds the token.
        token, token_file = _write_token(int(sock.getsockname()[1]))
        sock.listen(_LISTEN_BACKLOG)
    except BaseException:
        sock.close()
        raise

    _state.sock = sock
    _state.token = token
    _state.token_file = token_file


def stop() -> None:
    """
    Close the listening socket, all client connections, and deferred responses.
    """
    from . import deferred_tool

    sock = _state.sock
    _state.sock = None
    _remove_token()
    if sock is not None:
        try:
            sock.close()
        except Exception:  # pylint: disable=broad-exception-caught
            pass

    for client in _state.clients:
        try:
            client.conn.close()
        except Exception:  # pylint: disable=broad-exception-caught
            pass
    _state.clients.clear()

    deferred_tool.close_all()


def is_running() -> bool:
    """
    Return whether the server is currently listening.
    """
    return _state.sock is not None
