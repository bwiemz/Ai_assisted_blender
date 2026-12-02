# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Socket client for communicating with the Blender add-on.

Used by MCP "tools" that send-code to the Blender add-on.
"""

__all__ = (
    "get_connection_params",
    "send_code",
)

import json
import os
import socket
import tempfile
from pathlib import Path

_DEFAULT_HOST = "localhost"
# The Agent MCP Bridge add-on listens here (the stock Blender MCP add-on uses 9876).
_DEFAULT_PORT = 9877
_TIMEOUT = 300.0
_RECV_BUFFER_SIZE = 65536


def get_connection_params() -> tuple[str, int]:
    host = os.environ.get("BLENDER_MCP_HOST", _DEFAULT_HOST)
    port = int(os.environ.get("BLENDER_MCP_PORT", str(_DEFAULT_PORT)))
    return host, port


def _private_dir(path: Path) -> bool:
    try:
        info = path.stat()
    except OSError:
        return False
    getuid = getattr(os, "getuid", None)
    owned = getuid is None or info.st_uid == getuid()
    return path.is_dir() and owned and (info.st_mode & 0o077) == 0


def token_path(port: int) -> Path:
    """
    Where the bridge on ``port`` keeps its session token. Keep in step with ``token_path`` in
    the Agent MCP Bridge add-on (``agent_bridge/mcp_to_blender_server.py``).
    """
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if runtime and _private_dir(Path(runtime)):
        base = Path(runtime)
    else:
        getuid = getattr(os, "getuid", None)
        user = str(getuid()) if getuid is not None else os.environ.get("USERNAME", "user")
        base = Path(tempfile.gettempdir()) / "blender-agent-{:s}".format(user)
    return base / "blender-agent-bridge-{:d}.token".format(port)


def _read_token(port: int) -> str:
    """The session token of the bridge on ``port``; it refuses requests without it."""
    path = token_path(port)
    if not _private_dir(path.parent):
        raise ConnectionError(
            "No Agent MCP Bridge token for port {:d}: {:s} is missing or not private. "
            "Ensure blender-agent is running with the Agent MCP Bridge add-on enabled and started.".format(
                port, str(path.parent))
        )
    try:
        return path.read_text(encoding="ascii").strip()
    except OSError as ex:
        raise ConnectionError(
            "No Agent MCP Bridge token for port {:d} at {:s}. "
            "Ensure blender-agent is running with the Agent MCP Bridge add-on enabled and started.".format(
                port, str(path))
        ) from ex


def send_code(code: str, strict_json: bool, checkpoint: bool = False) -> dict[str, object]:
    """
    Send Python code to the Blender add-on socket server for execution.

    Returns the full response dict from the add-on containing
    ``status`` (``"ok"`` or ``"error"``), ``result`` (on success),
    ``message`` (on error), and optionally ``stdout``/``stderr``
    captured during execution.

    With *checkpoint*, the add-on snapshots the file first and restores it if the code
    raises; the error response then carries ``rolled_back``.

    Raises ``ConnectionError`` when Blender is unreachable or
    returns an invalid response.
    """
    host, port = get_connection_params()
    request = json.dumps({
        "token": _read_token(port),
        "type": "execute",
        "code": code,
        "strict_json": strict_json,
        "checkpoint": checkpoint,
    }) + "\0"

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(_TIMEOUT)
            sock.connect((host, port))
            sock.sendall(request.encode("utf-8"))

            # Read response until the null byte delimiter.
            buf = bytearray()
            while True:
                chunk = sock.recv(_RECV_BUFFER_SIZE)
                if not chunk:
                    break
                buf.extend(chunk)
                if b"\0" in buf:
                    break
    except ConnectionRefusedError as ex:
        raise ConnectionError(
            "Cannot connect to Blender at {:s}:{:d}. "
            "Ensure blender-agent is running with the Agent MCP Bridge add-on enabled and started.".format(host, port)
        ) from ex
    except socket.timeout as ex:
        raise ConnectionError(
            "Blender connection timed out at {:s}:{:d}".format(host, port)
        ) from ex
    except OSError as ex:
        # NOTE: intentionally not catching `Exception` here.
        # Callers use `ConnectionError` to trigger a fallback path;
        # a broader catch would mask real bugs as connection failures.
        raise ConnectionError(
            "Socket error communicating with Blender at {:s}:{:d}: {:s}".format(host, port, str(ex))
        ) from ex

    if not buf:
        raise ConnectionError("Empty response from Blender")

    # Parse only up to the first null byte delimiter.
    line, _sep, _rest = buf.partition(b"\0")
    try:
        response: dict[str, object] = json.loads(line.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as ex:
        raise ConnectionError(
            "Invalid response from Blender at {:s}:{:d}: {:s}".format(host, port, str(ex))
        ) from ex
    return response
