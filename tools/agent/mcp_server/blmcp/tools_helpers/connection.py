# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Socket client for communicating with the Blender add-on.

Used by MCP "tools" that send-code to the Blender add-on.
"""

__all__ = (
    "get_connection_params",  # Re-exported from `environment`, where it lives.
    "send_code",
    "token_path",  # Re-exported from `environment`, where it lives.
)

import json
import socket

from .environment import get_connection_params, private_dir, token_path

_TIMEOUT = 300.0
_RECV_BUFFER_SIZE = 65536


def _read_token(port: int) -> str:
    """The session token of the bridge on ``port``; it refuses requests without it."""
    from .bridge_process import no_bridge_message

    path = token_path(port)
    if not private_dir(path.parent):
        raise ConnectionError("{:s} (The token folder {:s} is missing or not private.)".format(
            no_bridge_message(port), str(path.parent)))
    try:
        return path.read_text(encoding="ascii").strip()
    except OSError as ex:
        raise ConnectionError("{:s} (There is no token at {:s}.)".format(
            no_bridge_message(port), str(path))) from ex


def send_code(code: str, strict_json: bool, checkpoint: bool = False, *, autostart: bool = True) -> dict[str, object]:
    """
    Send Python code to the Blender add-on socket server for execution.

    Returns the full response dict from the add-on containing
    ``status`` (``"ok"`` or ``"error"``), ``result`` (on success),
    ``message`` (on error), and optionally ``stdout``/``stderr``
    captured during execution.

    With *checkpoint*, the add-on snapshots the file first and restores it if the code
    raises; the error response then carries ``rolled_back``.

    When no bridge answers, a headless one is started first (``bridge_process``; off with
    ``BLENDER_AGENT_AUTOSTART=0``, or with *autostart* false for a question only a running
    bridge can answer), and the first response after that carries ``notice``.

    Raises ``ConnectionError`` when Blender is unreachable or
    returns an invalid response.
    """
    from . import bridge_process

    host, port = get_connection_params()
    if autostart and bridge_process.autostart_enabled():
        _ = bridge_process.ensure_bridge(host, port)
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
        raise ConnectionError("Cannot connect to Blender at {:s}:{:d}. {:s}".format(
            host, port, bridge_process.no_bridge_message(port))) from ex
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
    notice = bridge_process.take_notice()
    if notice is not None:
        response["notice"] = notice
    return response
