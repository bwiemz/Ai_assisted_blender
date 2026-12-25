# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
What this server reads from its environment: where the bridge listens, where its session token
lives, and which Blender binary to run. Imports nothing from this package, so every helper can
use it.
"""

__all__ = (
    "blender_path",
    "get_connection_params",
    "private_dir",
    "token_path",
)

import os
import tempfile
from pathlib import Path

_DEFAULT_HOST = "localhost"
# The Agent MCP Bridge add-on listens here (the stock Blender MCP add-on uses 9876).
_DEFAULT_PORT = 9877


def get_connection_params() -> tuple[str, int]:
    """``(BLENDER_MCP_HOST, BLENDER_MCP_PORT)``, by default ``("localhost", 9877)``."""
    host = os.environ.get("BLENDER_MCP_HOST", _DEFAULT_HOST)
    port = int(os.environ.get("BLENDER_MCP_PORT", str(_DEFAULT_PORT)))
    return host, port


def blender_path() -> str:
    """The Blender binary tools run: ``BLENDER_PATH``, or the ``blender-agent`` launcher."""
    # Never the stock `blender`: command-line tools need the build that has the `agent` toolkit.
    return os.environ.get("BLENDER_PATH", "blender-agent")


def private_dir(path: Path) -> bool:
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
    Where the bridge on ``port`` keeps its session token. Keep in step with ``token_path`` in
    the Agent MCP Bridge add-on (``agent_bridge/mcp_to_blender_server.py``).
    """
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "blender-agent"
    elif runtime and private_dir(Path(runtime)):
        base = Path(runtime)
    else:
        base = Path(tempfile.gettempdir()) / "blender-agent-{:d}".format(os.getuid())
    return base / "blender-agent-bridge-{:d}.token".format(port)
