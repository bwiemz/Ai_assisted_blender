# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
CLI command handler for running the MCP server in background mode.

Started via ``blender-agent --background file.blend --command agent_bridge``.
"""

__all__ = (
    "cli_execute",
)

import argparse
import os
import signal
import threading
import time
from types import FrameType

from . import execute_blocking
from . import mcp_to_blender_server


def _interrupt(_signum: int, _frame: FrameType | None) -> None:
    raise KeyboardInterrupt


def _end_with(parent: int) -> None:
    """Stop, as at a terminate signal, once this process's parent is another one than ``parent``."""
    def watch() -> None:
        while os.getppid() == parent:
            time.sleep(1.0)
        os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=watch, name="agent bridge parent", daemon=True).start()


def cli_execute(argv: list[str]) -> int:
    """
    Block and serve MCP requests until interrupted.
    """
    parser = argparse.ArgumentParser(
        prog="agent_bridge",
        description=(
            "Start the Blender MCP server. "
            "Deferred responses are not supported in background mode; "
            "each request must complete before returning."
        ),
    )
    parser.add_argument(
        "--host",
        default=mcp_to_blender_server.DEFAULT_HOST,
        help="Host to bind to.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=mcp_to_blender_server.DEFAULT_PORT,
        help="Port to listen on.",
    )
    parser.add_argument(
        "--parent",
        type=int,
        help="Stop when this process, which started the bridge, is gone (not on Windows).",
    )
    args = parser.parse_args(argv)

    try:
        mcp_to_blender_server.start(args.host, args.port)
    except Exception as ex:  # pylint: disable=broad-exception-caught
        print("Error: {:s}".format(str(ex)))
        return 1

    print("MCP server started on {:s}:{:d}, press Ctrl+C to exit.".format(args.host, args.port))

    # Blender's Python installs no signal handlers, so Ctrl+C or a terminate signal would end the
    # process without `stop`, leaving the session token file behind. Turn both into
    # KeyboardInterrupt, which `execute_blocking.run` treats as a clean exit.
    previous = {sig: signal.signal(sig, _interrupt) for sig in (signal.SIGINT, signal.SIGTERM)}
    if args.parent is not None:
        _end_with(args.parent)
    try:
        execute_blocking.run()
    finally:
        mcp_to_blender_server.stop()
        for sig, handler in previous.items():
            # None stands for a handler of Blender's own, which Python cannot put back.
            signal.signal(sig, signal.SIG_DFL if handler is None else handler)
    return 0
