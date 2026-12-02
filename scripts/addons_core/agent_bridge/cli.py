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
import signal
from types import FrameType

from . import execute_blocking
from . import mcp_to_blender_server


def _interrupt(_signum: int, _frame: FrameType | None) -> None:
    raise KeyboardInterrupt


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
    try:
        execute_blocking.run()
    finally:
        mcp_to_blender_server.stop()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return 0
