# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
MCP server for the BlenderAgent build of Blender (fork of Blender Lab's blmcp).

Provides tools for LLM's, connecting to Blender via a bridge-server on port 9877.
All tools send code to the add-on to run.
"""

__all__ = (
    "main",
)

import argparse
import importlib
import json
import os
import pkgutil
import struct
from collections.abc import Sequence
from typing import Any, cast, override

import yaml
from mcp.server.fastmcp import FastMCP  # pylint: disable=import-error,no-name-in-module
from mcp.types import ContentBlock, TextContent
from mcp.types import Tool as MCPTool

# NOTE(@ideasman42): this was written to support LLAMA-C++'s Web UI,
# which is one of the nicer ways to run this locally.
# It is not full HTTP support because there looks to be many options for this protocol.
# This could be disabled if it no longer serves its purpose - as most agents wont use STDIO.
_USE_HTTP_SUPPORT = True

_TRANSPORTS = ("stdio", *(("http",) if _USE_HTTP_SUPPORT else ()))


_FLOAT = struct.Struct("<f")


def _untitled(schema: Any, names: bool = False) -> Any:
    """A JSON schema without the ``title`` pydantic gives every argument, which only repeats its name."""
    if isinstance(schema, dict):
        return {key: _untitled(value, not names and key in ("properties", "$defs"))
                for key, value in cast("dict[str, Any]", schema).items()
                if names or key != "title" or not isinstance(value, str)}
    if isinstance(schema, list):
        return [_untitled(value) for value in cast("list[Any]", schema)]
    return schema


def _shortened(value: Any) -> Any:
    """
    ``value`` with each number that is exactly a 32-bit float, as most of Blender's are, in the fewest
    digits that name it: 0.3, not 0.30000001192092896. Other numbers keep every digit.
    """
    if isinstance(value, float):
        if len(repr(value)) > 11 and abs(value) < 3e38 and _FLOAT.unpack(_FLOAT.pack(value))[0] == value:
            for digits in range(6, 10):
                short = float(f"{value:.{digits}g}")
                if _FLOAT.pack(short) == _FLOAT.pack(value):
                    return short
        return value
    if isinstance(value, dict):
        return {key: _shortened(item) for key, item in cast("dict[str, Any]", value).items()}
    if isinstance(value, list):
        return [_shortened(item) for item in cast("list[Any]", value)]
    return value


def _compact(blocks: list[ContentBlock]) -> list[ContentBlock]:
    """An answer's ``blocks``, the JSON in them without its spaces and spare digits."""
    made: list[ContentBlock] = []
    for block in blocks:
        if isinstance(block, TextContent) and block.text[:1] in ("{", "["):
            try:
                text = json.dumps(_shortened(json.loads(block.text)), ensure_ascii=False, separators=(",", ":"))
            except ValueError:  # a text that only begins as JSON does
                text = block.text
            block = TextContent(type="text", text=text)
        made.append(block)
    return made


class _Server(FastMCP):
    """FastMCP, spending fewer of the client's tokens: compact JSON answers, and schemas without titles."""

    @override
    async def list_tools(self) -> list[MCPTool]:
        tools = await super().list_tools()
        for tool in tools:
            tool.inputSchema = _untitled(tool.inputSchema)
            tool.outputSchema = _untitled(tool.outputSchema)
        return tools

    @override
    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Sequence[ContentBlock] | dict[str, Any]:
        answer: Any = await super().call_tool(name, arguments)
        if isinstance(answer, tuple):  # (blocks, structured), the blocks written with an indent of 2
            blocks, structured = cast("tuple[list[ContentBlock], dict[str, Any]]", answer)
            if structured.keys() == {"result"} and isinstance(structured["result"], str):
                return answer  # a text, given as it is
            answer = _compact(blocks), _shortened(structured)
        elif isinstance(answer, list):
            answer = _compact(cast("list[ContentBlock]", answer))
        return answer


def main() -> int:
    parser = argparse.ArgumentParser(description="MCP server for the BlenderAgent build of Blender.")
    parser.add_argument(
        "--transport", "-t",
        choices=_TRANSPORTS,
        default="stdio",
        help="Transport protocol (default: stdio).",
    )
    if _USE_HTTP_SUPPORT:
        parser.add_argument(
            "--host",
            default="127.0.0.1",
            help="Host to bind to for HTTP transports (default: 127.0.0.1).",
        )
        parser.add_argument(
            "--port", "-p",
            type=int,
            default=8000,
            help="Port to bind to for HTTP transports (default: 8000).",
        )
    args = parser.parse_args()

    # Load prompts.
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    with open(os.path.join(data_dir, "prompts.yml"), encoding="utf-8") as fh:
        prompts = yaml.safe_load(fh)

    mcp = _Server("blender-agent", instructions=str(prompts["initial_instructions"]))

    # Auto-discover and register all tools (they are never un-registered).
    import blmcp.tools as tools_pkg

    for _importer, modname, _ispkg in pkgutil.iter_modules(tools_pkg.__path__):
        if modname.endswith("_toolcode") or modname.startswith("_template_"):
            continue
        mod = importlib.import_module("blmcp.tools.{:s}".format(modname))
        if hasattr(mod, "register"):
            mod.register(mcp)

    transport = args.transport
    if _USE_HTTP_SUPPORT and transport == "http":
        # pylint: disable-next=import-error,no-name-in-module
        from mcp.server.fastmcp.server import TransportSecuritySettings  # type: ignore[attr-defined]
        from starlette.applications import Starlette
        from starlette.middleware.cors import CORSMiddleware

        transport = "streamable-http"

        mcp.settings.host = args.host
        mcp.settings.port = args.port
        mcp.settings.streamable_http_path = "/"
        mcp.settings.stateless_http = True
        mcp.settings.transport_security = TransportSecuritySettings(
            enable_dns_rebinding_protection=False,
        )

        # Add CORS middleware so browser-based clients
        # (e.g. llama.cpp web UI) can connect without preflight failures.
        _orig = mcp.streamable_http_app

        def _app_with_cors() -> Starlette:
            app = _orig()
            app.add_middleware(
                CORSMiddleware,
                allow_origins=["*"],
                allow_methods=["*"],
                allow_headers=["*"],
            )
            return app

        mcp.streamable_http_app = _app_with_cors  # type: ignore[method-assign]

    mcp.run(transport=transport)
    return 0
