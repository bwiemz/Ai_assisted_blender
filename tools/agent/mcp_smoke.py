# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
End-to-end test of the installed BlenderAgent MCP stack: a headless blender-agent running the
Agent MCP Bridge on a free port, and the installed MCP server driven over stdio by the official
MCP client. Run with the server's venv after tools/agent/install.sh::

    ~/BlenderAgent/install/mcp_server/.venv/bin/python tools/agent/mcp_smoke.py

Never touches port 9876 (stock Blender MCP) or 9877 (an interactive blender-agent).
"""

import asyncio
import base64
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, cast

from blmcp.tools_helpers.connection import token_path
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import CallToolResult, ImageContent, TextContent

ROOT = Path(os.environ.get("BLENDER_AGENT_ROOT", Path.home() / "BlenderAgent"))
BLENDER = ROOT / "install" / "blender-5.3-agent" / "blender"
SERVER = ROOT / "install" / "mcp_server" / ".venv" / "bin" / "blender-agent-mcp"
RESERVED_PORTS = {9876, 9877}


def free_port() -> int:
    while True:
        with socket.socket() as sock:
            sock.bind(("localhost", 0))
            port = int(sock.getsockname()[1])
        if port not in RESERVED_PORTS:
            return port


def start_bridge(port: int) -> subprocess.Popen[bytes]:
    proc = subprocess.Popen(
        [str(BLENDER), "--background", "--factory-startup", "--online-mode", "--addons", "agent_bridge",
         "--command", "agent_bridge", "--port", str(port)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + 60.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"bridge exited with {proc.returncode}")
        try:
            with socket.create_connection(("localhost", port), timeout=0.5):
                return proc
        except OSError:
            time.sleep(0.2)
    proc.kill()
    raise RuntimeError("bridge did not start listening within 60 s")


class Checks:
    def __init__(self) -> None:
        self.failures: list[str] = []

    def check(self, condition: bool, what: str) -> None:
        print(("ok   " if condition else "FAIL ") + what)
        if not condition:
            self.failures.append(what)


def text_of(result: CallToolResult) -> str:
    return "\n".join(c.text for c in result.content if isinstance(c, TextContent))


def json_of(result: CallToolResult) -> dict[str, Any]:
    if result.structuredContent is not None:
        content = result.structuredContent
        # FastMCP wraps non-object return types as {"result": ...}.
        inner = content.get("result")
        return cast("dict[str, Any]", inner) if isinstance(inner, dict) and len(content) == 1 else content
    return cast("dict[str, Any]", json.loads(text_of(result)))


async def run(port: int, checks: Checks) -> None:
    env = {**os.environ, "BLENDER_MCP_PORT": str(port)}
    params = StdioServerParameters(command=str(SERVER), args=[], env=env)
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        _ = await session.initialize()
        tools = {t.name: t for t in (await session.list_tools()).tools}
        for name in ("agent_mesh_health", "agent_snapshot", "agent_node_schema", "agent_rna_schema",
                     "agent_build_node_tree", "agent_checkpoint", "agent_api_reference"):
            checks.check(name in tools, f"tool {name} registered")
        exec_props = tools["execute_blender_code"].inputSchema["properties"]
        checks.check("checkpoint" in exec_props, "execute_blender_code has a checkpoint option")

        health = json_of(await session.call_tool("agent_mesh_health", {"object_name": "Cube"}))
        checks.check(health.get("faces") == 6 and health.get("object") == "Cube", "mesh health of the default cube")

        bad = await session.call_tool("agent_mesh_health", {"object_name": "Cub"})
        checks.check(bad.isError and "Cube" in text_of(bad), "unknown object is an error naming 'Cube'")

        snap = await session.call_tool(
            "agent_snapshot", {"objects": ["Cube"], "views": ["front", "three_quarter"], "size": 64})
        images = [c for c in snap.content if isinstance(c, ImageContent)]
        size = struct.unpack(">II", base64.b64decode(images[0].data)[16:24]) if images else None
        checks.check(not snap.isError and size == (128, 64), f"snapshot is a 128x64 PNG (got {size})")

        schema = json_of(await session.call_tool("agent_node_schema", {"search": "principled"}))
        idnames = {n["bl_idname"] for n in schema.get("node_types", [])}
        checks.check("ShaderNodeBsdfPrincipled" in idnames, "node schema search finds Principled BSDF")

        broken = await session.call_tool("agent_build_node_tree", {
            "material": "M_Smoke", "spec": {"nodes": {"b": {
                "type": "ShaderNodeBsdfPrincipled", "inputs": {"Basecolor": [1, 0, 0, 1]}}}}})
        checks.check(broken.isError and "Base Color" in text_of(broken),
                     "invalid node spec is rejected with the closest socket name")

        rollback = json_of(await session.call_tool("execute_blender_code", {
            "checkpoint": True,
            "code": "import bpy\nbpy.data.objects.remove(bpy.data.objects['Cube'])\nraise ValueError('boom')\n"}))
        checks.check(rollback.get("status") == "error" and rollback.get("rolled_back") is True,
                     "failing code with checkpoint reports rolled_back")
        state = json_of(await session.call_tool("execute_blender_code", {
            "code": "import bpy\nresult = {'cube': 'Cube' in bpy.data.objects, "
                    + "'smoke': 'M_Smoke' in bpy.data.materials}"}))
        checks.check(state.get("result") == {"cube": True, "smoke": False},
                     f"file unchanged after both failures (got {state.get('result')})")

        listing = json_of(await session.call_tool("agent_checkpoint", {"action": "push", "name": "smoke"}))
        checks.check([c["name"] for c in listing.get("checkpoints", [])] == ["smoke"], "checkpoint push and list")

        reference = await session.call_tool("agent_api_reference", {"topic": "health"})
        checks.check("report" in text_of(reference), "toolkit reference for agent.health")


def raw_request(port: int, request: dict[str, Any]) -> dict[str, Any]:
    """One request straight to the bridge's socket, as any local process could send it."""
    with socket.create_connection(("localhost", port), timeout=30.0) as sock:
        sock.sendall(json.dumps(request).encode("utf-8") + b"\0")
        buf = bytearray()
        while b"\0" not in buf:
            chunk = sock.recv(65536)
            if not chunk:
                break
            buf.extend(chunk)
    return cast("dict[str, Any]", json.loads(bytes(buf).partition(b"\0")[0]))


def check_token(port: int, checks: Checks) -> None:
    path = token_path(port)
    mode = path.stat().st_mode & 0o777 if path.exists() else None
    checks.check(mode == 0o600, f"the session token file is readable by this user only (mode {mode and oct(mode)})")
    code = {"type": "execute", "code": "result = {'ran': True}", "strict_json": True}
    for label, extra in (("no token", {}), ("a wrong token", {"token": "x" * 43})):
        response = raw_request(port, {**code, **extra})
        checks.check(response.get("status") == "error" and "Refused" in str(response.get("message")),
                     f"a request with {label} is refused")
    response = raw_request(port, {**code, "token": path.read_text(encoding="ascii")})
    checks.check(response.get("result") == {"ran": True}, "a request with the session token runs")


def stop_bridge(bridge: subprocess.Popen[bytes]) -> None:
    """Ctrl+C, as a user stops it, so the bridge removes its token; kill it if that fails."""
    bridge.send_signal(signal.SIGINT)
    try:
        _ = bridge.wait(timeout=10)
    except subprocess.TimeoutExpired:
        bridge.kill()
        _ = bridge.wait(timeout=10)


def main() -> int:
    for path in (BLENDER, SERVER):
        if not path.exists():
            print(f"missing {path}; run tools/agent/install.sh", file=sys.stderr)
            return 2
    port = free_port()
    print(f"bridge on port {port}")
    bridge = start_bridge(port)
    checks = Checks()
    try:
        asyncio.run(run(port, checks))
        check_token(port, checks)
    finally:
        stop_bridge(bridge)
    checks.check(not token_path(port).exists(), "the token file is removed when the bridge stops")
    if checks.failures:
        print(f"{len(checks.failures)} failed")
        return 1
    print("all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
