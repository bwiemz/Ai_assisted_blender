# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
End-to-end test of the installed BlenderAgent MCP stack: a headless blender-agent running the
Agent MCP Bridge on a free port, and the installed MCP server driven over stdio by the official
MCP client. Run with the server's venv after tools/agent/install.sh::

    ~/BlenderAgent/install/mcp_server/.venv/bin/python tools/agent/mcp_smoke.py

Never touches port 9876 (stock Blender MCP) or 9877 (an interactive blender-agent).
``--units`` runs only the in-process checks of the server's helpers (no Blender needed).
"""

import ast
import asyncio
import base64
import importlib.util
import json
import os
import re
import shlex
import signal
import site
import socket
import sqlite3
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, cast
from unittest import mock

if "BLENDER_AGENT_SERVER" in os.environ:  # as start.py does: on Windows a library there is found by a .pth file
    site.addsitedir(str(Path(os.environ["BLENDER_AGENT_SERVER"]).parent / "packages"))

from agent_paths import BLENDER, ROOT
from blmcp.tools_helpers import bridge_process, child_process, jobs
from blmcp.tools_helpers.blender_cli import ERROR_PREFIX, RESULT_PREFIX, run_blender_cli
from blmcp.tools_helpers.connection import token_path
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import CallToolResult, ImageContent, TextContent

#: The installed server, or that of a download (``ci.py smoke``), which this Python runs.
SERVER = [sys.executable, "-I", os.environ["BLENDER_AGENT_SERVER"]] if "BLENDER_AGENT_SERVER" in os.environ else [
    str(ROOT / "install" / "mcp_server" / ".venv" / "bin" / "blender-agent-mcp")]
CRITIC_WORKER = Path(__file__).resolve().parent / "critic" / "worker.py"
RESERVED_PORTS = {9876, 9877}
WINDOWS = os.name == "nt"


def free_port() -> int:
    while True:
        with socket.socket() as sock:
            sock.bind(("localhost", 0))
            port = int(sock.getsockname()[1])
        if port not in RESERVED_PORTS:
            return port


def start_bridge(port: int, labels: str) -> subprocess.Popen[bytes]:
    """
    A headless bridge on ``port`` whose label store (G1 and G3 rows, critiques, pairs) is ``labels``. The
    recipes saved through it go there too, never to the library of whoever runs this.
    """
    proc = subprocess.Popen(
        [str(BLENDER), "--background", "--factory-startup", "--online-mode", "--addons", "agent_bridge",
         "--command", "agent_bridge", "--port", str(port)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        env={**os.environ, "BLENDER_AGENT_LABELS": labels, "AGENT_RECIPES": str(Path(labels) / "recipes")})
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


def result_of(answer: dict[str, Any]) -> dict[str, Any]:
    """The ``result`` dict in a tool's answer, or an empty dict when there is none."""
    inner = answer.get("result")
    return cast("dict[str, Any]", inner) if isinstance(inner, dict) else {}


def text_of(result: CallToolResult) -> str:
    return "\n".join(c.text for c in result.content if isinstance(c, TextContent))


def json_of(result: CallToolResult) -> dict[str, Any]:
    if result.structuredContent is not None:
        content = result.structuredContent
        # FastMCP wraps non-object return types as {"result": ...}.
        inner = content.get("result")
        return cast("dict[str, Any]", inner) if isinstance(inner, dict) and len(content) == 1 else content
    if result.isError:
        raise RuntimeError(f"the tool failed: {text_of(result)}")
    return cast("dict[str, Any]", json.loads(text_of(result)))


def described(result: CallToolResult) -> dict[str, Any]:
    """The JSON beside the pictures in a tool's answer, or an empty dict when the tool failed."""
    return {} if result.isError else cast("dict[str, Any]", json.loads(text_of(result)))


def make_ledger(folder: str) -> None:
    """
    Create a throwaway spend ledger in ``folder``: the server's tools never create one, since
    a recreated ledger would forget the breaker. The source tree's ledger code shares the
    installed one's schema.
    """
    source = Path(__file__).resolve().parent / "spend" / "ledger.py"
    spec = importlib.util.spec_from_file_location("smoke_spend_ledger", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # @dataclass looks its module up while the module runs
    try:
        spec.loader.exec_module(module)
        module.Ledger(Path(folder) / "spend.sqlite", create=True)
    finally:
        del sys.modules[spec.name]


def start_critic(labels: str) -> subprocess.Popen[str]:
    """The critic worker with only its weightless fake model in use, on a private port, reading ``labels``."""
    return subprocess.Popen([sys.executable, str(CRITIC_WORKER), "--port", "0", "--mode", "RESIDENT"],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                            env={**os.environ, "BLENDER_AGENT_LABELS": labels})


async def run(port: int, checks: Checks, labels: str) -> None:
    # The spend tools write to a throwaway label store (``labels``, the bridge's too), never the
    # real ledger; the critic worker (the weightless fake model, on a private port) reads the same one.
    make_ledger(labels)
    worker = start_critic(labels)
    try:
        assert worker.stdout is not None
        ready = worker.stdout.readline()
        checks.check(ready.startswith("AGENT_CRITIC_READY "), f"the critic worker starts (got {ready!r})")
        critic = str(json.loads(ready.split(" ", 1)[1])["port"]) if ready.startswith("AGENT_CRITIC_READY ") else "0"
        await run_session(port, checks, labels, critic)
    finally:
        worker.kill()
        _ = worker.wait(10)
        if worker.stdout is not None:
            worker.stdout.close()


async def check_encoder(session: ClientSession, checks: Checks, labels: str) -> None:
    """agent_encoder_scores: the cube's panels drawn in Blender, scored by the fake model (no weights)."""
    asked = await session.call_tool("agent_encoder_scores", {
        "objects": ["Cube"], "views": ["front", "back"], "models": ["fake"]})
    if "BLENDER_AGENT_SERVER" in os.environ and not (ROOT / "install" / "critic" / "launch.py").is_file():
        checks.check(asked.isError and "the critic is not installed" in text_of(asked),
                     f"a download, which has no critic, says so (got {text_of(asked)[:200]})")
        return
    found = json_of(asked)
    scores = cast("dict[str, dict[str, float]]", found.get("scores") or {})
    checks.check(found.get("available") is True and set(scores.get("fake", {})) == {"front", "back"}
                 and found.get("advisory") == {"fake": True} and found.get("worst", {}).get("fake") in ("front", "back"),
                 f"agent_encoder_scores scores the cube's front and back (got {json.dumps(found)[:300]})")
    sheet = Path(str(found.get("sheet")))
    listing = sheet / "panels.json"
    listed = cast("dict[str, list[object]]", json.loads(listing.read_text(encoding="utf-8")) if listing.is_file() else {})
    checks.check(sheet.is_relative_to(Path(labels) / "sheets") and len(listed.get("panels", [])) == 4,
                 f"its panels (2 views x CLAY, SILHOUETTE) are in the label store's sheets (got {sheet})")
    unknown = json_of(await session.call_tool("agent_encoder_scores", {"objects": ["Cube"], "views": ["front"],
                                                                      "models": ["nope"]}))
    checks.check("unknown model" in str(unknown.get("error")), f"an unknown model is named (got {unknown})")


def g3_rows(labels: str) -> list[tuple[Any, ...]]:
    """The G3 rows in the throwaway label store ``labels``."""
    store = Path(labels) / "labels.sqlite"
    if not store.is_file():
        return []
    conn = sqlite3.connect(store)
    try:
        query = 'SELECT "check", region, value, passed, advisory FROM gate_results WHERE gate = ? ORDER BY id'
        return conn.execute(query, ("G3",)).fetchall()
    finally:
        conn.close()


async def check_critique(session: ClientSession, checks: Checks, labels: str) -> None:
    """Gate 3's harness: a rubric packet of the cube, its answer recorded, and an A/B pair in both orders."""
    made = await session.call_tool("agent_critique_packet", {"objects": ["Cube"], "asset_id": "smoke-cube",
                                                             "questions": ["melted_edges", "topology"], "size": 64})
    pictures = [c for c in made.content if isinstance(c, ImageContent)]
    texts = [json.loads(c.text) for c in made.content if isinstance(c, TextContent) and c.text.startswith("{")]
    found: dict[str, Any] = texts[0] if texts else {}
    asked = [q.get("id") for q in cast("list[dict[str, Any]]", found.get("questions", []))]
    packet = str(found.get("packet"))
    checks.check(not made.isError and len(pictures) == 1 and asked == ["melted_edges", "topology"]
                 and found.get("parts") == ["Cube"] and found.get("schema", {}).get("properties", {})
                 .get("answers", {}).get("required") == asked and Path(packet).is_relative_to(Path(labels) / "critiques")
                 and found.get("asset_id") == "smoke-cube",
                 f"agent_critique_packet gives the sheet, its questions and schema (got {text_of(made)[:300]})")
    answer = {"answers": {"melted_edges": "no", "topology": "yes"},
              "critique": [{"part": "Cube", "defect": "bad_topology", "severity": 1}]}
    wrong = await session.call_tool("agent_critique_submit", {"packet": packet, "answer": {
        **answer, "critique": [{"part": "Cube", "defect": "wobbly", "severity": 1}]}})
    checks.check(wrong.isError and "defect" in text_of(wrong) and g3_rows(labels) == [],
                 f"an unknown defect is refused, naming defect, and nothing is recorded (got {text_of(wrong)[:200]})")
    sent = json_of(await session.call_tool("agent_critique_submit", {"packet": packet, "answer": answer}))
    checks.check(sent.get("answers") == answer["answers"]
                 and g3_rows(labels) == [("melted_edges", None, None, 1, 1), ("topology", None, None, 0, 1),
                                         ("critique.bad_topology", "Cube", 1.0, 0, 1)],
                 f"agent_critique_submit records advisory G3 rows (got {sent}, {g3_rows(labels)})")
    pictured = [f"{labels}/smoke_a.png", f"{labels}/smoke_b.png"]
    _ = json_of(await session.call_tool("execute_blender_code", {"code": (
        "import numpy as np\nfrom agent import image\np = np.ones((48, 64, 4), np.float32)\n"
        f"image.write({pictured[0]!r}, p, origin='TOP')\np[..., 1] = 0.2\n"
        f"image.write({pictured[1]!r}, p, origin='TOP')\nresult = {{}}")}))
    paired = await session.call_tool("agent_pairwise_packet", {"a": pictured[0], "b": pictured[1],
                                                               "question": "Which reads better?"})
    pair_images = [c for c in paired.content if isinstance(c, ImageContent)]
    pair_texts = [json.loads(c.text) for c in paired.content if isinstance(c, TextContent) and c.text.startswith("{")]
    pair: dict[str, Any] = pair_texts[0] if pair_texts else {}
    orders = [(p.get("order"), p.get("left")) for p in cast("list[dict[str, Any]]", pair.get("packets", []))]
    checks.check(not paired.isError and len(pair_images) == 2 and orders == [("AB", pictured[0]), ("BA", pictured[1])]
                 and Path(str(pair.get("path"))).is_relative_to(Path(labels) / "pairs"),
                 f"agent_pairwise_packet shows the pair in both orders (got {text_of(paired)[:300]})")
    same = json_of(await session.call_tool("agent_pairwise_resolve", {
        "pair": str(pair.get("path")), "answer_ab": {"winner": "left"}, "answer_ba": {"winner": "right"}}))
    split = json_of(await session.call_tool("agent_pairwise_resolve", {
        "pair": str(pair.get("path")), "answer_ab": {"winner": "left"}, "answer_ba": {"winner": "left"}}))
    checks.check(same == {"winner": "A", "consistent": True} and split == {"winner": None, "consistent": False},
                 f"agent_pairwise_resolve: a winner only when both orders agree (got {same}, {split})")
    relative = await session.call_tool("agent_pairwise_packet", {"a": "smoke_a.png", "b": pictured[1],
                                                                 "question": "Which reads better?"})
    checks.check(relative.isError and "absolute" in text_of(relative),
                 f"a relative picture path is refused (got {text_of(relative)[:200]})")


async def check_spend(session: ClientSession, checks: Checks, folder: str) -> None:
    """
    The reservation step of paid generation, against a throwaway ledger: no paid call. A download has
    no spend gate, so its server must not offer the step.
    """
    offered = [tool.name for tool in (await session.list_tools()).tools if tool.name.startswith("agent_spend_")]
    if "BLENDER_AGENT_SERVER" in os.environ and not (ROOT / "install" / "spend").is_dir():
        checks.check(offered == [], f"without the spend gate its tools are not offered (got {offered})")
        return
    checks.check(sorted(offered) == ["agent_spend_reserve", "agent_spend_result", "agent_spend_status"],
                 f"with the spend gate its tools are offered (got {offered})")
    good, cut = f"{folder}/input.png", f"{folder}/cut.png"
    _ = json_of(await session.call_tool("execute_blender_code", {"code": (
        "import numpy as np\nfrom agent import image\n"
        "p = np.zeros((1024, 1024, 4), np.float32)\np[200:824, 300:724] = (0.8, 0.1, 0.1, 1.0)\n"
        f"image.write({good!r}, p, origin='TOP')\n"
        "p[:, :] = 0.0\np[300:700, 0:400] = (0.8, 0.1, 0.1, 1.0)\n"
        f"image.write({cut!r}, p, origin='TOP')\nresult = {{}}")}))
    lite = {"ai_model": "meshy-6-lite", "should_texture": False}
    made = json_of(await session.call_tool("agent_spend_reserve", {
        "service": "meshy", "tool": "meshy_image_to_3d", "inputs": {"file_path": good, **lite}, "tier": 3,
        "asset": "smoke_prop"}))
    framing = cast("list[dict[str, Any]]", made.get("framing", []))
    checks.check(isinstance(made.get("reservation"), int) and made.get("est_usd") == 0.1
                 and len(framing) == 1 and framing[0].get("ok") is True,
                 f"agent_spend_reserve reserves a framed input at $0.10 (got {json.dumps(made)[:300]})")
    again = json_of(await session.call_tool("agent_spend_reserve", {
        "service": "meshy", "tool": "meshy_image_to_3d", "inputs": {"file_path": good, **lite}, "tier": 3,
        "asset": "smoke_prop"}))
    checks.check(again.get("fallback") == "LOCAL_OR_TRIAGE" and again.get("queued") == "cap_hit",
                 f"a second Tier 3 generation is refused and queued for triage (got {json.dumps(again)[:300]})")
    status = json_of(await session.call_tool("agent_spend_status", {}))
    live = cast("list[dict[str, Any]]", status.get("live", []))
    checks.check(status.get("day_usd") == 0 and len(live) == 1 and live[0].get("asset") == "smoke_prop",
                 f"agent_spend_status lists the live reservation (got {json.dumps(status)[:300]})")
    _ = json_of(await session.call_tool("agent_spend_result", {"input_hash": made.get("input_hash"),
                                                              "path": f"{folder}/smoke.glb"}))
    cached = json_of(await session.call_tool("agent_spend_reserve", {
        "service": "meshy", "tool": "meshy_image_to_3d", "inputs": {"file_path": good, **lite}, "tier": 2,
        "asset": "smoke_wall"}))
    checks.check(cached.get("cached") == f"{folder}/smoke.glb",
                 f"an input generated before is refused with its cached result (got {json.dumps(cached)[:300]})")
    edge = json_of(await session.call_tool("agent_spend_reserve", {
        "service": "meshy", "tool": "meshy_image_to_3d", "inputs": {"file_path": cut, **lite}, "tier": 2,
        "asset": "smoke_edge"}))
    edge_framing = cast("list[dict[str, Any]]", edge.get("framing", []))
    checks.check("framing" in str(edge.get("refused")) and bool(edge_framing)
                 and "touches_edge" in edge_framing[0].get("problems", []),
                 f"an input cut at the edge is refused by the framing check (got {json.dumps(edge)[:300]})")
    remesh = await session.call_tool("agent_spend_reserve", {
        "service": "meshy", "tool": "meshy_remesh", "inputs": {"input_task_id": "t"}, "tier": 3, "asset": "x"})
    checks.check(remesh.isError and "meshy_remesh" in text_of(remesh),
                 f"a processing tool cannot be reserved (got {text_of(remesh)[:200]})")


async def check_hand(session: ClientSession, checks: Checks) -> None:
    """Looking, drawing a form at the pixels looked at, a refused step, and taking it back."""
    guide = text_of(await session.call_tool("agent_hand_guide", {"topic": "draw"}))
    checks.check("path" in guide and "LOCK" in guide, f"agent_hand_guide tells of one step (got {guide[:200]!r})")
    looked = await session.call_tool("agent_hand_look", {"view": "front", "at": [0, 0, 5], "across": 2, "size": 256})
    seen: dict[str, Any] = {} if looked.isError else json.loads(text_of(looked))
    checks.check(any(isinstance(c, ImageContent) for c in looked.content) and looked.structuredContent is None
                 and bool(seen.get("view")), f"agent_hand_look gives a picture and its view (got {text_of(looked)[:300]})")
    step = {"do": "add", "kind": "BALL", "at": [128, 128], "size": 100, "name": "HandBall"}
    done = await session.call_tool("agent_hand_do", {"view": seen.get("view"), "steps": [step], "also": ["right"]})
    told: dict[str, Any] = {} if done.isError else json.loads(text_of(done))
    checks.check(any(isinstance(c, ImageContent) for c in done.content) and told.get("steps", [{}])[0].get("made") == "HandBall"
                 and len(told.get("also", [])) == 1, f"agent_hand_do adds a ball at a pixel and shows it from two sides (got {text_of(done)[:300]})")
    refused = await session.call_tool("agent_hand_do", {"view": seen.get("view"), "steps": [
        {"do": "add", "kind": "BALL", "at": [40, 40], "size": 20, "name": "HandLost"}, {"do": "sculp", "path": [[1, 1]]}]})
    names = result_of(json_of(await session.call_tool("execute_blender_code", {
        "code": "import bpy\nresult = {'names': [o.name for o in bpy.data.objects]}"}))).get("names", [])
    checks.check(refused.isError and "sculpt" in text_of(refused) and "HandLost" not in names and "HandBall" in names,
                 f"a wrong step is named and nothing of its call stays (got {text_of(refused)[:300]}, {names})")
    left_out = await session.call_tool("agent_hand_look", {"view": seen.get("view"), "without": ["HandB*"]})
    shows = [entry.get("name") for entry in json_of(left_out).get("shows", [])]
    checks.check(not left_out.isError and "HandBall" not in shows, f"agent_hand_look leaves out what it is told to (got {text_of(left_out)[:300]})")
    dressed = await session.call_tool("agent_hand_do", {"view": seen.get("view"), "steps": [
        {"do": "hair", "from": [[118, 82], [138, 82]], "tips": [[90, 150], [128, 160], [166, 150]], "onto": "HandBall", "name": "HandHair"},
        {"do": "finish", "on": "HandHair", "kind": "HAIR"}, {"do": "light", "side": -30, "height": 40}]})
    lit = await session.call_tool("agent_hand_look", {"view": seen.get("view"), "mode": "LIT", "grid": False})
    shows = [entry.get("name") for entry in json_of(lit).get("shows", [])] if not lit.isError else []
    checks.check(not dressed.isError and any(isinstance(c, ImageContent) for c in lit.content) and "HandHair" in shows,
                 f"hair is laid, finished and seen in its light (got {text_of(dressed)[:300]}, {text_of(lit)[:200]})")
    with tempfile.TemporaryDirectory(prefix="agent_smoke_film_") as folder:
        filmed = await session.call_tool("agent_hand_film", {
            "way": [{"at": 0, "stand": [0, -6, 5], "toward": "HandBall"}, {"at": 1, "stand": [1, -6, 5.5], "toward": "HandBall"}],
            "folder": folder, "size": [96, 54], "fps": 2, "finer": 1})
        rolled: dict[str, Any] = {} if filmed.isError else json.loads(text_of(filmed))
        checks.check(any(isinstance(c, ImageContent) for c in filmed.content) and rolled.get("drawn") == 2 and rolled.get("left") == 0,
                     f"agent_hand_film draws a film of two pictures (got {text_of(filmed)[:300]})")
    _ = await session.call_tool("agent_hand_undo", {})
    undone = json_of(await session.call_tool("agent_hand_undo", {}))
    names = result_of(json_of(await session.call_tool("execute_blender_code", {
        "code": "import bpy\nresult = {'names': [o.name for o in bpy.data.objects]}"}))).get("names", [])
    checks.check("HandBall" not in names, f"agent_hand_undo takes the ball back (got {json.dumps(undone)[:300]}, {names})")


async def run_session(port: int, checks: Checks, labels: str, critic: str) -> None:
    async with stdio_client(server_params(port, BLENDER_AGENT_LABELS=labels, BLENDER_AGENT_CRITIC_PORT=critic)) \
            as (read, write), \
            ClientSession(read, write) as session:
        _ = await session.initialize()
        tools = {t.name: t for t in (await session.list_tools()).tools}
        for name in ("agent_hand_look", "agent_hand_do", "agent_hand_film", "agent_hand_undo", "agent_hand_guide",
                     "agent_mesh_health", "agent_snapshot", "agent_node_schema", "agent_rna_schema",
                     "agent_build_node_tree", "agent_checkpoint", "agent_api_reference", "agent_qa_sheet",
                     "agent_reference_match", "agent_toon_snapshot", "agent_style_check", "agent_library_search",
                     "agent_diagnostic_sheet", "agent_encoder_scores", "agent_critique_packet", "agent_critique_submit",
                     "agent_pairwise_packet", "agent_pairwise_resolve", "agent_loop_begin", "agent_loop_step",
                     "agent_loop_decide", "agent_loop_rebase", "agent_loop_take_regeneration",
                     "agent_loop_abandon", "agent_run", "agent_render", "agent_memory", "agent_contact",
                     "agent_generate_3d", "agent_generate_status", "agent_generate_load",
                     "agent_generate_cancel", "agent_video_motion", "agent_video_motion_status",
                     "agent_video_motion_load", "agent_video_motion_cancel",
                     "agent_landscape", "agent_landscape_change", "agent_cave", "agent_create",
                     "agent_landscape_regenerate", "agent_landscape_lock", "agent_landscape_layer",
                     "agent_landscape_extend", "agent_landscape_path", "agent_landscape_walk", "agent_landscape_survey",
                     "agent_landmark", "agent_ruin", "agent_formation",
                     "agent_animal", "agent_film_strip", "agent_scene_map",
                     "agent_find_space", "agent_recipes", "agent_recipe_save", "agent_recipe_make", "agent_pointed_at",
                     "agent_furnish", "agent_light", "agent_weather", "agent_shots", "agent_take_shot", "agent_composition",
                     "agent_walk", "agent_checkup", "agent_material", "agent_styles", "agent_sync", "agent_town_district",
                     "agent_break", "agent_break_export", "agent_play", "agent_people", "agent_talk"):
            checks.check(name in tools, f"tool {name} registered")
        # What OpenAI's clients take: Codex shortens larger schemas, and passes structured results on
        # without the pictures beside them.
        unfit = [name for name, tool in tools.items() if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name)
                 or len(json.dumps(tool.inputSchema, separators=(",", ":"))) > 5000]
        checks.check(not unfit, f"every tool's name and schema suit OpenAI's clients (got {unfit})")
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
        checks.check(not [c for c in snap.content if isinstance(c, TextContent)],
                     f"a cube's snapshot has no wire note (got {text_of(snap)[:200]})")
        _ = json_of(await session.call_tool("execute_blender_code", {"code": (
            "import bpy\nbpy.ops.mesh.primitive_ico_sphere_add(subdivisions=6, location=(5, 0, 0))\n"
            "bpy.context.active_object.name = 'DenseBall'\nresult = {}")}))
        dense = await session.call_tool("agent_snapshot", {"objects": ["DenseBall"], "views": ["front"], "size": 64})
        notes = [json.loads(c.text) for c in dense.content if isinstance(c, TextContent) and c.text.startswith("{")]
        checks.check(not dense.isError and bool(notes) and notes[0].get("wire_skipped") == ["DenseBall"]
                     and notes[0]["wire_notes"]["DenseBall"]["views_skipped"] == ["front"],
                     f"a dense mesh's snapshot says its wire was left out (got {text_of(dense)[:300]})")
        _ = json_of(await session.call_tool("execute_blender_code", {"code": (
            "import bpy\nbpy.data.objects.remove(bpy.data.objects['DenseBall'])\nresult = {}")}))

        ran = await session.call_tool("agent_run", {"views": ["front"], "size": 64, "code": (
            "import bpy\nbpy.ops.mesh.primitive_plane_add(location=(3, 0, 0))\n"
            "bpy.context.active_object.name = 'RunPlane'\nresult = {'made': 'RunPlane'}")})
        ran_notes = described(ran)
        ran_images = [c for c in ran.content if isinstance(c, ImageContent)]
        checks.check(ran_notes.get("objects") == ["RunPlane"] and len(ran_images) == 1
                     and ran_notes.get("health", {}).get("RunPlane", {}).get("boundary_edges") == 4
                     and ran_notes.get("result") == {"made": "RunPlane"},
                     f"agent_run answers with the result, the new object, its health and a picture (got {text_of(ran)[:400]})")
        figures = await session.call_tool("execute_blender_code", {"code": (
            "import bpy\nc = bpy.data.objects['Cube']\nc.location.z = 0.3\n"
            "result = {'z': c.location.z, 'third': 1 / 3, 'text': '{ \"a\": 1 }'}\nc.location.z = 0.0")})
        checks.check('"z":0.3,"third":0.3333333333333333,' in text_of(figures) and "\n" not in text_of(figures)
                     and json.loads(text_of(figures)) == figures.structuredContent
                     and result_of(json_of(figures)).get("text") == '{ "a": 1 }',
                     f"answers are compact JSON, no digit lost (got {text_of(figures)[:200]})")
        titles = [tool.name for tool in (await session.list_tools()).tools
                  if '"title": "' in json.dumps(tool.inputSchema) + json.dumps(tool.outputSchema)]
        checks.check(not titles, f"no schema repeats its arguments' names as titles (got {titles})")
        broke = await session.call_tool("agent_run", {"code": (
            "import bpy\nbpy.data.objects.remove(bpy.data.objects['RunPlane'])\nraise ValueError('half way')")})
        kept = result_of(json_of(await session.call_tool("execute_blender_code", {
            "code": "import bpy\nresult = {'kept': 'RunPlane' in bpy.data.objects}"})))
        checks.check("half way" in text_of(broke) and json.loads(text_of(broke)).get("rolled_back") is True
                     and kept.get("kept") is True, f"a failed agent_run is rolled back (got {text_of(broke)[:400]})")
        video = json_of(await session.call_tool("agent_video_motion_status", {}))
        none = await session.call_tool("agent_video_motion_load", {"job": "20260101-000000-abcdef"})
        checks.check("ready" in video and "jobs" in video and none.isError and "no tracked video" in text_of(none),
                     f"agent_video_motion_status answers without a video (got {json.dumps(video)[:300]}, {text_of(none)[:200]})")

        land = json_of(await session.call_tool("agent_landscape", {
            "kind": "HILLS", "size": 200, "detail": "LOW", "biomes": ["MEADOW"], "rivers": 1, "lakes": 0, "waterfalls": 0,
            "density": 0.3, "name": "Smoke Land"}))
        checks.check(land.get("terrain") == "Smoke Land Terrain" and land.get("biomes") == {"MEADOW": 1.0}
                     and sum(land.get("plants", {}).values()) > 50, f"agent_landscape builds (got {json.dumps(land)[:300]})")
        locked = json_of(await session.call_tool("agent_landscape_lock", {
            "area": {"at": [50, 50], "radius": 20}, "area_name": "Keep"}))
        part = json_of(await session.call_tool("agent_landscape_regenerate", {
            "what": ["MOUNTAINS", "SNOW"], "area": {"at": [30, 30], "radius": 50}, "relief": 30}))
        refused = await session.call_tool("agent_landscape_change", {"settings": {"seed": 9}})
        opened = json_of(await session.call_tool("agent_landscape_lock", {"unlock": True}))
        checks.check([each["name"] for each in locked.get("locked", [])] == ["Keep"] and part.get("moved", 0.0) > 10.0
                     and part.get("biomes", {}).get("SNOW", 0.0) > 0.3 and "locked areas" in part.get("kept", [])
                     and refused.isError and "discard_edits" in text_of(refused) and opened == {"locked": []},
                     f"agent_landscape_regenerate changes a part (got {json.dumps([locked, part, opened])[:500]})")
        layered = [json_of(await session.call_tool("agent_landscape_layer", given)) for given in (
            {"layer": "Knoll", "what": "RAISE", "area": {"at": [-40, 40], "radius": 30}, "height": 9, "strength": 0.5},
            {"layer": "Knoll", "on": False}, {}, {"layer": "Knoll", "remove": "AWAY"})]
        checks.check(3.0 < layered[0].get("moved", 0.0) <= 4.5 and layered[1].get("moved") == layered[0].get("moved")
                     and [each["name"] for each in layered[2].get("layers", [])] == ["Knoll"] and layered[3].get("layers") == [],
                     f"agent_landscape_layer lays and removes (got {json.dumps(layered)[:500]})")
        looked = json_of(await session.call_tool("agent_landscape_survey", {"fix": True}))
        checks.check("SNOW" in looked.get("biomes", {}) and looked.get("woods", {}).get("trees", 0) > 0
                     and isinstance(looked.get("fixed"), int),
                     f"agent_landscape_survey looks it over (got {json.dumps(looked)[:400]})")
        walked = [json_of(await session.call_tool(tool, given)) for tool, given in (
            ("agent_landscape_path", {"to": [60, -60], "start": [-60, -50], "marks": False}), ("agent_landscape_path", {"count": 0}),
            ("agent_landscape_walk", {"start": [-60, -50], "to": [60, -60]}), ("agent_landscape_path", {"remove": True}))]
        route: dict[str, Any] = walked[2].get("route") or {}
        checks.check(walked[0].get("paths", [{}])[0].get("length", 0.0) > 100.0 and len(walked[1].get("paths", [])) == 1
                     and route.get("distance", 0.0) > 100.0 and walked[3].get("removed") == 1
                     and walked[3].get("paths") == [],
                     f"agent_landscape_path and _walk go over it (got {json.dumps(walked)[:500]})")
        winter = json_of(await session.call_tool("agent_landscape_change", {
            "name": "Smoke Land", "settings": {"season": "WINTER"}}))
        again = json_of(await session.call_tool("agent_landscape_change", {
            "name": "Smoke Land", "settings": {"density": 0.0, "map": [{"what": "LAKE", "at": [0, 0], "radius": 40}]},
            "discard_edits": True}))
        known = json_of(await session.call_tool("agent_landscape_change", {"name": "Smoke Land"}))
        checks.check(winter.get("season") == 1.0 and len(again.get("lakes", [])) == 1 and again.get("plants") == {}
                     and known.get("biomes") == ["MEADOW"] and known.get("density") == 0.0,
                     f"agent_landscape_change changes it (got {json.dumps([winter, again, known])[:400]})")
        more = json_of(await session.call_tool("agent_landscape_extend", {"side": "EAST", "settings": {"rivers": 0}}))
        checks.check(more.get("at") == [200.0, 0.0, 0.0] and more.get("joins") == {"WEST": "Smoke Land"},
                     f"agent_landscape_extend runs on from it (got {json.dumps(more)[:300]})")
        best = json_of(await session.call_tool("agent_landmark", {"kind": "OBELISK", "only_sites": 2, "landscape": "Smoke Land"}))
        stands = json_of(await session.call_tool("agent_landmark", {"kind": "OBELISK", "landscape": "Smoke Land"}))
        checks.check(best["sites"][0]["at"] == stands["at"][:2] and stands["object"] == "Obelisk" and stands["layer"] == "Obelisk Ground",
                     f"agent_landmark stands on the best of its places (got {json.dumps([best, stands])[:400]})")
        fell = json_of(await session.call_tool("agent_ruin", {"object_name": "Obelisk", "amount": 0.6}))
        again = json_of(await session.call_tool("agent_ruin", {"object_name": "Obelisk", "amount": 0.0, "overgrown": 0.0}))
        checks.check("Obelisk Rubble" in fell["about"] and again["about"] == [], f"agent_ruin and back (got {json.dumps([fell, again])[:300]})")
        best = json_of(await session.call_tool("agent_formation", {"kind": "TOR", "only_sites": 2, "landscape": "Smoke Land"}))
        stands = json_of(await session.call_tool("agent_formation", {"kind": "TOR", "landscape": "Smoke Land", "weathered": 0.7}))
        checks.check(best["sites"][0]["at"] == stands["at"][:2] and stands["object"] == "Tor" and stands["faces"] > 1000,
                     f"agent_formation stands on the best of its places (got {json.dumps([best, stands])[:400]})")
        several = json_of(await session.call_tool("agent_formation", {"count": 2, "size": 0.6, "landscape": "Smoke Land"}))
        again = json_of(await session.call_tool("agent_formation", {"settle": "Tor"}))
        checks.check(len(several["formations"]) == 2 and again["faces"] == stands["faces"],
                     f"agent_formation fills a land and settles one (got {json.dumps([several, again])[:400]})")
        cave = json_of(await session.call_tool("agent_cave", {"size": 20, "chambers": 2, "tunnel": 1.5}))
        checks.check(len(cave.get("mouths", [])) == 1, f"agent_cave digs (got {json.dumps(cave)[:300]})")
        _ = json_of(await session.call_tool("execute_blender_code", {"code": (
            "import bpy\nfrom agent import landscape\nlandscape.remove('Smoke Land')\nlandscape.remove('Smoke Land X1 Y0')\n"
            "bpy.data.objects.remove(bpy.data.objects['Obelisk'])\n"
            "rocks = [o for o in bpy.data.objects if 'agent_rooted_in' in o]\n"
            "bpy.data.batch_remove([*rocks, *(plant for o in rocks for plant in o.children_recursive)])\n"
            "for o in [o for o in bpy.data.objects if o.name.startswith('Cave')]:\n    bpy.data.objects.remove(o)\n"
            "result = {}")}))
        kinds = json_of(await session.call_tool("agent_create", {}))
        checks.check("floors" in kinds.get("BUILDING", {}).get("settings", {}), "agent_create lists what it makes")
        rock = json_of(await session.call_tool("agent_create", {
            "kind": "ROCK", "settings": {"seed": 4}, "at": [9, 0, 0], "name": "Smoke Rock"}))
        rock = json_of(await session.call_tool("agent_create", {
            "object_name": rock.get("object"), "settings": {"kind": "CLIFF"}}))
        checks.check(rock.get("object") == "Smoke Rock" and rock.get("settings", {}).get("kind") == "CLIFF"
                     and rock.get("settings", {}).get("seed") == 4,
                     f"agent_create makes a rock and changes it (got {json.dumps(rock)[:300]})")
        _ = json_of(await session.call_tool("execute_blender_code", {"code": (
            "import bpy\nbpy.data.objects.remove(bpy.data.objects['Smoke Rock'])\nresult = {}")}))
        styles = [style.get("name") for style in json_of(await session.call_tool("agent_styles", {})).get("styles", [])]
        checks.check("NORDIC" in styles, f"agent_styles lists the ready-made ones (got {styles})")
        own = json_of(await session.call_tool("agent_styles", {
            "name": "Smoke Town", "style": {"based_on": "NORDIC", "colours": {"wall": "#202020"}}, "where": "FILE"}))
        checks.check(own.get("name") == "Smoke Town" and own.get("where") == "FILE",
                     f"agent_styles keeps one written out (got {json.dumps(own)[:300]})")
        _ = json_of(await session.call_tool("execute_blender_code", {"code": (
            "from agent import themes\nthemes.remove('Smoke Town')\nresult = {}")}))
        _ = json_of(await session.call_tool("agent_create", {"kind": "TOWN", "name": "Smoke Town", "at": [900, 0, 0], "settings": {
            "districts": "VILLAGE", "length": 170, "depth": 130, "variety": 2, "style": "COTTAGE", "floors_most": 2,
            "tree": "NONE", "lamps": False}}))
        parts = json_of(await session.call_tool("agent_town_district", {})).get("districts", [])
        homes = next((each["name"] for each in parts if each["kind"] == "HOMES"), "Homes")
        parts = json_of(await session.call_tool("agent_town_district", {"district": homes, "kind": "MARKET"}))
        made: dict[str, Any] = parts.get("made") or {}
        checks.check(made.get("kind") == "MARKET" and len(parts.get("districts", [])) > 1,
                     f"agent_town_district lists a town's parts and makes one anew (got {json.dumps(parts)[:300]})")
        _ = json_of(await session.call_tool("execute_blender_code", {"code": (
            "import bpy\nfrom agent import create\n"
            "bpy.data.batch_remove(create.pieces_of(bpy.data.objects['Smoke Town']))\nresult = {}")}))
        _ = json_of(await session.call_tool("execute_blender_code", {"code": (
            "import bmesh\nimport bpy\nbm = bmesh.new()\nbmesh.ops.create_icosphere(bm, subdivisions=3, radius=0.5)\n"
            "bm.faces.ensure_lookup_table()\nbmesh.ops.delete(bm, geom=[bm.faces[0]], context='FACES_ONLY')\n"
            "mesh = bpy.data.meshes.new('Holed Ball')\nbm.to_mesh(mesh)\nbm.free()\n"
            "ball = bpy.data.objects.new('Holed Ball', mesh)\nball.location = (0, 6, 0.5)\n"
            "bpy.context.scene.collection.objects.link(ball)\nresult = {}")}))
        faults = json_of(await session.call_tool("agent_checkup", {"objects": ["Holed Ball"]}))
        mended = json_of(await session.call_tool("agent_checkup", {"objects": ["Holed Ball"], "fix": ["HOLES"]}))
        checks.check([item["code"] for item in faults.get("findings", []) if item["code"] == "HOLES"] == ["HOLES"]
                     and "HOLES" not in [item["code"] for item in mended.get("findings", [])],
                     f"agent_checkup finds a hole and closes it (got {json.dumps(faults)[:300]}, {json.dumps(mended)[:300]})")
        there = {"folder": str(Path(labels) / "unreal"), "name": "Smoke"}
        first = json_of(await session.call_tool("agent_sync", there))
        again = json_of(await session.call_tool("agent_sync", {}))
        held = json_of(await session.call_tool("agent_sync", {"action": "STATUS"}))
        checks.check(first.get("failed") == {} and first["written"] and not again["written"]
                     and Path(first["script"]).is_file() and held["holds"]["models"] == len(first["sent"]["models"]) > 0,
                     f"agent_sync sends the scene for Unreal, then nothing (got {json.dumps([first, again, held])[:900]})")
        game = Path(labels) / "game"
        game.mkdir()
        _ = (game / "project.godot").write_text("config_version=5\n")
        first = json_of(await session.call_tool("agent_sync", {"engine": "GODOT", "folder": str(game), "name": "Smoke"}))
        held = json_of(await session.call_tool("agent_sync", {"action": "STATUS"}))
        checks.check(first.get("failed") == {} and first["written"] and "Smoke.blenderlevel" in first["next"]
                     and (Path(first["folder"]) / "Smoke.blenderlevel").is_file() and held["engine"] == "GODOT",
                     f"agent_sync sends the scene to a Godot project (got {json.dumps([first, held])[:900]})")
        looks = json_of(await session.call_tool("agent_material", {}))
        stone = json_of(await session.call_tool("agent_material", {
            "kind": "MOSSY_STONE", "settings": {"cracks": 0.2}, "objects": ["Holed Ball"]}))
        wet = json_of(await session.call_tool("agent_material", {
            "material": stone.get("material"), "settings": {"wet": 0.5}}))
        checks.check("WORN_PAINT" in looks.get("ready", {}) and stone.get("objects") == ["Holed Ball"]
                     and wet.get("settings", {}).get("wet") == 0.5 and wet["settings"]["cracks"] == 0.2,
                     f"agent_material makes a mossy stone and wets it (got {json.dumps(wet)[:300]})")
        _ = json_of(await session.call_tool("execute_blender_code", {"code": (
            "import bpy\nbpy.data.objects.remove(bpy.data.objects['Holed Ball'])\nresult = {}")}))
        moods = json_of(await session.call_tool("agent_light", {}))
        checks.check("HORROR" in moods.get("moods", {}) and moods.get("current") is None,
                     f"agent_light lists the moods (got {json.dumps(moods)[:200]})")
        sheet = await session.call_tool("agent_shots", {"subject": "Cube", "count": 2})
        found = described(sheet)
        checks.check(any(isinstance(c, ImageContent) for c in sheet.content) and len(found.get("shots", [])) == 2,
                     f"agent_shots shows two angles of the cube (got {text_of(sheet)[:300]})")
        taken = json_of(await session.call_tool("agent_take_shot", {"shot": 1}))
        lit = await session.call_tool("agent_light", {"mood": "PRODUCT", "subject": "Cube"})
        done = described(lit)
        checks.check(bool(taken.get("camera")) and done.get("mood") == "PRODUCT"
                     and any(isinstance(c, ImageContent) for c in lit.content),
                     f"agent_light lights the shot that was taken (got {text_of(lit)[:300]})")
        judged = await session.call_tool("agent_composition", {"subject": "Cube"})
        view = described(judged)
        checks.check(any(isinstance(c, ImageContent) for c in judged.content) and view.get("subject") == "Cube"
                     and view.get("score", 0) > 50,
                     f"agent_composition judges the shot that was taken (got {text_of(judged)[:300]})")
        way = json_of(await session.call_tool("agent_walk", {"path": [[-60, -9, 0], [60, -9, 0]], "watch": "Cube"}))
        checks.check(way.get("length") == 120.0 and way["landmarks"][0]["object"] == "Cube",
                     f"agent_walk goes past the cube (got {json.dumps(way)[:300]})")
        cleared = json_of(await session.call_tool("agent_light", {"mood": "NONE"}))
        kinds = json_of(await session.call_tool("agent_weather", {}))
        rain = await session.call_tool("agent_weather", {"kind": "RAIN", "strength": 0.5, "settings": {"puddles": 1.0}})
        poured = described(rain)
        gale = json_of(await session.call_tool("agent_weather", {"wind": 20.0, "frame": 10, "picture": False}))
        dry = json_of(await session.call_tool("agent_weather", {"kind": "NONE"}))
        checks.check("STORM" in kinds.get("kinds", {}) and poured.get("settings", {}).get("puddles") == 1.0
                     and any(isinstance(c, ImageContent) for c in rain.content) and gale.get("frame") == 10
                     and dry.get("cleared") is True,
                     f"agent_weather rains, blows and goes away (got {text_of(rain)[:300]}, {json.dumps(gale)[:200]})")
        _ = json_of(await session.call_tool("execute_blender_code", {"code": (
            "import bpy\nbpy.ops.mesh.primitive_cube_add(size=1, location=(40, 0, 1))\nbox = bpy.context.object\n"
            "box.name = 'Smoke Crate'\nbox.data.materials.append(bpy.data.materials.new('Oak'))\nresult = {}")}))
        ways = json_of(await session.call_tool("agent_break", {}))
        crate = await session.call_tool("agent_break", {"objects": ["Smoke Crate"], "way": "BLAST", "pieces": 20,
                                                        "strength": 2.0, "seconds": 0.5})
        broke = described(crate)
        checks.check("RAM" in ways.get("ways", {}) and broke.get("kinds") == {"WOOD": broke.get("pieces")}
                     and broke.get("loose", 0) > 0 and any(isinstance(c, ImageContent) for c in crate.content),
                     f"agent_break blows up a crate and shows it (got {text_of(crate)[:300]})")
        with tempfile.TemporaryDirectory() as folder:
            sent = json_of(await session.call_tool("agent_break_export", {
                "broken": broke.get("broken", ""), "out_dir": folder, "target": "GODOT", "pictures": 256}))
            checks.check(sent.get("frames") == 13 and Path(folder, str(sent.get("facts"))).is_file(),
                         f"agent_break_export writes it for Godot (got {json.dumps(sent)[:300]})")
        whole = json_of(await session.call_tool("agent_break", {"objects": ["Smoke Crate"], "way": "MEND"}))
        checks.check(whole.get("restored") == ["Smoke Crate"], f"agent_break mends it (got {json.dumps(whole)[:200]})")
        _ = json_of(await session.call_tool("execute_blender_code", {"code": (
            "import bpy\nfrom agent import create\nfor k in (0, 1):\n"
            "    made = bpy.data.objects[create.make('CHARACTER', {'style': 'BASE'}, at=(60 + 2 * k, 0, 0))['object']]\n"
            "    rig = made if made.type == 'ARMATURE' else made.find_armature() or made.parent\n"
            "    rig.name = ('Smoke Anna', 'Smoke Ben')[k]\nresult = {}")}))
        folk = json_of(await session.call_tool("agent_people", {}))
        walk = await session.call_tool("agent_people", {"person": "Smoke Anna", "steps": [
            {"do": "GO", "at": [60, -3, 0]}, {"do": "PICK_UP", "target": "Smoke Ben"}]})
        checks.check({"Smoke Anna", "Smoke Ben"} <= {one.get("person") for one in folk.get("people", [])} and "SIT" in folk.get("steps", {}),
                     f"agent_people lists who is there and what they can do (got {json.dumps(folk)[:300]})")
        checks.check(walk.isError is True and "is a person" in text_of(walk), f"agent_people says what is wrong (got {text_of(walk)[:300]})")
        walk = await session.call_tool("agent_people", {"person": "Smoke Anna", "steps": [
            {"do": "GO", "at": [60, -3, 0]}, {"do": "WAVE", "target": "Smoke Ben"}]})
        went = described(walk)
        checks.check([step.get("do") for step in went.get("steps", [])] == ["GO", "WAVE"] and went.get("problems") == 0
                     and any(isinstance(c, ImageContent) for c in walk.content),
                     f"agent_people has somebody walk and wave, and shows it (got {text_of(walk)[:300]})")
        voices = json_of(await session.call_tool("agent_talk", {}))
        talk = json_of(await session.call_tool("agent_talk", {"picture": False, "lines": [
            {"person": "Smoke Anna", "text": "Good morning, Ben!"}, {"person": "Smoke Ben", "text": "Hello."}]}))
        spoken = talk.get("lines", [{}, {}])
        checks.check(len(voices.get("voices", [])) > 20 and spoken[1].get("to") == "Smoke Anna"
                     and spoken[0]["frames"][1] <= spoken[1]["frames"][0],
                     f"agent_talk has two people talk (got {json.dumps(talk)[:300]})")
        gone = json_of(await session.call_tool("agent_people", {"person": "Smoke Anna", "steps": []}))
        checks.check(gone.get("steps") == [], f"agent_people takes it away again (got {json.dumps(gone)[:200]})")
        said = json_of(await session.call_tool("agent_play", {"do": "MARK", "objects": ["Smoke Crate"], "does": "BREAKS"}))
        game = json_of(await session.call_tool("agent_play", {}))
        _ = json_of(await session.call_tool("agent_play", {"do": "MARK", "objects": ["Smoke Crate"], "does": "AUTO"}))
        checks.check(said.get("objects") == ["Smoke Crate"] and game.get("marked") == {"Smoke Crate": "BREAKS"}
                     and game.get("stage") == "NONE" and "WALK" in game.get("acts", {}),
                     f"agent_play marks what breaks and says what one can do (got {json.dumps(game)[:300]})")
        _ = json_of(await session.call_tool("execute_blender_code", {"code": (
            "import bpy\nfrom agent import building\nbuilding.floor_plan([(20, 0), (29, 0), (29, 7), (20, 7)], rooms=3, "
            "name='Smoke Plan')\nresult = {}")}))
        rooms = json_of(await session.call_tool("agent_furnish", {"plan": "Smoke Plan"}))
        checks.check(cleared.get("cleared") is True and len(rooms.get("rooms", [])) == 3 and bool(rooms.get("things")),
                     f"agent_furnish furnishes a floor plan (got {json.dumps(rooms)[:300]})")
        _ = json_of(await session.call_tool("execute_blender_code", {"code": (
            f"import bpy\nmade = bpy.data.collections[{rooms.get('collection')!r}]\n"
            "bpy.data.batch_remove([*made.all_objects, made, bpy.data.objects['Smoke Plan'], "
            f"bpy.data.objects[{taken.get('camera')!r}]])\nresult = {{}}")}))
        plan = await session.call_tool("agent_scene_map", {"size": 400})
        where = described(plan)
        cube = result_of({"result": next((item for item in where.get("items", []) if item["name"] == "Cube"), None)})
        checks.check(any(isinstance(c, ImageContent) for c in plan.content) and cube.get("size") == [2.0, 2.0, 2.0]
                     and bool(where.get("floors")), f"agent_scene_map shows and lists the cube (got {text_of(plan)[:300]})")
        beside = json_of(await session.call_tool("agent_find_space", {"size": [1, 1, 1], "near": "Cube"}))
        checks.check(bool(beside.get("spots")) and beside["spots"][0]["at"][:2] != [0.0, 0.0],
                     f"agent_find_space finds a place beside the cube (got {json.dumps(beside)[:300]})")
        _ = await session.call_tool("execute_blender_code", {"code": (
            "# A post\nimport bpy\nheight = 2.0\nbpy.ops.mesh.primitive_cylinder_add(radius=0.1, depth=height, "
            "location=(0, 0, height / 2))\nbpy.context.object.name = 'Post'\nbpy.data.objects.remove(bpy.context.object)")})
        ran = json_of(await session.call_tool("agent_recipes", {"steps": True}))["steps"]
        checks.check(bool(ran) and ran[-1]["title"] == "A post", f"agent_recipes lists what was run (got {str(ran)[-300:]})")
        kept = json_of(await session.call_tool("agent_recipe_save", {
            "name": "Smoke Post", "about": "A post", "steps": [ran[-1]["step"]], "settings": {"height": {"low": 1, "high": 4}},
            "edits": [["\nbpy.data.objects.remove(bpy.context.object)", ""]]}))
        checks.check(kept.get("warnings") == [] and kept.get("makes", {}).get("objects") == 1,
                     f"agent_recipe_save tries it and keeps it (got {str(kept)[:400]})")
        post = json_of(await session.call_tool("agent_recipe_make", {"name": "Smoke Post", "settings": {"height": 3}, "at": [4, 4, 0]}))
        lower = json_of(await session.call_tool("agent_recipe_make", {"object": "Post", "settings": {"height": 1.5}}))
        checks.check(post.get("size", [0, 0, 0])[2] == 3.0 and lower.get("size", [0, 0, 0])[2] == 1.5,
                     f"agent_recipe_make makes and changes it (got {str(post)[:200]} {str(lower)[:200]})")
        dog = json_of(await session.call_tool("agent_animal", {"kind": "DOG", "gait": "TROT", "at": [0, 9, 0]}))
        run = json_of(await session.call_tool("agent_animal", {"name": dog.get("mesh"), "gait": "GALLOP"}))
        checks.check(dog.get("unreached_vertices") == 0 and run.get("armature") == dog.get("armature")
                     and run.get("speed", 0) > dog.get("speed", 0) > 1,
                     f"agent_animal makes a dog that trots, then gallops (got {json.dumps([dog, run])[:400]})")
        strip = await session.call_tool("agent_film_strip", {"objects": [str(dog.get("mesh"))], "frames": 6, "size": 128})
        seen = json.loads(text_of(strip) or "{}")
        checks.check(any(isinstance(c, ImageContent) for c in strip.content) and seen.get("ok") is True
                     and len(seen.get("frames", [])) == 6 and seen.get("in_place") is True,
                     f"agent_film_strip draws and measures the gallop (got {json.dumps(seen)[:400]})")
        _ = json_of(await session.call_tool("execute_blender_code", {"code": (
            "import bpy\nfor o in [o for o in bpy.data.objects if o.name.startswith('Dog')]:\n"
            "    bpy.data.objects.remove(o)\nresult = {}")}))
        _ = json_of(await session.call_tool("execute_blender_code", {"code": (
            "import bpy\nnotes = bpy.context.scene.annotation = bpy.data.annotations.new('Smoke')\n"
            "layer = notes.layers.new('Note')\nlayer.color = (1, 0, 0)\n"
            "stroke = layer.frames.new(bpy.context.scene.frame_current).strokes.new()\n"
            "stroke.display_mode = '3DSPACE'\ncorners = [(-.8, -.8), (.8, -.8), (.8, .8), (-.8, .8), (-.8, -.8)]\n"
            "stroke.points.add(41)\nfor k, point in enumerate(stroke.points):\n"
            "    a, b = corners[min(k // 10, 3)], corners[min(k // 10, 3) + 1]\n    t = k / 10 - min(k // 10, 3)\n"
            "    point.co = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, 1)\nresult = {}")}))
        pointed = await session.call_tool("agent_pointed_at", {"size": 400})
        notes = described(pointed)
        checks.check(any(isinstance(c, ImageContent) for c in pointed.content)
                     and [note["kind"] for note in notes.get("notes", [])] == ["CIRCLE"]
                     and notes["notes"][0]["on"][0]["object"] == "Cube",
                     f"agent_pointed_at shows the ring drawn on the cube (got {text_of(pointed)[:300]})")
        _ = json_of(await session.call_tool("execute_blender_code", {"code": (
            "import bpy\nfrom agent import pointing\nresult = {'cleared': pointing.clear_notes()}")}))
        rendered = await session.call_tool("agent_render", {
            "objects": ["Cube"], "views": ["front"], "size": 48, "quality": "PREVIEW", "engine": "CYCLES",
            "device": "CPU", "samples": 2})
        render_images = [c for c in rendered.content if isinstance(c, ImageContent)]
        render_size = struct.unpack(">II", base64.b64decode(render_images[0].data)[16:24]) if render_images else None
        checks.check(not rendered.isError and render_size == (48, 48) and json.loads(text_of(rendered)).get("device") == "CPU",
                     f"agent_render draws the cube in Cycles (got {render_size}, {text_of(rendered)[:300]})")
        await check_hand(session, checks)
        checks.check(all(answer.structuredContent is None for answer in (snap, pointed, rendered)),
                     "answers with a picture carry no structured result, for which Codex would drop the picture")
        placed = json_of(await session.call_tool("agent_contact", {"objects": ["RunPlane"]}))
        checks.check(placed.get("floating", [{}])[0].get("objects") == ["RunPlane"],
                     f"agent_contact finds the plane floating (got {json.dumps(placed)[:300]})")
        memory = json_of(await session.call_tool("agent_memory", {}))
        checks.check(memory.get("meshes_mb") is not None and "advice" in memory,
                     f"agent_memory reports (got {json.dumps(memory)[:300]})")
        _ = json_of(await session.call_tool("execute_blender_code", {"code": (
            "import bpy\nbpy.data.objects.remove(bpy.data.objects['RunPlane'])\nresult = {}")}))

        _ = json_of(await session.call_tool("execute_blender_code", {"code": (
            "import bpy\nbpy.ops.mesh.primitive_plane_add()\nface = bpy.context.active_object\n"
            "face.name = 'QaFace'\nface.shape_key_add(name='Basis')\n"
            "for name in ('Smile', 'Blink'):\n    face.shape_key_add(name=name).data[0].co.z = 0.5\n"
            "result = {}")}))
        qa = await session.call_tool("agent_qa_sheet", {"kind": "expressions", "objects": ["QaFace"], "size": 64})
        qa_images = [c for c in qa.content if isinstance(c, ImageContent)]
        qa_texts = [json.loads(c.text) for c in qa.content if isinstance(c, TextContent) and c.text.startswith("{")]
        checks.check(not qa.isError and len(qa_images) == 1 and bool(qa_texts)
                     and qa_texts[0].get("panels") == ["Smile", "Blink"],
                     f"agent_qa_sheet gives the expression sheet and its panels (got {text_of(qa)[:200]})")
        _ = json_of(await session.call_tool("execute_blender_code", {
            "code": "import bpy\nbpy.data.objects.remove(bpy.data.objects['QaFace'])\nresult = {}"}))

        made = json_of(await session.call_tool("execute_blender_code", {"code": (
            "import agent, numpy, os, tempfile\n"
            "mask = agent.reference.silhouette(['Cube'], 'front', origin='TOP', size=128)\n"
            "sheet = numpy.ones((148, 148, 4), dtype=numpy.float32)\n"
            "sheet[10:138, 10:138][mask] = (0.1, 0.1, 0.1, 1.0)\n"
            "path = os.path.join(tempfile.mkdtemp(prefix='agent_smoke_'), 'turnaround.png')\n"
            "result = {'path': str(agent.image.write(path, sheet, origin='TOP'))}")}))
        sheet_path = str(result_of(made).get("path"))
        checks.check(sheet_path.endswith("turnaround.png"), f"a turnaround sheet of the cube is written (got {made})")
        matched = await session.call_tool("agent_reference_match", {
            "objects": ["Cube"], "reference_path": sheet_path, "views": ["front"]})
        match_images = [c for c in matched.content if isinstance(c, ImageContent)]
        match_texts = [json.loads(c.text) for c in matched.content
                       if isinstance(c, TextContent) and c.text.startswith("{")]
        checks.check(not matched.isError and len(match_images) == 1 and bool(match_texts)
                     and match_texts[0].get("mean_iou", 0) >= 0.97 and "front" in match_texts[0].get("views", {}),
                     f"agent_reference_match matches the cube to its own silhouette (got {text_of(matched)[:200]})")
        misnamed = await session.call_tool("agent_reference_match", {
            "objects": ["Cube"], "reference_path": sheet_path, "views": ["frnt"]})
        checks.check(misnamed.isError and "front" in text_of(misnamed),
                     f"an unknown view is an error naming 'front' (got {text_of(misnamed)[:200]})")
        _ = json_of(await session.call_tool("execute_blender_code", {"code": (
            f"import shutil, os\nshutil.rmtree(os.path.dirname({sheet_path!r}))\nresult = {{}}")}))

        toon = await session.call_tool("agent_toon_snapshot", {"objects": ["Cube"], "views": ["front"], "size": 64,
                                                               "light": [1.0, -1.0, 1.0]})
        toon_images = [c for c in toon.content if isinstance(c, ImageContent)]
        checks.check(not toon.isError and len(toon_images) == 1 and len(base64.b64decode(toon_images[0].data)) > 100,
                     f"agent_toon_snapshot draws the cube (got {text_of(toon)[:200]})")
        orbit = await session.call_tool("agent_snapshot", {"objects": ["Cube"], "views": ["TURNTABLE_6"],
                                                           "modes": ["SILHOUETTE"], "size": 32})
        orbit_images = [c for c in orbit.content if isinstance(c, ImageContent)]
        orbit_size = struct.unpack(">II", base64.b64decode(orbit_images[0].data)[16:24]) if orbit_images else None
        checks.check(not orbit.isError and orbit_size == (192, 32),
                     f"agent_snapshot takes a turntable preset and SILHOUETTE (got {orbit_size}, {text_of(orbit)[:200]})")
        _ = json_of(await session.call_tool("execute_blender_code", {"code": (
            "import agent, bpy\nsource = bpy.data.objects['Cube']\n"
            "stamp = source.copy()\nstamp.data = source.data.copy()\nstamp.name = 'SmokeParts'\n"
            "bpy.context.scene.collection.objects.link(stamp)\n"
            "_ = agent.parts.assign(stamp, ['top' if p.normal.z > 0.5 else 'sides' for p in stamp.data.polygons])\n"
            "result = {}")}))
        diagnostic = await session.call_tool("agent_diagnostic_sheet", {
            "objects": ["SmokeParts"], "views": ["front", "az45el30"], "passes": ["CLAY", "PARTS"], "size": 64,
            "matcap": "METAL"})
        sheet_images = [c for c in diagnostic.content if isinstance(c, ImageContent)]
        sheet_size = struct.unpack(">II", base64.b64decode(sheet_images[0].data)[16:24]) if sheet_images else None
        sheet_notes = [json.loads(c.text) for c in diagnostic.content
                       if isinstance(c, TextContent) and c.text.startswith("{")]
        legend = cast("dict[str, str]", sheet_notes[0].get("legend", {})) if sheet_notes else {}
        checks.check(not diagnostic.isError and sheet_size == (128, 148) and sorted(legend.values()) == ["sides", "top"],
                     "agent_diagnostic_sheet draws the stamped cube with its part legend "
                     + f"(got {sheet_size}, {text_of(diagnostic)[:300]})")
        _ = json_of(await session.call_tool("execute_blender_code", {"code": (
            "import bpy\nstamp = bpy.data.objects['SmokeParts']\nmesh = stamp.data\n"
            "bpy.data.objects.remove(stamp)\nbpy.data.meshes.remove(mesh)\nresult = {}")}))
        made_guide = json_of(await session.call_tool("execute_blender_code", {"code": (
            "import agent, os, tempfile\n"
            "path = os.path.join(tempfile.mkdtemp(prefix='agent_smoke_'), 'guide.json')\n"
            "rules = agent.style.ClassRules(triangles=(1, 100))\n"
            "agent.style.save(agent.style.Guide(name='smoke', palette=((0.8, 0.8, 0.8),), classes={'prop': rules}), path)\n"
            "result = {'path': path}")}))
        guide_path = str(result_of(made_guide).get("path"))
        styled = json_of(await session.call_tool("agent_style_check", {
            "objects": ["Cube"], "guide_path": guide_path, "asset_class": "prop"}))
        style_checks = cast("list[dict[str, Any]]", styled.get("checks", []))
        nothing: dict[str, Any] = {}
        triangles = next((c for c in style_checks if c.get("name") == "triangles"), nothing)
        checks.check(triangles.get("value") == 12 and triangles.get("passed") is True and "passed" in styled,
                     f"agent_style_check counts the cube's 12 triangles (got {json.dumps(styled)[:300]})")
        wrong_class = await session.call_tool("agent_style_check", {
            "objects": ["Cube"], "guide_path": guide_path, "asset_class": "hero"})
        checks.check(wrong_class.isError and "prop" in text_of(wrong_class),
                     f"an unknown asset class is an error naming the guide's classes (got {text_of(wrong_class)[:200]})")
        _ = json_of(await session.call_tool("execute_blender_code", {"code": (
            f"import shutil, os\nshutil.rmtree(os.path.dirname({guide_path!r}))\nresult = {{}}")}))

        made_library = json_of(await session.call_tool("execute_blender_code", {"code": (
            "import agent, os, tempfile, bpy\n"
            "root = os.path.join(tempfile.mkdtemp(prefix='agent_smoke_'), 'lib')\n"
            "shelf = agent.library.Library(root)\n"
            "shelf.add([bpy.data.objects['Cube']], name='SmokeCrate', kind='prop', tags=['crate'],\n"
            "          description='a wooden crate', catalog='props/smoke')\n"
            "result = {'root': root}")}))
        library_root = str(result_of(made_library).get("root"))
        searched = json_of(await session.call_tool("agent_library_search", {
            "root": library_root, "query": "wooden crate", "kind": "PROP"}))
        hits = cast("list[dict[str, Any]]", searched.get("results", []))
        checks.check(len(hits) == 1 and hits[0].get("name") == "SmokeCrate" and hits[0].get("triangles") == 12
                     and "shape" not in hits[0],
                     f"agent_library_search finds the crate (got {json.dumps(searched)[:300]})")
        bad_kind = await session.call_tool("agent_library_search", {"root": library_root, "kind": 3})
        checks.check(bad_kind.isError and "kind" in text_of(bad_kind),
                     f"a bad kind is an error naming it (got {text_of(bad_kind)[:200]})")
        _ = json_of(await session.call_tool("execute_blender_code", {"code": (
            f"import shutil, os\nshutil.rmtree(os.path.dirname({library_root!r}))\nresult = {{}}")}))

        await check_spend(session, checks, labels)
        await check_encoder(session, checks, labels)
        await check_critique(session, checks, labels)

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
        added = json_of(await session.call_tool("execute_blender_code", {
            "checkpoint": True,
            "code": ("import bpy\nbpy.ops.object.select_all(action='DESELECT')\n"
                     "bpy.ops.mesh.primitive_plane_add()\nresult = {}")}))
        checks.check(added.get("changes", {}).get("added", {}).get("OBJECT") == ["Plane"],
                     f"execute with checkpoint reports the objects it added (got {added.get('changes')})")
        checks.check(added.get("operators_total") == 2, f"execute counts operator calls (got {added})")
        diff = json_of(await session.call_tool("agent_checkpoint", {"action": "diff", "name": "smoke"}))
        checks.check(diff.get("changes", {}).get("added", {}).get("OBJECT") == ["Plane"],
                     f"checkpoint diff lists what changed since a push (got {diff.get('changes')})")

        reference = await session.call_tool("agent_api_reference", {"topic": "health"})
        checks.check("report" in text_of(reference), "toolkit reference for agent.health")

        # Review Focus 1: a bridge that already answers is used; nothing else is started.
        checks.check("agent_bridge" in tools, "tool agent_bridge registered")
        status = json_of(await session.call_tool("agent_bridge", {"action": "status"}))
        checks.check(status.get("connected") is True and status.get("started_by_server") is False,
                     f"autostart_reuses_running_bridge: status of a bridge started by hand (got {status})")
        checks.check(len(bridge_pids(port)) == 1,
                     f"autostart_reuses_running_bridge: one bridge process on the port (got {bridge_pids(port)})")
        refused = await session.call_tool("agent_bridge", {"action": "start"})
        checks.check(refused.isError and "already" in text_of(refused),
                     "agent_bridge start refuses while a bridge answers")


def bridge_pids(port: int) -> list[int]:
    """The processes running an Agent MCP Bridge on ``port`` (by command line)."""
    if WINDOWS:
        command = ["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_Process -Filter \"Name='blender.exe'\" "
                   + f"| Where-Object CommandLine -Match 'agent_bridge.* --port {port:d}( |$)' | ForEach-Object ProcessId"]
    else:
        command = ["pgrep", "-f", f"agent_bridge.* --port {port:d}( |$)"]
    found = subprocess.run(command, capture_output=True, text=True, check=False)
    return [int(pid) for pid in found.stdout.split()]


def kill(pid: int) -> None:
    """End a process outright."""
    os.kill(pid, signal.SIGTERM if WINDOWS else signal.SIGKILL)  # which is outright there


def gone(pid: int, timeout: float) -> bool:
    """Wait up to ``timeout`` seconds for ``pid`` to end (a zombie counts as ended)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not child_process.running(pid):
            return True
        if not WINDOWS:
            state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False)
            if state.stdout.startswith(("Z", "X")):
                return True
        time.sleep(0.2)
    return False


def server_params(port: int, **env: str) -> StdioServerParameters:
    return StdioServerParameters(command=SERVER[0], args=SERVER[1:], env={
        **os.environ, "BLENDER_MCP_PORT": str(port), "BLENDER_PATH": str(BLENDER), **env})


async def run_autostart(port: int, checks: Checks) -> None:
    """No bridge on the port: the first call starts a headless one, which ends with the server."""
    child = None
    async with stdio_client(server_params(port)) as (read, write), ClientSession(read, write) as session:
        _ = await session.initialize()
        first = json_of(await session.call_tool(
            "execute_blender_code", {"code": "import bpy\nresult = {'background': bpy.app.background}"}))
        checks.check(first.get("result") == {"background": True},
                     f"autostart: the call runs in a headless bridge (got {first})")
        checks.check("headless" in str(first.get("notice", "")), "autostart: the first response carries the notice")
        second = json_of(await session.call_tool("execute_blender_code", {"code": "result = {'n': 1}"}))
        checks.check(second.get("result") == {"n": 1} and "notice" not in second,
                     f"autostart: later responses carry no notice (got {second})")
        status = json_of(await session.call_tool("agent_bridge", {"action": "status"}))
        child = status.get("pid")
        checks.check(status.get("started_by_server") is True and isinstance(child, int),
                     f"autostart: status names the server's own bridge (got {status})")
        checks.check(bridge_pids(port) == [child], f"autostart: exactly one bridge (got {bridge_pids(port)})")
        shot = await session.call_tool("get_screenshot_of_window_as_image", {})
        checks.check(shot.isError and "agent_snapshot" in text_of(shot),
                     "headless_screenshot_error: the screenshot tool points to agent_snapshot")
    checks.check(isinstance(child, int) and gone(child, 15.0),
                 "child_exits_with_server: the bridge ends when the MCP session closes")
    checks.check(not token_path(port).exists(), "child_exits_with_server: its token file is removed")


async def run_autostart_kill9(port: int, checks: Checks) -> None:
    """The server killed outright: its bridge still ends (parent-death signal)."""
    child = None
    try:
        async with stdio_client(server_params(port)) as (read, write), ClientSession(read, write) as session:
            _ = await session.initialize()
            _ = await session.call_tool("execute_blender_code", {"code": "result = 1"})
            status = json_of(await session.call_tool("agent_bridge", {"action": "status"}))
            child = status.get("pid")
            kill(int(status["server_pid"]))
            await asyncio.sleep(0.5)
    except Exception as ex:  # noqa: BLE001 (the session breaks when its server dies; that is the point)
        print(f"     (session ended: {type(ex).__name__})")
    checks.check(isinstance(child, int) and gone(child, 15.0),
                 "child_exits_with_server: the bridge ends after kill -9 of the server")


async def run_autostart_off(port: int, checks: Checks) -> None:
    async with stdio_client(server_params(port, BLENDER_AGENT_AUTOSTART="0")) as (read, write), \
            ClientSession(read, write) as session:
        _ = await session.initialize()
        failed = await session.call_tool("execute_blender_code", {"code": "result = 1"})
        message = text_of(failed)
        checks.check(failed.isError and "--command agent_bridge" in message and "_for_cli" in message,
                     f"autostart_off: the error names the ways to start a bridge (got {message[:300]!r})")
    checks.check(bridge_pids(port) == [], "autostart_off: no bridge was started")


JOB_TOOLS = {"agent_job_start", "agent_job_status", "agent_job_result", "agent_job_cancel"}
FINISHED = {"DONE", "FAILED", "CANCELLED", "TIMED_OUT"}


async def job_status(session: ClientSession, job_id: str) -> dict[str, Any]:
    return json_of(await session.call_tool("agent_job_status", {"job_id": job_id}))


async def wait_for_job(session: ClientSession, job_id: str, states: set[str], timeout: float) -> dict[str, Any]:
    """Poll ``job_id`` until its state is one of ``states``; the last status either way."""
    deadline = time.monotonic() + timeout
    status = await job_status(session, job_id)
    while status.get("state") not in states and time.monotonic() < deadline:
        await asyncio.sleep(0.2)
        status = await job_status(session, job_id)
    return status


async def run_jobs(port: int, checks: Checks) -> None:
    """Long jobs in background Blender processes, next to a live (autostarted) bridge."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=WINDOWS) as jobs_dir:
        async with stdio_client(server_params(port, BLENDER_AGENT_JOBS_DIR=jobs_dir)) as (read, write), \
                ClientSession(read, write) as session:
            _ = await session.initialize()
            tools = {tool.name for tool in (await session.list_tools()).tools}
            checks.check(JOB_TOOLS <= tools, f"job tools registered (missing {JOB_TOOLS - tools})")
            _ = await session.call_tool("execute_blender_code", {
                "code": ("import bpy\nbpy.ops.mesh.primitive_cube_add()\n"
                         "bpy.context.active_object.name = 'LiveMade'\nresult = {}")})

            steps = json_of(await session.call_tool("agent_job_start", {"label": "steps", "code": (
                "import time, bpy, agent\nprint('hello from the job')\n"
                "for i in range(5):\n    agent.job.progress(i / 5, f'step {i}')\n    time.sleep(0.3)\n"
                "result = {'answer': 42, 'live': 'LiveMade' in bpy.data.objects}")}))
            job = str(steps.get("job_id"))
            progress: list[float] = []
            status = await job_status(session, job)
            while status.get("state") in {"QUEUED", "RUNNING"}:
                if status.get("state") == "RUNNING" and isinstance(status.get("progress"), (int, float)):
                    progress.append(float(status["progress"]))
                await asyncio.sleep(0.1)
                status = await job_status(session, job)
            checks.check(bool(progress) and all(0.0 <= p <= 1.0 for p in progress),
                         f"job_runs_and_reports_progress: progress while RUNNING (got {progress})")
            checks.check("hello from the job" in "\n".join(status.get("log_tail", [])),
                         f"job status carries the log tail (got {status.get('log_tail')})")
            result = json_of(await session.call_tool("agent_job_result", {"job_id": job}))
            checks.check(result.get("state") == "DONE" and result_of(result).get("answer") == 42,
                         f"job_runs_and_reports_progress: DONE with the result (got {result})")
            checks.check(result_of(result).get("live") is True,
                         "job_from_live_sees_live_state: the job sees an object made live")

            made = json_of(await session.call_tool("agent_job_start", {"code": (
                "import bpy, agent\nmesh = bpy.data.meshes.new('JobMade')\n"
                "mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])\n"
                "obj = bpy.data.objects.new('JobMade', mesh)\nbpy.context.scene.collection.objects.link(obj)\n"
                "result = {'path': agent.job.save([obj])}")}))
            _ = await wait_for_job(session, str(made.get("job_id")), FINISHED, 60.0)
            output = json_of(await session.call_tool("agent_job_result", {"job_id": made.get("job_id")}))
            outputs = output.get("outputs", [])
            checks.check(len(outputs) == 1 and result_of(output).get("path") == outputs[0],
                         f"job_output_round_trip: the job lists its saved output (got {output})")
            if outputs:
                loaded = json_of(await session.call_tool("execute_blender_code", {
                    "code": f"import agent\nresult = {{'names': agent.job.load({outputs[0]!r})}}"}))
                checks.check(result_of(loaded).get("names") == ["JobMade"],
                             f"job_output_round_trip: agent.job.load brings it into the live file (got {loaded})")

            long = json_of(await session.call_tool("agent_job_start", {"code": "import time\ntime.sleep(30)\nresult = {}"}))
            long_id = str(long.get("job_id"))
            _ = await wait_for_job(session, long_id, {"RUNNING"} | FINISHED, 30.0)
            _ = await session.call_tool("agent_job_cancel", {"job_id": long_id})
            cancelled = await wait_for_job(session, long_id, FINISHED, 15.0)
            checks.check(cancelled.get("state") == "CANCELLED", f"job_cancel: the job ends CANCELLED (got {cancelled})")

            slow = json_of(await session.call_tool("agent_job_start", {
                "code": "import time\ntime.sleep(10)\nresult = {}", "timeout": 2}))
            timed = await wait_for_job(session, str(slow.get("job_id")), FINISHED, 20.0)
            checks.check(timed.get("state") == "TIMED_OUT", f"job_timeout: a 10 s job with timeout=2 (got {timed})")

            listing = json_of(await session.call_tool("agent_job_status", {}))
            checks.check(len(listing.get("jobs", [])) == 4, f"job status without an id lists every job (got {listing})")
            checks.check(not any(Path(jobs_dir).glob("*/input.blend")),
                         "a finished job's snapshot of the live file is deleted")


async def run_jobs_queue(port: int, checks: Checks) -> None:
    """Review Focus 6: beyond BLENDER_AGENT_MAX_JOBS, jobs wait in order; no bridge, empty start."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=WINDOWS) as jobs_dir:
        params = server_params(port, BLENDER_AGENT_JOBS_DIR=jobs_dir, BLENDER_AGENT_MAX_JOBS="1",
                               BLENDER_AGENT_AUTOSTART="0")
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            _ = await session.initialize()
            first = json_of(await session.call_tool("agent_job_start", {"code": "import time\ntime.sleep(3)\nresult = {}"}))
            second = json_of(await session.call_tool("agent_job_start", {
                "code": "import bpy\nresult = {'objects': len(bpy.data.objects)}"}))
            first_id, second_id = str(first.get("job_id")), str(second.get("job_id"))
            overlap = False
            a = await job_status(session, first_id)
            while a.get("state") in {"QUEUED", "RUNNING"}:
                # Both states from one listing: read one by one, the first can finish (and the
                # second start) between the two reads, which looked like overlap.
                listed = json_of(await session.call_tool("agent_job_status", {})).get("jobs", [])
                states = {str(job.get("job_id")): job.get("state") for job in listed}
                if states.get(first_id) == "RUNNING" and states.get(second_id) != "QUEUED":
                    overlap = True
                await asyncio.sleep(0.2)
                a = await job_status(session, first_id)
            done = await wait_for_job(session, second_id, FINISHED, 60.0)
            checks.check(not overlap and a.get("state") == "DONE" and done.get("state") == "DONE",
                         f"jobs_queue_beyond_limit: the second job waits for the first (got {a}, {done})")
            result = json_of(await session.call_tool("agent_job_result", {"job_id": second_id}))
            checks.check(result.get("result") == {"objects": 0},
                         f"a job with no bridge to copy from starts from an empty file (got {result})")
    checks.check(bridge_pids(port) == [], "jobs start no bridge")


def fake_blender(folder: Path, script: str) -> str:
    """An executable standing in for Blender: it runs ``script`` (sh) whatever it is passed."""
    path = folder / "fake-blender"
    _ = path.write_text("#!/bin/sh\n" + script, encoding="utf-8")
    path.chmod(0o755)
    return str(path)


def settle(job_id: str, timeout: float = 20.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = jobs.status(job_id)
        if state["state"] not in {"QUEUED", "RUNNING"}:
            return state
        time.sleep(0.02)
    return jobs.status(job_id)


def unit_busy_bridge_is_kept(checks: Checks) -> None:
    """A bridge that is busy (its accept queue full) is neither replaced nor taken for no bridge."""
    port = free_port()
    with tempfile.TemporaryDirectory() as runtime, \
            mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": runtime, "BLENDER_MCP_PORT": str(port),
                                         "BLENDER_PATH": "/nonexistent/blender-agent",
                                         "BLENDER_AGENT_JOBS_DIR": runtime}), \
            socket.socket() as listener:
        listener.bind(("localhost", port))
        listener.listen(1)  # Never accepted, as while the bridge's main thread runs long code. (0 is 128 on macOS.)
        queued: list[socket.socket] = []
        for _ in range(64):
            client = socket.socket()
            client.settimeout(0.3)
            try:
                client.connect(("localhost", port))
            except TimeoutError:
                client.close()
                break
            queued.append(client)
        _ = token_path(port).write_text("x", encoding="ascii")
        sleeper = subprocess.Popen(["sleep", "60"])
        bridge_process._child = bridge_process._Child(proc=sleeper, port=port, blend_file=None)  # pyright: ignore[reportPrivateUsage]
        try:
            try:
                outcome: object = bridge_process.ensure_bridge("localhost", port, timeout=2.0)
            except Exception as ex:  # noqa: BLE001 (the check reports whatever happened)
                outcome = ex
            checks.check(sleeper.poll() is None, f"a busy headless bridge is not stopped and replaced (got {outcome!r})")
            checks.check(isinstance(outcome, dict) and outcome.get("busy") is True,
                         f"ensure_bridge says the bridge is busy (got {outcome!r})")
            try:
                started: object = jobs.start("result = {}", from_live=True)
            except Exception as ex:  # noqa: BLE001
                started = ex
            checks.check("busy" in str(started),
                         f"a job cannot copy the live file of a busy bridge, and says so (got {started!r})")
        finally:
            bridge_process._child = None  # pyright: ignore[reportPrivateUsage]
            sleeper.kill()
            _ = sleeper.wait()
            for client in queued:
                client.close()


def unit_job_result_survives_exit_code(checks: Checks) -> None:
    """A job that printed its result is DONE even when Blender then exits non-zero."""
    with tempfile.TemporaryDirectory() as folder:
        blender = fake_blender(Path(folder), f"echo '{RESULT_PREFIX}{{\"ok\": true}}'\nexit 3\n")
        with mock.patch.dict(os.environ, {"BLENDER_PATH": blender, "BLENDER_AGENT_JOBS_DIR": folder}):
            job = jobs.start("result = {'ok': True}", from_live=False)
            state = settle(job["job_id"])
            result = jobs.result(job["job_id"])
        checks.check(state["state"] == "DONE" and result["result"] == {"ok": True},
                     f"a job with a result is DONE despite exit code 3 (got {result})")


def unit_script_error_lines_are_read(checks: Checks) -> None:
    """``agent.script.main``'s error line (JSON: message, traceback) reads as text, not a dict."""
    line = ERROR_PREFIX + json.dumps({"message": "RuntimeError: no mesh named Body",
                                      "traceback": "Traceback (most recent call last):"})
    with tempfile.TemporaryDirectory() as folder:
        blender = fake_blender(Path(folder), f"echo {shlex.quote(line)}\nexit 1\n")
        with mock.patch.dict(os.environ, {"BLENDER_PATH": blender, "BLENDER_AGENT_JOBS_DIR": folder}):
            try:
                _ = run_blender_cli(str(Path(folder) / "none.blend"), "result = {}")
                cli = "no error"
            except Exception as ex:  # noqa: BLE001 (the check reports whatever was raised)
                cli = f"{type(ex).__name__}: {ex}"
            job = jobs.start("result = {}", from_live=False)
            _ = settle(job["job_id"])
            error = str(jobs.result(job["job_id"]).get("error"))
    checks.check(cli.startswith("RuntimeError: Blender error: RuntimeError: no mesh named Body"),
                 f"run_blender_cli reads a script's error line (got {cli[:200]})")
    checks.check(error.startswith("RuntimeError: no mesh named Body") and "Traceback" in error,
                 f"a job reads a script's error line as text (got {error[:200]})")


def unit_prune_keeps_other_servers_jobs(checks: Checks) -> None:
    """Pruning keeps this server's last 20 jobs to finish (by when they finished, not when they
    started) and never touches a live server's folders."""
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        other = subprocess.Popen(["sleep", "60"])
        dead = subprocess.Popen(["true"])
        _ = dead.wait()
        boot = jobs._boot_id()  # pyright: ignore[reportPrivateUsage]
        day_ago = time.time() - 2 * 86400
        for name, owner, when in (("job_0000000a", other.pid, time.time() - 3600),
                                  ("job_0000000b", dead.pid, day_ago),
                                  ("job_0000000c", dead.pid, time.time() - 60)):
            path = root / name
            path.mkdir()
            for entry in ("owner", "result.json"):
                _ = (path / entry).write_text(f"{owner} {boot}" if entry == "owner" else "{}", encoding="utf-8")
                os.utime(path / entry, (when, when))
            os.utime(path, (when, when))
        # Each job's folder name is logged as it finishes; a job whose code says SLOW sleeps first.
        blender = fake_blender(root, ("code=$(printf '%s\\n' \"$*\" | grep -o \"[^']*/code[.]py\" | head -n 1)\n"
                                      "if grep -q SLOW \"$code\"; then sleep 4; fi\n"
                                      f"echo '{RESULT_PREFIX}{{}}'\n"
                                      f"basename \"$(dirname \"$code\")\" >> {shlex.quote(str(root / 'finished'))}\n"))
        try:
            with mock.patch.dict(os.environ, {"BLENDER_PATH": blender, "BLENDER_AGENT_JOBS_DIR": folder,
                                              "BLENDER_AGENT_MAX_JOBS": "2"}):
                # The first job started is slow: the 20 quick ones run one by one beside it and
                # finish before it, so the first to finish is not the first started.
                started = [jobs.start("result = {}  # SLOW", from_live=False)["job_id"]]
                started += [jobs.start("result = {}", from_live=False)["job_id"] for _ in range(20)]
                deadline = time.monotonic() + 30.0
                while time.monotonic() < deadline:  # a pruned job is no longer listed: it finished
                    states = {entry["job_id"]: entry["state"] for entry in jobs.status()["jobs"]}
                    if all(states.get(job_id) not in {"QUEUED", "RUNNING"} for job_id in started):
                        break
                    time.sleep(0.02)
            remaining = {p.name for p in root.iterdir() if p.name.startswith("job_")}
            finished = (root / "finished").read_text(encoding="utf-8").split()
        finally:
            other.kill()
            _ = other.wait()
        ours = remaining & set(started)
        removed = sorted(set(started) - ours)
        checks.check(len(finished) == 21 and len(ours) == 20 and removed == finished[:1],
                     (f"this server keeps its last 20 jobs to finish ({len(ours)} kept; removed {removed}, the "
                      f"first to finish {finished[:1]}, the first started {started[0]})"))
        checks.check("job_0000000a" in remaining, "a live server's finished job folder is kept")
        checks.check("job_0000000c" in remaining, "an ended server's folder is kept for a day")
        checks.check("job_0000000b" not in remaining, "an ended server's folder is removed after a day")


def unit_exit_stops_queued_jobs(checks: Checks) -> None:
    """At exit, a job still waiting in the queue never starts once the running ones end."""
    with tempfile.TemporaryDirectory() as folder:
        started = Path(folder) / "started"
        blender = fake_blender(Path(folder), f"echo x >> {shlex.quote(str(started))}\nexec sleep 30\n")
        with mock.patch.dict(os.environ, {"BLENDER_PATH": blender, "BLENDER_AGENT_JOBS_DIR": folder,
                                          "BLENDER_AGENT_MAX_JOBS": "1"}):
            first = jobs.start("result = {}", from_live=False)["job_id"]
            waiting = jobs.start("result = {}", from_live=False)["job_id"]
            deadline = time.monotonic() + 5.0
            while not started.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            jobs._stop_all()  # pyright: ignore[reportPrivateUsage]
            ended = settle(first)
            time.sleep(0.3)
            queued = jobs.status(waiting)
        runs = len(started.read_text(encoding="utf-8").split()) if started.exists() else 0
        checks.check(ended["state"] == "CANCELLED" and queued["state"] == "CANCELLED" and runs == 1,
                     f"at exit the queued job is cancelled, never started (first {ended['state']}, "
                     + f"queued {queued['state']}, {runs} started)")
        jobs._stopping = False  # pyright: ignore[reportPrivateUsage]


def unit_relative_jobs_dir(checks: Checks) -> None:
    """A relative BLENDER_AGENT_JOBS_DIR is taken from the server's folder, not each job's."""
    with tempfile.TemporaryDirectory() as folder:
        blender = fake_blender(Path(folder), f"[ -f \"$AGENT_JOB_DIR/code.py\" ] && echo '{RESULT_PREFIX}{{}}'\n")
        here = Path.cwd()
        os.chdir(folder)
        try:
            with mock.patch.dict(os.environ, {"BLENDER_PATH": blender, "BLENDER_AGENT_JOBS_DIR": "jobs"}):
                job = jobs.start("result = {}", from_live=False)
                state = settle(job["job_id"])
            with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": "cache"}):
                _ = os.environ.pop("BLENDER_AGENT_JOBS_DIR", None)
                root = jobs._root()  # pyright: ignore[reportPrivateUsage]
        finally:
            os.chdir(here)
        checks.check(state["state"] == "DONE", f"a job under a relative BLENDER_AGENT_JOBS_DIR runs (got {state})")
        checks.check(root.is_absolute() and "cache" not in root.parts,
                     f"a relative XDG_CACHE_HOME is ignored, as the XDG spec says (got {root})")


def unit_status_answers_while_bridge_starts(checks: Checks) -> None:
    """agent_bridge(status) answers at once while another call waits for a new bridge."""
    port = free_port()
    with tempfile.TemporaryDirectory() as runtime, \
            mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": runtime, "BLENDER_MCP_PORT": str(port)}):
        os.chmod(runtime, 0o700)
        blender = fake_blender(Path(runtime), "exec sleep 30\n")
        with mock.patch.dict(os.environ, {"BLENDER_PATH": blender}):
            outcome: list[object] = []

            def start() -> None:
                try:
                    outcome.append(bridge_process.ensure_bridge("localhost", port, timeout=2.0))
                except Exception as ex:  # noqa: BLE001 (the check reports whatever happened)
                    outcome.append(ex)

            thread = threading.Thread(target=start)
            thread.start()
            time.sleep(0.3)
            began = time.monotonic()
            answer = bridge_process.status()
            waited = time.monotonic() - began
            thread.join()
        checks.check(waited < 0.5 and answer["connected"] is False,
                     f"status answers in {waited:.2f} s while a bridge starts (got {answer})")
        checks.check(len(outcome) == 1 and isinstance(outcome[0], ConnectionError),
                     f"the start still times out as before (got {outcome})")


def unit_failed_spawn_keeps_job_limit(checks: Checks) -> None:
    """A job that cannot start does not let more than BLENDER_AGENT_MAX_JOBS run."""
    with tempfile.TemporaryDirectory() as folder:
        log = Path(folder) / "running"
        blocker = fake_blender(Path(folder), "sleep 0.5\n")
        sleeper = str(Path(folder) / "sleeper")
        _ = Path(sleeper).write_text(f"#!/bin/sh\necho start >> {shlex.quote(str(log))}\nsleep 1\n"
                                     + f"echo end >> {shlex.quote(str(log))}\necho '{RESULT_PREFIX}{{}}'\n",
                                     encoding="utf-8")
        Path(sleeper).chmod(0o755)
        with mock.patch.dict(os.environ, {"BLENDER_AGENT_JOBS_DIR": folder, "BLENDER_AGENT_MAX_JOBS": "1"}):
            ids: list[str] = []
            for path in (blocker, "/nonexistent/blender-agent", sleeper, sleeper):
                os.environ["BLENDER_PATH"] = path
                ids.append(jobs.start("result = {}", from_live=False)["job_id"])
            for job_id in ids:
                _ = settle(job_id)
        depth = most = 0
        for line in log.read_text(encoding="utf-8").split():
            depth += 1 if line == "start" else -1
            most = max(most, depth)
        checks.check(most == 1, f"at most one job runs with BLENDER_AGENT_MAX_JOBS=1 (got {most} at once)")


def unit_tools_call_known_functions(checks: Checks) -> None:
    """Every function of ``agent._mcp`` a tool calls is there, and may be called."""
    import blmcp.tools
    from blmcp.tools_helpers import agent_call

    called: set[str] = set()
    for path in Path(blmcp.tools.__path__[0]).glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "call_agent" \
                    and node.args and isinstance(node.args[0], ast.Constant):
                called.add(str(node.args[0].value))
    bridge_side = Path(__file__).resolve().parents[2] / "scripts" / "modules" / "agent" / "_mcp.py"
    there = {node.name for node in ast.parse(bridge_side.read_text(encoding="utf-8")).body
             if isinstance(node, ast.FunctionDef)}
    allowed = agent_call._FUNCTIONS  # pyright: ignore[reportPrivateUsage]
    checks.check(bool(called) and not called ^ allowed,
                 f"the {len(called)} functions tools call are those allowed (differing: {sorted(called ^ allowed)})")
    checks.check(called <= there, f"agent._mcp has them all (missing: {sorted(called - there)})")


def unit_encoder_plan(checks: Checks) -> None:
    """agent_encoder_scores draws the panels each model reads, and Reward3D's four views."""
    from blmcp.tools import agent_critic

    plan = agent_critic._plan  # pyright: ignore[reportPrivateUsage]
    turntable = ["az0el10", "az90el10", "az180el10", "az270el10"]
    for models, passes, views, lookdev, expected in (
            (["dino"], None, "TURNTABLE_8", False, (["CLAY", "SILHOUETTE"], ["TURNTABLE_8"])),
            (["siglip"], None, ["front"], False, (["CLAY", "SILHOUETTE", "TOON"], ["front"])),
            (["aesthetic"], ["CLAY"], ["front"], True, (["CLAY"], ["front"])),
            (["reward3d"], ["CLAY"], ["front", "az90el10"], True,
             (["CLAY", "TOON"], ["front", "az90el10", "az0el10", "az180el10", "az270el10"])),  # az90el10 once
            (["reward3d", "siglip"], None, "TURNTABLE_6", False,
             (["CLAY", "SILHOUETTE", "TOON"], ["TURNTABLE_6", *turntable])),
            (["taste"], None, ["front"], True, (["CLAY", "SILHOUETTE", "TOON"], ["front"])),  # TOON, as trained
            (["taste"], ["SILHOUETTE"], ["front"], False, (["SILHOUETTE", "TOON", "CLAY"], ["front"]))):  # CLAY too
        found = plan(models, passes, views, lookdev)
        said = f"encoder panels for {models} with {passes}, {views} and lookdev {lookdev}: {expected}"
        checks.check(found == expected, f"{said} (got {found})")


def unit_documentation_search(checks: Checks) -> None:
    """Searches find words whatever their case, and parsed pages are kept between server starts."""
    from blmcp.tools_helpers import rst_doc_search, rst_parse_docs

    def paths_of(query: str) -> list[object]:
        hits = rst_doc_search.search(query, "api", 20, 0)["hits"]
        return [hit["path"] for hit in cast("list[dict[str, object]]", hits)]

    with tempfile.TemporaryDirectory() as folder:
        api = Path(folder, "api")
        api.mkdir()
        _ = Path(api, "bpy.types.Mesh.rst").write_text("Mesh\n====\n\nSmooths a MESH object.\n", encoding="utf-8")
        page = Path(api, "bpy.ops.object.rst")
        _ = page.write_text("Ops\n===\n\nBake to objects, not a mesh_thing.\n", encoding="utf-8")
        parsed: list[str] = []
        parse = rst_parse_docs._rst_to_doctree  # pyright: ignore[reportPrivateUsage]

        def counted(text: str, filename: str = "<input>", *, strict: bool = False) -> object:
            parsed.append(Path(filename).name)
            return parse(text, filename, strict=strict)

        with mock.patch.object(rst_parse_docs, "data_dir", return_value=folder), \
                mock.patch.object(rst_doc_search, "data_dir", return_value=folder), \
                mock.patch.object(rst_parse_docs, "_rst_to_doctree", counted):
            checks.check(paths_of("Mesh") == ["api/bpy.types.Mesh.rst"], "a word is not found inside a longer one")
            checks.check(paths_of("how to bake") == ["api/bpy.ops.object.rst"], "stop words are left out of a query")
            checks.check(paths_of("OBJECT smooths") == ["api/bpy.types.Mesh.rst"], "any case, in any order")
            first = list(parsed)
            # What a new server starts with.
            rst_parse_docs._PARAGRAPH_SECTION_CACHE.clear()  # pyright: ignore[reportPrivateUsage]
            checks.check(paths_of("mesh") == ["api/bpy.types.Mesh.rst"] and parsed == first,
                         f"parsed pages are kept on disk (parsed {parsed})")
            _ = page.write_text("Ops\n===\n\nJoin a mesh.\n", encoding="utf-8")
            os.utime(page, (1.0, 1.0))
            checks.check("api/bpy.ops.object.rst" in paths_of("mesh"), "a changed page is parsed again")
            rst_parse_docs._PAGES.close()  # pyright: ignore[reportPrivateUsage]
            Path(folder, "pages.sqlite").unlink()
            Path(folder, "pages.sqlite").mkdir()  # Cannot be opened.
            rst_parse_docs._PARAGRAPH_SECTION_CACHE.clear()  # pyright: ignore[reportPrivateUsage]
            checks.check(len(paths_of("mesh")) == 2, "searches work without the file")
        rst_parse_docs._PAGES.close()  # pyright: ignore[reportPrivateUsage]


def run_units(checks: Checks) -> None:
    units = [unit_tools_call_known_functions, unit_encoder_plan, unit_documentation_search]
    if WINDOWS:
        print("left out: the checks whose stand-in for Blender is a shell script")
    else:
        units += [unit_busy_bridge_is_kept, unit_job_result_survives_exit_code, unit_prune_keeps_other_servers_jobs,
                  unit_script_error_lines_are_read, unit_exit_stops_queued_jobs, unit_relative_jobs_dir,
                  unit_status_answers_while_bridge_starts, unit_failed_spawn_keeps_job_limit]
    for unit in units:
        print(unit.__name__)
        unit(checks)


def save_empty_blend(path: str) -> None:
    _ = subprocess.run([str(BLENDER), "--background", "--factory-startup", "--python-expr",
                        f"import bpy\nbpy.ops.wm.save_as_mainfile(filepath={path!r})"],
                       capture_output=True, check=True)


async def run_for_cli_without_bridge(port: int, checks: Checks) -> None:
    """The *_for_cli tools need no bridge, so they must not start one."""
    with tempfile.TemporaryDirectory() as folder:
        blend = str(Path(folder) / "cli.blend")
        await asyncio.to_thread(save_empty_blend, blend)
        async with stdio_client(server_params(port)) as (read, write), ClientSession(read, write) as session:
            _ = await session.initialize()
            ran = json_of(await session.call_tool("execute_blender_code_for_cli", {
                "blend_file": blend, "code": "result = {'ok': True}"}))
            checks.check(ran == {"ok": True}, f"for_cli: runs without a bridge (got {ran})")
            checks.check(bridge_pids(port) == [], "for_cli: starts no bridge")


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
    checks.check(WINDOWS or mode == 0o600,
                 f"the session token file is readable by this user only (mode {mode and oct(mode)})")
    code = {"type": "execute", "code": "result = {'ran': True}", "strict_json": True}
    for label, extra in (("no token", {}), ("a wrong token", {"token": "x" * 43})):
        response = raw_request(port, {**code, **extra})
        checks.check(response.get("status") == "error" and "Refused" in str(response.get("message")),
                     f"a request with {label} is refused")
    response = raw_request(port, {**code, "token": path.read_text(encoding="ascii")})
    checks.check(response.get("result") == {"ran": True}, "a request with the session token runs")


def stop_bridge(bridge: subprocess.Popen[bytes]) -> None:
    """Ctrl+C, as a user stops it, so the bridge removes its token; kill it if that fails."""
    if WINDOWS:  # only a console can send it there
        bridge.kill()
        _ = bridge.wait(timeout=10)
        return
    bridge.send_signal(signal.SIGINT)
    try:
        _ = bridge.wait(timeout=10)
    except subprocess.TimeoutExpired:
        bridge.kill()
        _ = bridge.wait(timeout=10)


def main() -> int:
    checks = Checks()
    run_units(checks)
    if sys.argv[1:] == ["--units"]:
        print(f"{len(checks.failures)} failed" if checks.failures else "all passed")
        return 1 if checks.failures else 0
    for path in (BLENDER, Path(SERVER[-1])):
        if not path.exists():
            print(f"missing {path}; run tools/agent/install.sh", file=sys.stderr)
            return 2
    port = free_port()
    print(f"bridge on port {port}")
    # (Windows can hold on to a file for a moment after the program that had it open is gone.)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=WINDOWS) as folder:
        labels = str(Path(folder).resolve())  # a Mac's temporary folder is reached through a link
        bridge = start_bridge(port, labels)
        try:
            asyncio.run(run(port, checks, labels))
            check_token(port, checks)
        finally:
            stop_bridge(bridge)
    checks.check(WINDOWS or not token_path(port).exists(), "the token file is removed when the bridge stops")
    for scenario in (run_autostart, run_autostart_kill9, run_autostart_off, run_for_cli_without_bridge,
                     run_jobs, run_jobs_queue):
        port = free_port()
        print(f"{scenario.__name__} on port {port}")
        try:
            asyncio.run(scenario(port, checks))
        finally:
            for pid in bridge_pids(port):  # Never leave a bridge behind, whatever failed.
                kill(pid)
    if checks.failures:
        print(f"{len(checks.failures)} failed")
        return 1
    print("all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
