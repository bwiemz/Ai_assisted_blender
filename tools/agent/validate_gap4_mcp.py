# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The fourth gap list's validation through the installed MCP server, driven over stdio by the
official MCP client as an agent drives it. Run with the server's venv after
``tools/agent/install.sh``::

    ~/BlenderAgent/install/mcp_server/.venv/bin/python tools/agent/validate_gap4_mcp.py \\
        <assets_dir> <out_dir> [--characters lyra,kaelen]

The steps:

- ``no_window``: a live tool called with no bridge running (no BlenderAgent window, Gemini's
  first failure). The server starts a headless bridge and says so, the screenshot tools refuse
  and point to ``agent_snapshot``, and the bridge ends with the server.
- ``<name>_job``: each character (``Lyra_raw.glb``, ``Kaelen_raw.glb``) as an ``agent_job_start``
  job on an empty file, running ``validate_gap4.character``: ingest, a WALK cycle, a sheet of the
  range of motion, and a match against ``concept_<name>_front.png`` when it is in the assets
  folder. One job runs at a time (``BLENDER_AGENT_MAX_JOBS=1``: the others queue), as the
  ingest's memory asks. Recorded: the states and progress as polled, the live session's answer
  time while the jobs run, and the job's own steps. A character passes when its job is DONE and
  each of its steps is ok, but for a known limit (Task 83): an ingest stopped at its rig step by
  hair or a cape beside the arms (``KNOWN_REFUSAL``), its walk and poses skipped for want of a rig,
  and a match skipped for want of a concept image. Any other failure is listed in ``problems``.

``assets_dir`` is read, never written: give scratch copies. Results go to
``out_dir/results_mcp.json``; the jobs' sheets and snapshots to ``out_dir/<name>/``, their
folders to ``out_dir/jobs/``. The server gets a free port (never 9876 or 9877). Exit code 0 when
every step passed.
"""

import argparse
import asyncio
import json
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from agent_paths import BLENDER
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp_smoke import SERVER, bridge_pids, free_port, gone, json_of, text_of

TOOLS = Path(__file__).resolve().parent
#: Character name -> the generator's GLB in the assets folder.
CHARACTERS = {"lyra": "Lyra_raw.glb", "kaelen": "Kaelen_raw.glb"}
FINISHED = {"DONE", "FAILED", "CANCELLED", "TIMED_OUT"}
#: Seconds between status polls, and between live calls timed while jobs run.
POLL, LIVE_EVERY = 2.0, 30.0
#: The start and the advice of the rig refusal an ingest may stop at (Task 83's known limit): a
#: character with hair or a cape beside the arms needs the body mesh alone to rig.
KNOWN_REFUSAL = ("RuntimeError: 'rig' failed: ValueError: ", "give markers_from_mesh the body mesh alone")
#: The steps ``validate_gap4.character`` records for a character, as ``<name>_<step>``.
STEPS = ("ingest", "walk", "poses", "match")


def job_code(name: str, source: Path, out: Path, concept: Path | None) -> str:
    """The code a job runs: ``validate_gap4.character`` from this folder, on the worktree's package."""
    return (f"import sys\nsys.path.insert(0, {str(TOOLS)!r})\nimport validate_gap4\n"
            f"result = validate_gap4.character({name!r}, {str(source)!r}, {str(out)!r}, "
            f"concept={str(concept) if concept else None!r})\n")


def job_problems(name: str, steps: object) -> list[str]:
    """
    What keeps a character's job result ``steps`` from passing, empty when nothing does: every
    step must be ok, but an ingest stopped by ``KNOWN_REFUSAL`` (its walk and poses then skipped)
    and a match skipped for want of a concept image.
    """
    if not isinstance(steps, dict):
        return [f"the job returned {type(steps).__name__}, not its steps"]
    found = cast(dict[str, object], steps)
    problems: list[str] = []
    refused = False
    for step in STEPS:
        key = f"{name}_{step}"
        entry = found.get(key)
        if not isinstance(entry, dict):
            problems.append(f"{key}: missing")
            continue
        record = cast(dict[str, object], entry)
        status = record.get("status")
        why = str(record.get("error") or record.get("reason") or "")
        if status == "ok":
            continue
        start, advice = KNOWN_REFUSAL
        if step == "ingest" and status == "failed" and why.startswith(start) and advice in why:
            refused = True
            continue
        if status == "skipped" and ((step in ("walk", "poses") and refused)
                                    or (step == "match" and why == "no concept image")):
            continue
        problems.append(f"{key}: {status}: {why}")
    return problems


async def no_window(session: ClientSession, port: int) -> dict[str, Any]:
    """A live tool with no bridge on ``port``: its first answer, the notice, the screenshot refusal and the bridge."""
    entry: dict[str, Any] = {"bridges_before": len(bridge_pids(port))}
    start = time.perf_counter()
    first = await session.call_tool("get_objects_summary", {})
    entry["first_call_seconds"] = round(time.perf_counter() - start, 3)
    entry["first_call_is_error"] = first.isError
    answer = json_of(first) if not first.isError else {"error": text_of(first)}
    entry["notice"] = answer.get("notice")
    entry["first_call_keys"] = sorted(answer)
    start = time.perf_counter()
    second = await session.call_tool("get_objects_summary", {})
    entry["second_call_seconds"] = round(time.perf_counter() - start, 3)
    entry["second_call_notice"] = (json_of(second) if not second.isError else {}).get("notice")
    shot = await session.call_tool("get_screenshot_of_window_as_image", {})
    entry["screenshot_is_error"] = shot.isError
    entry["screenshot_text"] = text_of(shot)[:400]
    status = json_of(await session.call_tool("agent_bridge", {"action": "status"}))
    entry["bridge"] = {k: status.get(k) for k in ("pid", "started_by_server", "background", "blend_file")}
    entry["passed"] = (not first.isError and "headless" in str(entry["notice"]) and shot.isError
                       and "agent_snapshot" in entry["screenshot_text"] and status.get("started_by_server") is True)
    return entry


async def live_seconds(session: ClientSession) -> float:
    """How long the live session takes to answer a trivial call."""
    start = time.perf_counter()
    _ = await session.call_tool("execute_blender_code", {"code": "result = {'n': 1}"})
    return round(time.perf_counter() - start, 3)


async def run_jobs(session: ClientSession, assets: Path, out: Path, names: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Start a job per character, then poll them all to the end: states, progress, live answer times, results."""
    entries: dict[str, dict[str, Any]] = {}
    for name in names:
        source = assets / CHARACTERS[name]
        concept = assets / f"concept_{name}_front.png"
        started = json_of(await session.call_tool("agent_job_start", {
            "code": job_code(name, source, out, concept if concept.is_file() else None),
            "from_live": False, "label": f"validate {name}", "timeout": 3600.0}))
        entries[name] = {"job_id": started.get("job_id"), "state_at_start": started.get("state"),
                         "started": time.perf_counter(), "timeline": [], "live_call_seconds": []}
    last_live = time.perf_counter()
    waiting = set(names)
    while waiting:
        await asyncio.sleep(POLL)
        for name in sorted(waiting):
            entry = entries[name]
            status = json_of(await session.call_tool("agent_job_status", {"job_id": entry["job_id"]}))
            seen = (status.get("state"), status.get("message"))
            timeline: list[dict[str, Any]] = entry["timeline"]
            if not timeline or (timeline[-1]["state"], timeline[-1]["message"]) != seen:
                timeline.append({"at": round(time.perf_counter() - entry["started"], 1), "state": seen[0],
                                 "progress": status.get("progress"), "message": seen[1]})
                print(f"[validate] {name}: {timeline[-1]}", flush=True)
            if status.get("state") in FINISHED:
                waiting.discard(name)
                entry["seconds"] = round(time.perf_counter() - entry["started"], 1)
                entry["elapsed"] = status.get("elapsed")
        if waiting and time.perf_counter() - last_live >= LIVE_EVERY:
            answer = await live_seconds(session)
            for name in waiting:
                entries[name]["live_call_seconds"].append(answer)
            last_live = time.perf_counter()
    for name, entry in entries.items():
        del entry["started"]
        result = json_of(await session.call_tool("agent_job_result", {"job_id": entry["job_id"]}))
        entry["state"] = result.get("state")
        entry["error"] = result.get("error")
        entry["steps"] = result.get("result")
        entry["problems"] = job_problems(name, entry["steps"])
        entry["passed"] = entry["state"] == "DONE" and not entry["problems"]
    return entries


async def run(assets: Path, out: Path, names: Sequence[str]) -> dict[str, Any]:
    port = free_port()
    jobs_dir = out / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    params = StdioServerParameters(command=str(SERVER), args=[], env={
        **os.environ, "BLENDER_MCP_PORT": str(port), "BLENDER_PATH": str(BLENDER),
        "BLENDER_AGENT_JOBS_DIR": str(jobs_dir), "BLENDER_AGENT_MAX_JOBS": "1"})
    steps: dict[str, Any] = {}
    pid = None
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        _ = await session.initialize()
        steps["no_window"] = await no_window(session, port)
        pid = steps["no_window"]["bridge"]["pid"]
        if names:
            for name, entry in (await run_jobs(session, assets, out, names)).items():
                steps[f"{name}_job"] = entry
    steps["no_window"]["bridge_gone_after_exit"] = isinstance(pid, int) and gone(pid, 15.0)
    steps["no_window"]["passed"] = steps["no_window"]["passed"] and steps["no_window"]["bridge_gone_after_exit"]
    return {"port": port, "server": str(SERVER), "blender": str(BLENDER), "steps": steps}


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="validate_gap4_mcp.py", description=__doc__.split("\n\n")[1] if __doc__ else None)
    _ = parser.add_argument("assets", type=Path, help="the folder holding the GLBs and concept_<name>_front.png")
    _ = parser.add_argument("out_dir", type=Path)
    _ = parser.add_argument("--characters", default=",".join(CHARACTERS),
                        help=f"comma-separated, of {', '.join(CHARACTERS)}; empty for none")
    args = parser.parse_args(list(argv))
    names = [n for n in args.characters.split(",") if n]
    unknown = set(names) - set(CHARACTERS)
    if unknown:
        parser.error(f"unknown characters {sorted(unknown)}; choose from {', '.join(CHARACTERS)}")
    out: Path = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    found = asyncio.run(run(args.assets.resolve(), out, names))
    path = out / "results_mcp.json"
    _ = path.write_text(json.dumps(found, indent=1, default=str))
    print(f"[validate] wrote {path}", flush=True)
    return 0 if all(step.get("passed") for step in found["steps"].values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
