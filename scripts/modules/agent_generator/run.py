# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Make one model: ``python -m agent_generator.run <job folder>``, started by ``agent.generate`` in a
process of its own (stdlib only).

It waits for the graphics card (``agent_labels.gpu``: one heavy user at a time), runs the graph in
a ComfyUI of its own, then lets a background Blender turn the GLB into ``model.blend``: placed and
sized, or with ``GAME_READY`` cleaned, retopologised, unwrapped and rebaked by ``agent.ingest``. A
model made before from the same pictures and settings is taken from its job instead of made again.
"""

from __future__ import annotations

__all__ = ("key", "main")

import contextlib
import hashlib
import http.client
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from agent_labels import gpu

from . import comfy, jobs, places, setup, workflow

#: The part of the bar the generation takes, for each way to finish.
_GENERATING = {"RAW": 0.95, "GAME_READY": 0.6}
_STARTING = 0.03
#: Counted up when the graph changes what it makes, so older models are not taken for new ones.
_WORKFLOW = 1
_DAY = 86400.0


def key(folder: Path, options: Mapping[str, Any]) -> str:
    """What a model depends on, as a digest: the same key, the same model."""
    pictures = cast("dict[str, str]", options["pictures"])
    files = {view: hashlib.sha256((folder / name).read_bytes()).hexdigest() for view, name in sorted(pictures.items())}
    parts = [_WORKFLOW, setup.COMFYUI_COMMIT, files, options["cut_out"], options["quality"], options["seed"],
             options["faces"]]
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()


def _earlier(folder: Path, digest: str) -> Path | None:
    """The GLB of another job with this key."""
    for state in jobs.recent():
        made = Path(state["folder"]) / "model.glb"
        if state.get("key") == digest and state["folder"] != str(folder) and state.get("generated") and made.is_file():
            return made
    return None


def _ask_critic_to_let_go() -> None:
    """Ask BlenderAgent's critic, if it runs, to free the graphics memory its models hold."""
    port = os.environ.get("BLENDER_AGENT_CRITIC_PORT") or "9891"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with contextlib.suppress(OSError, ValueError, http.client.HTTPException, AttributeError):
        with opener.open(f"http://127.0.0.1:{port}/health", timeout=2.0) as answer:
            if json.loads(answer.read()).get("service") != "agent-critic":
                return
        opener.open(urllib.request.Request(f"http://127.0.0.1:{port}/unload", data=b"{}", headers={
            "Content-Type": "application/json"}), timeout=30.0).close()


def _timings() -> dict[str, dict[str, float]]:
    try:
        held = json.loads((places.jobs() / "timings.json").read_text(encoding="utf-8"))
        return cast("dict[str, dict[str, float]]", held) if isinstance(held, dict) else {}
    except (OSError, ValueError):
        return {}


def _remember(kind: str, seconds: Mapping[str, float]) -> None:
    """Keep how long each stage took, for the next run's bar and estimate."""
    held = _timings()
    held[kind] = {stage: round(value, 2) for stage, value in seconds.items()}
    new = places.jobs() / f"timings.json.{os.getpid()}"
    _ = new.write_text(json.dumps(held, indent=1), encoding="utf-8")
    _ = new.replace(places.jobs() / "timings.json")


class _Bar:
    """Turns ComfyUI's news of its nodes into one bar, a message, and the seconds left."""

    def __init__(self, worker: jobs.Worker, stages: Mapping[str, str], kind: str, end: float) -> None:
        self._worker, self._stages, self._end = worker, stages, end
        self._shares = _timings().get(kind)
        self._said = {stage: said for stage, said, _share in workflow.STAGES}
        self._order = list(self._said)
        self._now: str = self._order[0]
        self._since: float = time.monotonic()
        self.seconds: dict[str, float] = {}

    def __call__(self, nodes: Mapping[str, tuple[float, bool]]) -> None:
        begun = {self._stages[name] for name in nodes if name in self._stages}
        if not begun:
            return
        stage = max(begun, key=self._order.index)
        if self._order.index(stage) > self._order.index(self._now):
            self.close()
            self._now = stage
        members = [name for name, of in self._stages.items() if of == self._now]
        within = sum(1.0 if done else part for part, done in (nodes.get(name, (0.0, False)) for name in members))
        done = workflow.progress(self._now, within / len(members), self._shares)
        left = round(sum(self._shares.values()) * (1.0 - done)) if self._shares else None
        self._worker.say(self._said[self._now], _STARTING + (self._end - _STARTING) * done, seconds_left=left)

    def close(self) -> None:
        """The stage it is in is over."""
        now = time.monotonic()
        self.seconds[self._now] = self.seconds.get(self._now, 0.0) + now - self._since
        self._since = now


def _generate(worker: jobs.Worker) -> None:
    """Make ``model.glb``."""
    folder, options = worker.folder, worker.options
    pictures = cast("dict[str, str]", options["pictures"])
    graph, stages = workflow.build(pictures, cut_out=options["cut_out"], quality=options["quality"],
                                   seed=options["seed"], faces=options["faces"])
    holder = gpu.holder()
    if holder is not None:
        worker.say(f"Waiting for the graphics card ({holder.get('owner')} is using it)", state="WAITING")
    with gpu.lock("generator", timeout=_DAY):
        worker.say("Starting the generator", 0.0, state="RUNNING")
        _ask_critic_to_let_go()
        work = folder / "work"
        (work / "input").mkdir(parents=True)
        for name in pictures.values():
            _ = shutil.copyfile(folder / name, work / "input" / name)
        kind = f"{options['quality']}/{'views' if len(pictures) > 1 else 'single'}"
        with comfy.ComfyUI(work, folder / "comfyui.log") as server:
            bar = _Bar(worker, stages, kind, _GENERATING[options["finish"]])
            worker.state["device"] = server.device
            outputs = server.run(graph, bar)
            bar.close()
        (saved,) = outputs["saved"]["3d"]
        _ = (work / "output" / saved["subfolder"] / saved["filename"]).replace(folder / "model.glb")
        shutil.rmtree(work)
        _remember(kind, bar.seconds)


def _finish(worker: jobs.Worker) -> None:
    """Have a background Blender make ``model.blend`` of ``model.glb``."""
    from .comfy import _die_with_parent  # pyright: ignore[reportPrivateUsage]

    start = _GENERATING[worker.options["finish"]]
    worker.say("Opening it in Blender", start, seconds_left=None)
    # Unlike a job of the MCP server's, nobody opens this one's stdout: its lines are read here.
    environment = {**os.environ, "AGENT_JOB_ID": worker.state["id"], "AGENT_JOB_DIR": str(worker.folder)}
    environment.pop("PYTHONPATH", None)
    # It runs the agent package beside this one: the two belong together.
    process = subprocess.Popen(
        [worker.options["blender"], "--background", "--factory-startup", "--python-exit-code", "1", "--python-expr",
         "import sys; sys.path.insert(0, sys.argv[-2]); from agent import _generated; _generated.main(sys.argv[-1])",
         "--", str(Path(__file__).resolve().parents[1]), str(worker.folder)],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=environment, text=True,
        errors="replace", preexec_fn=_die_with_parent)  # noqa: PLW1509 (no other threads run)
    prefix, said = "__AGENT_JOB_PROGRESS__ ", ""
    try:
        for line in cast("Any", process.stdout):
            if line.startswith(prefix):
                news = json.loads(line.removeprefix(prefix))
                worker.say(news["message"], start + (1.0 - start) * float(news["fraction"]))
                continue
            print(line, end="", flush=True)
            if "Error" in line and not line.startswith(" "):
                said = line.strip()
        if process.wait() != 0:
            raise RuntimeError(f"Blender could not finish the model: {said or f'it exited with {process.returncode}'} "
                               f"(the raw model is {worker.folder / 'model.glb'})")
    finally:
        if process.poll() is None:
            process.kill()
            _ = process.wait()
    found = json.loads((worker.folder / "finished.json").read_text(encoding="utf-8"))
    worker.say(result=found)
    if found.get("failed_step"):  # there is a model, but not all that was asked of it
        worker.done = f"Done, but not ready for games: it stopped at {found['failed_step']}"


def main(folder: Path) -> int:
    """Do the job in ``folder``; 0 when it is done."""
    worker = jobs.Worker(folder)
    with worker.working():
        try:
            digest = key(folder, worker.options)
            worker.state["key"] = digest
            made = _earlier(folder, digest)
            if made is not None:
                worker.say("Taking the model made before from this picture")
                _ = shutil.copyfile(made, folder / "model.glb")
                worker.state["reused"] = made.parent.name
            else:
                _generate(worker)
            worker.say(generated=True, glb=str(folder / "model.glb"))
            _finish(worker)
        finally:
            shutil.rmtree(folder / "work", ignore_errors=True)
    return 0 if worker.state["state"] == "DONE" else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
