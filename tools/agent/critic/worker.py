# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The critic worker: learned models scoring rendered panels, in a process and venv of its own,
never in Blender's Python or the agent package. It speaks HTTP on 127.0.0.1 only (``client.py``):

- ``GET /health`` -> ``{"service": client.SERVICE, "mode", "loaded", "vram", "pid", "closing"}``;
- ``POST /score {"images": [{"path", "view", "pass"}], "models": [...], "text"?, "bible"?}`` ->
  ``{"scores": {model: {view: value}}, "worst": {model: view}, "advisory": {model: bool}}``;
  each model reads the panels of its passes (``models``); ``advisory`` is true for a model that
  only ever advises, or until the label store's ``calibration`` table has a row for it. A model
  that refuses (it cannot load, as an untrained taste critic, or cannot read an image) or fails
  costs only its own scores: ``"errors": {model: reason}`` says why, beside the others. When no
  model scored, the answer is 400 ``{"error"}`` if every one refused (or the request itself is
  refused: an unknown model, a missing image), 500 if one failed; 503 when the GPU stays taken;
- ``POST /unload`` -> ``{"loaded": []}``;
- ``POST /shutdown`` -> ``{"stopping": true}``.

POSTs must say ``Content-Type: application/json`` and every request must name 127.0.0.1 or
localhost as its host, so a web page can neither post to the worker nor reach it through DNS
rebinding.

Every score holds the GPU (``agent_labels.gpu.lock("critic")``) and waits at most ``GPU_WAIT``
for it. ``RESIDENT`` keeps its models loaded between scores and unloads them after ``--idle``
seconds without one. ``PER_ASSET`` loads one model at a time and drops it, with torch's CUDA
cache, before the next, then exits once it has answered a score that ran (200 or 500; not a
refusal or a GPU timeout), or after ``--idle`` seconds without one; from that answer on,
``/health`` says ``closing``. The mode is ``policy.mode`` of the GPU's memory unless ``--mode`` says.

Weights are local only: the worker sets ``HF_HUB_OFFLINE`` and never downloads (``fetch.py`` does,
once a licence is confirmed).

    worker.py [--port P] [--mode RESIDENT|PER_ASSET] [--idle SECONDS]

Once listening it prints ``AGENT_CRITIC_READY {"port", "pid", "mode"}``. ``launch.py`` starts it
under a RAM cap. Ports 9876 and 9877 (the Blender bridges) and 8558 and 8559 (Zen) are refused.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast, final, override

HERE = Path(__file__).resolve().parent
MODULES = HERE.parents[2] / "scripts" / "modules"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if (MODULES / "agent_labels").is_dir() and str(MODULES) not in sys.path:  # in the source tree
    sys.path.append(str(MODULES))

import client  # beside this file
import models  # beside this file
import policy  # beside this file
from agent_labels import (  # beside this file once installed, else scripts/modules
    connect,
    gpu,
)
from models import fake

__all__ = ("GPU_WAIT", "IDLE", "READY", "RESERVED_PORTS", "Critic", "Server", "calibrated", "gpu_memory", "main")

READY = "AGENT_CRITIC_READY"
#: Seconds a score waits for the GPU: less than the client's score timeout, so it gets an answer.
GPU_WAIT = 540.0
#: Seconds without a score before RESIDENT unloads (and PER_ASSET exits).
IDLE = 30.0
#: Ports it never binds (``client.RESERVED_PORTS``).
RESERVED_PORTS = client.RESERVED_PORTS
_MOST_BODY = 1 << 20
_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost"})
_BIBLE = re.compile(r"[A-Za-z0-9_-]{1,64}")


class Refused(ValueError):
    """A request the worker understands but will not run: the client gets a 400 with the reason."""


def gpu_memory() -> int | None:
    """The first GPU's memory in bytes, as ``nvidia-smi`` reports it, or None without one."""
    try:
        found = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    lines = found.stdout.split()
    return int(lines[0]) * 2**20 if lines and lines[0].isdigit() else None  # MiB


def _free_cuda() -> None:
    """Return torch's cached CUDA memory to the driver, when a backend has imported torch."""
    torch = sys.modules.get("torch")
    if torch is None:
        return
    _ = gc.collect()
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except (RuntimeError, AttributeError) as error:  # a broken CUDA state must not stop an unload
        print(f"empty_cache failed: {error}", file=sys.stderr)


def _cuda_allocated() -> int:
    torch = sys.modules.get("torch")
    if torch is None:
        return 0
    try:
        return int(torch.cuda.memory_allocated()) if torch.cuda.is_available() else 0
    except (RuntimeError, AttributeError):
        return 0


def _images(value: object) -> list[dict[str, str]]:
    if not isinstance(value, list) or not value:
        raise Refused("images must be a non-empty list of {'path', 'view', 'pass'}")
    found: list[dict[str, str]] = []
    for index, image in enumerate(cast(list[object], value)):
        if not isinstance(image, dict):
            raise Refused(f"images[{index}] must be {{'path', 'view', 'pass'}}, not {type(image).__name__}")
        held = cast(dict[str, object], image)
        entry: dict[str, str] = {}
        for key in ("path", "view", "pass"):
            item = held.get(key)
            if not isinstance(item, str) or not item:
                raise Refused(f"images[{index}].{key} must be a non-empty string, not {item!r}")
            entry[key] = item
        if not Path(entry["path"]).is_file():
            raise Refused(f"images[{index}].path: no image at {entry['path']}")
        found.append(entry)
    return found


def _request(body: object) -> tuple[list[dict[str, str]], dict[str, models.Backend], dict[str, Any]]:
    """A score request's images, backends (in the order asked, once each) and context (``text``, ``bible``)."""
    if not isinstance(body, dict):
        raise Refused(f"the request must be a JSON object, not {type(body).__name__}")
    held = cast(dict[str, object], body)
    wanted = held.get("models")
    if not isinstance(wanted, list) or not wanted or not all(isinstance(name, str) for name in cast(list[object], wanted)):
        raise Refused(f"models must be a non-empty list of model names (known: {', '.join(models.names())})")
    backends: dict[str, models.Backend] = {}
    for name in cast(list[str], wanted):
        try:
            backends[name] = models.backend(name)
        except ValueError as error:
            raise Refused(str(error)) from None
    text = held.get("text")
    if text is not None and not isinstance(text, str):
        raise Refused(f"text must be a string, not {type(text).__name__}")
    bible = held.get("bible")
    if bible is not None and (not isinstance(bible, str) or not _BIBLE.fullmatch(bible)):
        raise Refused(f"bible must be a bible's name (letters, digits, '_' or '-'), not {bible!r}")
    return _images(held.get("images")), backends, {"text": text, "bible": bible}


def calibrated(name: str) -> bool:
    """Whether the label store's ``calibration`` table has a row for the model ``name``."""
    with contextlib.suppress(sqlite3.Error, OSError, ValueError):  # no store: not calibrated, so advisory
        conn = connect()
        try:
            return conn.execute("SELECT 1 FROM calibration WHERE model = ? LIMIT 1", (name,)).fetchone() is not None
        finally:
            conn.close()
    return False


@final
class Critic:
    """The worker's models and mode, shared by the request threads and the idle watch."""

    def __init__(self, mode: str, idle: float, vram: int | None) -> None:
        self.mode = mode
        self.idle = idle
        self.vram = vram
        self.loaded: dict[str, models.Backend] = {}
        self.work = threading.Lock()  # one load, score or unload at a time
        self.state = threading.Lock()  # guards busy and last
        self.busy = 0  # scores in flight, waiting for the GPU or running
        self.last = time.monotonic()  # the last score's end (or the start)
        self.closing = False  # set once the worker is on its way out: /health says so

    def health(self) -> dict[str, Any]:
        """``{"service": client.SERVICE, "mode", "loaded", "vram": {"total", "allocated"}, "pid", "closing"}``."""
        return {"service": client.SERVICE, "mode": self.mode, "loaded": list(self.loaded), "pid": os.getpid(),
                "vram": {"total": self.vram, "allocated": _cuda_allocated()}, "closing": self.closing}

    def _drop(self, name: str) -> None:
        backend = self.loaded.pop(name, None)
        if backend is not None:
            backend.unload()
        _free_cuda()

    def unload(self) -> dict[str, Any]:
        """Unload every model (after a score that is running), freeing its memory."""
        with self.work:
            for name in list(self.loaded):
                self._drop(name)
        return {"loaded": list(self.loaded)}

    def _one(self, name: str, backend: models.Backend, images: list[dict[str, str]],
             context: dict[str, Any]) -> dict[str, float]:
        """One model's values; a model that fails to load gives back what reached the GPU."""
        if name not in self.loaded:
            try:
                backend.load()
            except BaseException:
                backend.unload()  # what reached the GPU before the failure, never in loaded
                _free_cuda()
                raise
            self.loaded[name] = backend
        try:
            return _values(name, backend.score(images, context))
        finally:
            if self.mode == policy.PER_ASSET:
                self._drop(name)

    def score(self, body: object) -> dict[str, Any]:
        """
        The scores for a request (module notes): each model's, and ``errors`` for those that
        refused or failed while another scored.

        :raises Refused: For a request it will not run, or when every model refused.
        :raises TimeoutError: When the GPU stays taken for ``GPU_WAIT`` seconds.
        :raises Exception: The first model's failure (a RuntimeError when it gives no value or a
            non-finite one), when no model scored.
        """
        images, backends, context = _request(body)
        scores: dict[str, dict[str, float]] = {}
        errors: dict[str, str] = {}
        failures: list[Exception] = []
        with self.state:
            self.busy += 1
        try:
            with gpu.lock("critic", timeout=GPU_WAIT), self.work:
                for name, backend in backends.items():
                    try:
                        scores[name] = self._one(name, backend, images, context)
                    except ValueError as error:  # it cannot load here (untrained) or cannot read an image
                        errors[name] = str(error)
                    except Exception as error:  # noqa: BLE001 (one model's failure costs only its own scores)
                        errors[name] = f"{type(error).__name__}: {error}"
                        failures.append(error)
        finally:
            with self.state:
                self.busy -= 1
                self.last = time.monotonic()
        if not scores:
            if failures:
                raise failures[0]
            raise Refused("; ".join(f"{name}: {reason}" for name, reason in errors.items()))
        worst = {name: (min if backends[name].WORST == "min" else max)(values, key=values.__getitem__)
                 for name, values in scores.items()}
        advisory = {name: bool(backends[name].ALWAYS_ADVISORY) or not calibrated(name) for name in scores}
        found: dict[str, Any] = {"scores": scores, "worst": worst, "advisory": advisory}
        if errors:
            found["errors"] = errors
        return found

    def watch(self, server: Server, stop: threading.Event) -> None:
        """
        RESIDENT: unload after ``idle`` seconds without a score. PER_ASSET: exit after them. Never
        while a score waits for the GPU or runs.
        """
        while not stop.wait(min(1.0, self.idle / 5.0)):
            with self.state:
                quiet = self.busy == 0 and time.monotonic() - self.last >= self.idle
            if not quiet:
                continue
            if self.mode == policy.PER_ASSET:
                self.closing = True
                server.shutdown()
                return
            if self.loaded and self.work.acquire(blocking=False):  # never in the middle of a score
                try:
                    for name in list(self.loaded):
                        self._drop(name)
                finally:
                    self.work.release()


def _values(name: str, found: object) -> dict[str, float]:
    if not isinstance(found, Mapping) or not found:
        raise RuntimeError(f"{name} gave no values: {found!r}")
    values: dict[str, float] = {}
    for view, value in cast(Mapping[object, object], found).items():
        if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(float(value)):
            raise RuntimeError(f"{name} gave {value!r} for the view {view!r}")
        values[str(view)] = float(value)
    return values


@final
class Server(ThreadingHTTPServer):
    """The worker's HTTP server on 127.0.0.1, holding its ``Critic``."""

    daemon_threads = True

    def __init__(self, address: tuple[str, int], critic: Critic) -> None:
        self.critic = critic
        super().__init__(address, Handler)


class Handler(BaseHTTPRequestHandler):
    """The worker's endpoints (module notes)."""

    def _critic(self) -> Critic:
        return cast(Server, self.server).critic

    def _send(self, status: int, payload: Mapping[str, Any]) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        _ = self.wfile.write(data)
        self.wfile.flush()

    def _local(self) -> bool:
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
        if host in _LOCAL_HOSTS:
            return True
        self._send(403, {"error": f"the critic worker answers only 127.0.0.1 or localhost, not {host!r}"})
        return False

    def _body(self) -> tuple[bool, object]:
        if (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
            self._send(415, {"error": "requests must be application/json"})
            return False, None
        length = self.headers.get("Content-Length") or "0"
        if not length.isdigit() or int(length) > _MOST_BODY:
            self._send(413, {"error": f"the request must be at most {_MOST_BODY} bytes"})
            return False, None
        raw = self.rfile.read(int(length)) if int(length) else b"{}"
        try:
            return True, json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            self._send(400, {"error": f"the request is not JSON: {error}"})
            return False, None

    def do_GET(self) -> None:
        """``/health``."""
        if not self._local():
            return
        if self.path == "/health":
            self._send(200, self._critic().health())
        else:
            self._send(404, {"error": f"no {self.path}; GET /health"})

    def do_POST(self) -> None:
        """``/score``, ``/unload``, ``/shutdown``."""
        if not self._local():
            return
        ok, body = self._body()
        if not ok:
            return
        critic = self._critic()
        if self.path == "/score":
            try:
                status, answer = 200, critic.score(body)
            except Refused as error:
                status, answer = 400, {"error": str(error)}
            except TimeoutError as error:
                status, answer = 503, {"error": str(error)}
            except Exception as error:  # noqa: BLE001 (a model's failure goes back to the client as a 500)
                status, answer = 500, {"error": f"{type(error).__name__}: {error}"}
            done = critic.mode == policy.PER_ASSET and status in (200, 500)  # a score ran: this asset's worker is done
            if done:
                critic.closing = True  # before the answer, so the client's next /health already says so
            self._send(status, answer)
            if done:
                threading.Thread(target=self.server.shutdown, daemon=True).start()
        elif self.path == "/unload":
            self._send(200, critic.unload())
        elif self.path == "/shutdown":
            critic.closing = True
            self._send(200, {"stopping": True})
            threading.Thread(target=self.server.shutdown, daemon=True).start()
        else:
            self._send(404, {"error": f"no {self.path}; POST /score, /unload or /shutdown"})

    @override
    def log_message(self, format: str, *args: Any) -> None:
        """Requests go to stderr (the launch log), one line each."""
        print(f"{self.log_date_time_string()} {format % args}", file=sys.stderr, flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    """
    Run the worker until ``/shutdown`` (module notes).

    :returns: 0 when it stops, 2 for wrong arguments or a reserved port, 1 when it cannot listen.
    """
    parser = argparse.ArgumentParser(description="BlenderAgent's critic worker (localhost only).")
    _ = parser.add_argument("--port", type=int, default=None,
                            help=f"0 picks a free port (default: ${client.PORT_VARIABLE}, else {client.DEFAULT_PORT})")
    _ = parser.add_argument("--mode", choices=(policy.RESIDENT, policy.PER_ASSET), default=None,
                            help="default: policy.mode of the GPU's memory")
    _ = parser.add_argument("--idle", type=float, default=IDLE, help=f"seconds without a score (default {IDLE:g})")
    _ = parser.add_argument("--fake-delay", type=float, default=0.0, help="seconds the fake model waits (tests)")
    args = parser.parse_args(argv)
    idle, delay = cast(float, args.idle), cast(float, args.fake_delay)
    try:
        port = client.port() if args.port is None else cast(int, args.port)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    if port in RESERVED_PORTS or not 0 <= port < 65536:
        print(f"refusing port {port}: 9876/9877 belong to the Blender bridges and 8558/8559 to Zen", file=sys.stderr)
        return 2
    if not (math.isfinite(idle) and idle > 0.0 and math.isfinite(delay) and delay >= 0.0):
        print("--idle must be a positive number of seconds and --fake-delay at least 0", file=sys.stderr)
        return 2
    os.environ["HF_HUB_OFFLINE"] = "1"  # local weights only
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"  # keep the log to the worker's own lines
    os.environ["TRANSFORMERS_VERBOSITY"] = "error"
    vram = gpu_memory()
    mode = cast(str | None, args.mode) or policy.mode(vram)
    fake.DELAY = delay
    critic = Critic(mode, idle, vram)
    try:
        server = Server(("127.0.0.1", port), critic)
    except OSError as error:
        print(f"cannot listen on 127.0.0.1:{port}: {error}", file=sys.stderr)
        return 1
    print(f"{READY} {json.dumps({'port': server.server_address[1], 'pid': os.getpid(), 'mode': mode})}", flush=True)
    stop = threading.Event()
    watcher = threading.Thread(target=critic.watch, args=(server, stop), daemon=True)
    watcher.start()
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        stop.set()
        server.server_close()
        _ = critic.unload()
    return 0


if __name__ == "__main__":
    sys.exit(main())
