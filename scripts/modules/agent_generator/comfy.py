# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
A ComfyUI of one's own: started as a child process on a free port of 127.0.0.1, given a graph,
listened to while it works, and stopped (stdlib only).

It dies with the process that started it, however that ends, and on a desktop with systemd it runs
under a memory cap that leaves the rest of the computer ``_SPARE`` bytes (or the gigabytes in
``$BLENDER_AGENT_GENERATOR_MEMORY``), so if it outgrows what there is, it is stopped and nothing
else is.
"""

from __future__ import annotations

__all__ = ("CPU_VARIABLE", "MEMORY_VARIABLE", "ComfyUI", "Failed", "memory_cap")

import base64
import contextlib
import ctypes
import json
import os
import shutil
import signal
import socket
import struct
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Self, cast

from . import places

#: Set to 1 to run on the processor: hours for a model, for testing.
CPU_VARIABLE = "BLENDER_AGENT_GENERATOR_CPU"
#: The most memory it may use, in GB, instead of what is free less ``_SPARE``.
MEMORY_VARIABLE = "BLENDER_AGENT_GENERATOR_MEMORY"
_START_WAIT = 300.0  # a cold disk, and the first start after setup, take their time
#: Seconds without any news before a run is given up.
_SILENCE = 1800.0
_SPARE = 6 << 30
_LEAST = 10 << 30
_PR_SET_PDEATHSIG = 1

# Straight to localhost: an http_proxy in the environment must not carry the request away.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class Failed(RuntimeError):
    """ComfyUI did not start, or could not make the model."""


def memory_cap(meminfo: str) -> int:
    """
    The bytes ComfyUI may use: ``$BLENDER_AGENT_GENERATOR_MEMORY`` gigabytes, else what
    ``/proc/meminfo`` says is available, less ``_SPARE``.

    :raises Failed: When that is under ``_LEAST``: too little to finish a model in.
    """
    given = os.environ.get(MEMORY_VARIABLE)
    if given:
        try:
            return max(1, int(float(given) * 2**30))
        except (ValueError, OverflowError):
            raise Failed(f"{MEMORY_VARIABLE} must be a number of gigabytes, not {given!r}") from None
    line = next((line for line in meminfo.splitlines() if line.startswith("MemAvailable:")), None)
    if line is None:
        return 1 << 62
    cap = int(line.split()[1]) * 1024 - _SPARE
    if cap < _LEAST:
        raise Failed(f"not enough free memory: {(cap + _SPARE) / 2**30:.0f} GB is available and "
                     f"{(_LEAST + _SPARE) / 2**30:.0f} GB is needed; close some programs and try again")
    return cap


def _die_with_parent() -> None:
    _ = ctypes.CDLL(None).prctl(_PR_SET_PDEATHSIG, signal.SIGKILL)


def _scope(cap: int) -> list[str]:
    """The start of a command that runs the rest of it under a memory cap; empty without systemd."""
    if shutil.which("systemd-run") is None:
        return []
    command = ["systemd-run", "--user", "--scope", "--quiet", "--collect", "-p", f"MemoryMax={cap}", "-p",
               "MemorySwapMax=0"]
    try:  # there may be no user session to ask (a container, a bare ssh login)
        works = subprocess.run([*command, "true"], stdin=subprocess.DEVNULL, capture_output=True, timeout=10, check=False
                               ).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return []
    return command if works else []


class _Events:
    """The least of a WebSocket client that reads ComfyUI's messages."""

    def __init__(self, port: int, client: str) -> None:
        self._socket = socket.create_connection(("127.0.0.1", port), timeout=30.0)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        self._socket.sendall((f"GET /api/ws?clientId={client} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                              "Upgrade: websocket\r\nConnection: Upgrade\r\n"
                              f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode("ascii"))
        self._data = bytearray()
        while b"\r\n\r\n" not in self._data:
            self._more()
        head, _, rest = bytes(self._data).partition(b"\r\n\r\n")
        if b" 101 " not in head.split(b"\r\n", 1)[0]:
            raise Failed(f"ComfyUI refused to report its progress: {head[:80]!r}")
        self._data = bytearray(rest)
        self._message = bytearray()
        self._kind = 0  # the opcode of the message its frames are of

    def _more(self) -> None:
        data = self._socket.recv(1 << 16)
        if not data:
            raise ConnectionError("ComfyUI closed the connection")
        self._data += data

    def _frame(self) -> tuple[int, bool, bytes] | None:
        """The next whole frame that has arrived: its opcode, whether it is a message's last, its
        content."""
        data = self._data
        if len(data) < 2:
            return None
        at, size = 2, data[1] & 0x7F  # a server's frames are never masked
        if size >= 126:
            wide = 2 if size == 126 else 8
            if len(data) < at + wide:
                return None
            size = int.from_bytes(data[at:at + wide], "big")
            at += wide
        if len(data) < at + size:
            return None
        frame = (data[0] & 0x0F, bool(data[0] & 0x80), bytes(data[at:at + size]))
        del data[:at + size]
        return frame

    def _pong(self, content: bytes) -> None:
        mask = os.urandom(4)
        masked = bytes(byte ^ mask[i % 4] for i, byte in enumerate(content))
        self._socket.sendall(struct.pack("!BB", 0x8A, 0x80 | len(content)) + mask + masked)

    def next(self, wait: float) -> dict[str, Any] | None:
        """The next text message within ``wait`` seconds, or None (as for pictures, passed over)."""
        while True:
            frame = self._frame()
            if frame is None:
                self._socket.settimeout(wait)
                try:
                    self._more()
                except TimeoutError:
                    return None
                continue
            kind, last, content = frame
            if kind == 0x8:
                raise ConnectionError("ComfyUI closed the connection")
            if kind == 0x9:
                self._pong(content)
            if kind >= 0x8:
                continue
            if kind:
                self._message, self._kind = bytearray(), kind
            self._message += content
            if last and self._kind == 0x1:
                return cast("dict[str, Any]", json.loads(self._message.decode("utf-8")))

    def close(self) -> None:
        self._socket.close()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class ComfyUI:
    """
    ComfyUI running for the ``with`` block.

    :param folder: Where its ``input`` and ``output`` folders go, and all else it writes.
    :param log: The file its own messages go to.
    """

    def __init__(self, folder: Path, log: Path) -> None:
        self.folder, self.log = folder, log
        self.device = ""
        self._port = 0
        self._process: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> Self:
        for name in ("input", "output", "temp", "user", "web"):
            (self.folder / name).mkdir(parents=True, exist_ok=True)
        self._port = _free_port()
        on_cpu = os.environ.get(CPU_VARIABLE) == "1"
        command = [*_scope(memory_cap(Path("/proc/meminfo").read_text(encoding="utf-8"))),
                   str(places.python()), "-s", str(places.comfyui() / "main.py"),
                   "--listen", "127.0.0.1", "--port", str(self._port), "--base-directory", str(self.folder),
                   "--models-directory", str(places.models()), "--front-end-root", str(self.folder / "web"),
                   "--database-url", "sqlite:///:memory:", "--offline", "--disable-all-custom-nodes",
                   "--disable-assets", "--disable-metadata", "--disable-auto-launch", *(["--cpu"] if on_cpu else [])]
        environment = {name: value for name, value in os.environ.items()
                       if name not in ("PYTHONPATH", "PYTHONHOME", "PYTHONDONTWRITEBYTECODE")}
        environment.update(HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1")  # its models are all here: it asks nobody
        with self.log.open("ab") as log:
            self._process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                             env=environment, cwd=places.comfyui(),
                                             preexec_fn=_die_with_parent)  # noqa: PLW1509 (no other threads run)
        try:
            device = self._started()
            if device.get("type") == "cpu" and not on_cpu:
                raise Failed("no graphics card was found that can run it: it needs an Nvidia card with its driver "
                             "580 or newer")
        except BaseException:
            self.__exit__()
            raise
        self.device = str(device.get("name", "")).removeprefix("cuda:0 ").removesuffix(" : native")
        return self

    def __exit__(self, *_error: object) -> None:
        if self._process is not None and self._process.poll() is None:
            self._process.kill()  # it holds nothing that needs saving
            with contextlib.suppress(subprocess.TimeoutExpired):
                _ = self._process.wait(15.0)
        self._process = None

    def _ended(self) -> Failed:
        """What to say of a ComfyUI that stopped."""
        code = self._process.poll() if self._process is not None else None
        if code == -signal.SIGKILL:
            return Failed("the generator ran out of memory and was stopped; close some programs, or try the DRAFT "
                          "quality")
        lines = self.log.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        said = next((line.strip() for line in reversed(lines) if "Error" in line), lines[-1].strip() if lines else "")
        return Failed(f"the generator stopped (code {code}): {said[-300:]} (its log is {self.log})")

    def _started(self) -> dict[str, Any]:
        """The device it runs on, once it answers."""
        deadline = time.monotonic() + _START_WAIT
        while time.monotonic() < deadline:
            if self._process is None or self._process.poll() is not None:
                raise self._ended()
            with contextlib.suppress(OSError, ValueError):
                devices = self.ask("/system_stats", timeout=5.0)["devices"]
                return cast("dict[str, Any]", devices[0]) if devices else {"type": "cpu"}
            time.sleep(0.2)
        raise Failed(f"the generator did not start within {_START_WAIT:.0f} s (its log is {self.log})")

    def ask(self, path: str, body: Mapping[str, Any] | None = None, *, timeout: float = 60.0) -> Any:
        """
        What the server answers to a GET, or with ``body`` a POST.

        :raises urllib.error.HTTPError: For an answer that is an error.
        :raises OSError: When it does not answer.
        """
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(f"http://127.0.0.1:{self._port}/api{path}", data=data,
                                         headers={"Content-Type": "application/json"})
        with _OPENER.open(request, timeout=timeout) as response:
            return json.loads(cast(bytes, response.read()) or b"null")

    def run(self, graph: Mapping[str, Any], news: Callable[[Mapping[str, tuple[float, bool]]], None]) -> dict[str, Any]:
        """
        Run ``graph`` to its end.

        :param news: Called with how far each node that has started is (0 to 1), and whether it is
            done, whenever that changes.
        :returns: What the nodes with output put out, by node.
        :raises Failed: When the graph is refused, a node fails, or ComfyUI stops.
        """
        client, prompt = uuid.uuid4().hex, str(uuid.uuid4())
        events = _Events(self._port, client)
        try:
            try:
                _ = self.ask("/prompt", {"prompt": graph, "client_id": client, "prompt_id": prompt})
            except urllib.error.HTTPError as error:
                with error:
                    raise Failed(f"the generator refused its instructions: {_refusal(error.read())}") from None
            heard = time.monotonic()
            while True:
                try:
                    event = events.next(1.0)
                except OSError as error:
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        if self._process is not None:
                            _ = self._process.wait(5.0)
                    raise self._ended() from error
                if event is None:
                    if self._process is None or self._process.poll() is not None:
                        raise self._ended()
                    if time.monotonic() - heard > _SILENCE:
                        raise Failed(f"nothing was heard from the generator for {_SILENCE / 60:.0f} minutes "
                                     f"(its log is {self.log})")
                    continue
                heard = time.monotonic()
                data = cast("dict[str, Any]", event.get("data") or {})
                if data.get("prompt_id") not in (None, prompt):
                    continue
                kind = event.get("type")
                if kind == "progress_state":
                    news({name: (float(node["value"]) / (float(node["max"]) or 1.0), node["state"] == "finished")
                          for name, node in cast("dict[str, dict[str, Any]]", data["nodes"]).items()})
                elif kind == "execution_error":
                    raise Failed(_explain(data))
                elif kind == "execution_success":
                    return cast("dict[str, Any]", self.ask(f"/history/{prompt}")[prompt]["outputs"])
                elif kind == "execution_interrupted":
                    raise Failed("the generator was interrupted")
        finally:
            events.close()


def _refusal(answer: bytes) -> str:
    try:
        said = cast("dict[str, Any]", json.loads(answer))
        refused = cast("dict[str, dict[str, Any]]", said.get("node_errors") or {})
        nodes = [f"{name} ({node['class_type']}): {error['message']} {error.get('details', '')}".strip()
                 for name, node in refused.items() for error in node["errors"]]
        return "; ".join(nodes) or str(said["error"]["message"])
    except (ValueError, KeyError, TypeError, AttributeError):
        return answer[:300].decode("utf-8", "replace")


def _explain(error: Mapping[str, Any]) -> str:
    """A node's failure in words that say what to do, where there is something to do."""
    kind, said = str(error.get("exception_type", "")), str(error.get("exception_message", "")).strip()
    if "OutOfMemory" in kind or "out of memory" in said.lower():
        return ("the graphics card ran out of memory; close other programs that use it (or lower the viewport's "
                "shading), or try the DRAFT quality")
    return f"the generator failed at {error.get('node_id')}: {kind.rpartition('.')[2]}: {said[:500]}"
