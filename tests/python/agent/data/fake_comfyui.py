# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
A stand-in for ComfyUI's ``main.py``, for ``test_generate``: the parts of its server the generator
speaks to, "making" the GLB beside this file (``model.glb``). What it is told to do is in
``behave.json`` beside this file: ``fail`` (a node fails), ``refuse`` (the graph is refused),
``die`` (it is killed at work), ``slow`` (seconds of work), ``device``.
"""

# pyright: reportUninitializedInstanceVariable=false, reportUnannotatedClassAttribute=false

import argparse
import base64
import hashlib
import json
import os
import shutil
import signal
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, override

HERE = Path(__file__).resolve().parent
BEHAVE = json.loads((HERE / "behave.json").read_text(encoding="utf-8"))
SOCKETS: dict[str, Any] = {}
HISTORY: dict[str, Any] = {}


def frame(kind: int, content: bytes, last: bool = True) -> bytes:
    size = len(content)
    head = bytes([kind | (0x80 if last else 0)])
    if size < 126:
        return head + bytes([size]) + content
    if size < 1 << 16:
        return head + b"\x7e" + struct.pack("!H", size) + content
    return head + b"\x7f" + struct.pack("!Q", size) + content


def tell(stream: Any, kind: str, data: dict[str, Any]) -> None:
    said = json.dumps({"type": kind, "data": data}).encode("utf-8")
    # Pings, pictures and split messages come too, as they do from a real server.
    stream.write(frame(0x9, b"hello") + frame(0x2, b"\0" * 70000))
    stream.write(frame(0x1, said[:7], last=False) + frame(0x0, said[7:]))
    stream.flush()


def work(prompt: str, client: str, graph: dict[str, Any], output: Path) -> None:
    stream, nodes = SOCKETS[client], {}
    (HERE / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    for name in graph:
        nodes[name] = {"value": 0, "max": 2, "state": "running"}
        tell(stream, "progress_state", {"prompt_id": prompt, "nodes": nodes})
        time.sleep(BEHAVE.get("slow", 0.0) / len(graph))
        if name == "detail" and BEHAVE.get("die"):
            os.kill(os.getpid(), signal.SIGKILL)
        if name == "detail" and BEHAVE.get("fail"):
            tell(stream, "execution_error", {"prompt_id": prompt, "node_id": name, "exception_type": BEHAVE["fail"],
                                             "exception_message": "it went wrong"})
            return
        nodes[name] = {"value": 2, "max": 2, "state": "finished"}
    shutil.copyfile(HERE / "model.glb", output / "model_00001_.glb")
    saved = {"filename": "model_00001_.glb", "subfolder": "", "type": "output"}
    HISTORY[prompt] = {"outputs": {"saved": {"3d": [saved]}}}
    tell(stream, "execution_success", {"prompt_id": prompt})


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    folder: Path

    @override
    def log_message(self, format: str, *args: Any) -> None:
        pass

    def answer(self, value: object, code: int = 200) -> None:
        data = json.dumps(value).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        path = self.path.removeprefix("/api")
        if path == "/system_stats":
            self.answer({"devices": [{"name": "cuda:0 Test Card : native", "type": BEHAVE.get("device", "cuda")}]})
        elif path.startswith("/history/"):
            self.answer(HISTORY)
        elif path.startswith("/ws?clientId="):
            key = self.headers["Sec-WebSocket-Key"] + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
            self.send_response(101)
            self.send_header("Upgrade", "websocket")
            self.send_header("Connection", "Upgrade")
            self.send_header("Sec-WebSocket-Accept", base64.b64encode(hashlib.sha1(key.encode()).digest()).decode())
            SOCKETS[path.partition("=")[2]] = self.wfile  # before it is answered: work may be asked for at once
            self.end_headers()
            while self.connection.recv(1024):
                pass
            self.close_connection = True

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if BEHAVE.get("refuse"):
            self.answer({"error": {"message": "Prompt outputs failed validation"}, "node_errors": {"model": {
                "class_type": "UNETLoader", "errors": [{"message": "Value not in list", "details": "unet_name"}]}}}, 400)
            return
        threading.Thread(target=work, args=(body["prompt_id"], body["client_id"], body["prompt"],
                                            self.folder / "output"), daemon=True).start()
        self.answer({"prompt_id": body["prompt_id"]})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int)
    parser.add_argument("--base-directory", type=Path)
    given, _others = parser.parse_known_args()
    print("fake ComfyUI", given.port, flush=True)
    if BEHAVE.get("broken"):
        raise ImportError("no such module")
    Handler.folder = given.base_directory
    ThreadingHTTPServer(("127.0.0.1", given.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
