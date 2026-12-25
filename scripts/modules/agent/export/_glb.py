# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
GLB files taken apart and put together again: a model's materials called what the project's are, the movements of a
figure, each written to a file of its own, brought into the figure's.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Mapping
from typing import Any, cast

__all__ = ("Glb",)

_MAGIC, _JSON, _BIN = 0x46546C67, 0x4E4F534A, 0x004E4942


class Glb:
    """A GLB file's description (glTF's JSON) and its one buffer."""

    def __init__(self, contents: bytes) -> None:
        """
        :raises ValueError: For what is no GLB file of version 2.
        """
        if len(contents) < 12 or struct.unpack_from("<II", contents) != (_MAGIC, 2):
            raise ValueError("this is not a GLB file")
        self.data: dict[str, Any] = {}
        self.buffer: bytearray = bytearray()
        at = 12
        while at + 8 <= len(contents):
            size, kind = struct.unpack_from("<II", contents, at)
            chunk = contents[at + 8:at + 8 + size]
            if kind == _JSON:
                self.data = cast(dict[str, Any], json.loads(chunk))
            elif kind == _BIN:
                self.buffer = bytearray(chunk)
            at += 8 + size

    def __bytes__(self) -> bytes:
        """The file."""
        if self.buffer:
            self.buffer.extend(b"\0" * (-len(self.buffer) % 4))
            self.data["buffers"] = [{"byteLength": len(self.buffer)}]
        text = json.dumps(self.data, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        text += b" " * (-len(text) % 4)
        parts = struct.pack("<II", len(text), _JSON) + text
        if self.buffer:
            parts += struct.pack("<II", len(self.buffer), _BIN) + self.buffer
        return struct.pack("<III", _MAGIC, 2, 12 + len(parts)) + parts

    def call(self, what: str, names: Mapping[str, str]) -> None:
        """The ``what`` (``materials``, ``nodes``, ``animations``) in ``names`` called what those say."""
        for each in self.data.get(what, ()):
            each["name"] = names.get(each.get("name", ""), each.get("name", ""))

    def add_animations(self, other: Glb) -> None:
        """
        The animations of ``other`` as this file's too, each channel moving the node of the same name. A channel of a
        node this file has not is left out.
        """
        nodes = {node.get("name", ""): index for index, node in enumerate(self.data.get("nodes", ()))}
        theirs = [node.get("name", "") for node in other.data.get("nodes", ())]
        accessors: dict[int, int] = {}
        views: dict[int, int] = {}

        def view(index: int) -> int:
            if index not in views:
                held = dict(other.data["bufferViews"][index])
                start, size = held.get("byteOffset", 0), held["byteLength"]
                self.buffer.extend(b"\0" * (-len(self.buffer) % 4))
                held["buffer"], held["byteOffset"] = 0, len(self.buffer)
                self.buffer.extend(other.buffer[start:start + size])
                mine = self.data.setdefault("bufferViews", [])
                mine.append(held)
                views[index] = len(mine) - 1
            return views[index]

        def accessor(index: int) -> int:
            if index not in accessors:
                held = dict(other.data["accessors"][index])
                if "bufferView" in held:
                    held["bufferView"] = view(held["bufferView"])
                mine = self.data.setdefault("accessors", [])
                mine.append(held)
                accessors[index] = len(mine) - 1
            return accessors[index]

        for animation in other.data.get("animations", ()):
            channels = [{**channel, "target": {**channel["target"], "node": nodes[theirs[channel["target"]["node"]]]}}
                        for channel in animation["channels"]
                        if "node" in channel["target"] and theirs[channel["target"]["node"]] in nodes]
            if channels:
                samplers = [{**sampler, "input": accessor(sampler["input"]), "output": accessor(sampler["output"])}
                            for sampler in animation["samplers"]]
                self.data.setdefault("animations", []).append({**animation, "channels": channels, "samplers": samplers})
