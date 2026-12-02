# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# The bridge's request execution is private to the add-on; this test drives it directly:
# pyright: reportPrivateUsage=false
# unittest sets attributes up in setUp, not __init__:
# pyright: reportUninitializedInstanceVariable=false

"""
The Agent MCP Bridge: rollback rules and the session token (in process; the start/stop test
binds an OS-assigned private port, never 9876 or 9877).
"""

import json
import os
import socket
import stat
import tempfile
import unittest
from pathlib import Path
from typing import override
from unittest import mock

import agent
import bpy
from agent_bridge import mcp_to_blender_server as server


class BridgeExecuteTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_unreturnable_result_rolls_back(self) -> None:
        code = ("import bpy\n"
                "bpy.data.materials.new('Made')\n"
                "result = {'material': bpy.data.materials['Made']}\n")
        response = server._execute_code(code, strict_json=True, checkpoint=True).response
        self.assertEqual(response["status"], "error")
        self.assertIs(response.get("rolled_back"), True)
        self.assertNotIn("Made", bpy.data.materials)

    def test_unserializable_key_rolls_back_without_strict_json(self) -> None:
        code = ("import bpy\n"
                "bpy.data.materials.new('Made')\n"
                "result = {(1, 2): 3}\n")
        response = server._execute_code(code, strict_json=False, checkpoint=True).response
        self.assertEqual(response["status"], "error")
        self.assertIs(response.get("rolled_back"), True)
        self.assertNotIn("Made", bpy.data.materials)
        self.assertEqual(agent.checkpoint.list(), [])

    def test_missing_result_is_an_error(self) -> None:
        response = server._execute_code("del result", strict_json=False, checkpoint=True).response
        self.assertEqual(response["status"], "error")
        self.assertIs(response.get("rolled_back"), True)

    def test_success_survives_clear_inside_the_code(self) -> None:
        code = ("import agent.checkpoint, bpy\n"
                "agent.checkpoint.clear()\n"
                "bpy.data.materials.new('Kept')\n"
                "result = {'ok': True}\n")
        response = server._execute_code(code, strict_json=True, checkpoint=True).response
        self.assertEqual(response["status"], "ok", response.get("message"))
        self.assertIn("Kept", bpy.data.materials)

    def test_request_checkpoint_does_not_evict_user_checkpoints(self) -> None:
        for i in range(16):
            _ = agent.checkpoint.push(f"user{i}")
        response = server._execute_code("result = {}", strict_json=True, checkpoint=True).response
        self.assertEqual(response["status"], "ok")
        self.assertEqual([name for name, _size in agent.checkpoint.list()],
                         [f"user{i}" for i in range(16)])
        agent.checkpoint.clear()


class BridgeTokenTest(unittest.TestCase):
    runtime: tempfile.TemporaryDirectory[str]
    env: "mock._patch_dict"

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.runtime = tempfile.TemporaryDirectory()  # mkdtemp: mode 0700, ours
        self.env = mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": self.runtime.name})
        self.env.start()

    @override
    def tearDown(self) -> None:
        server.stop()
        server._state.token = None
        self.env.stop()
        self.runtime.cleanup()

    def request(self, **extra: object) -> dict[str, object]:
        data = json.dumps({"type": "execute", "code": "result = {'ran': True}", "strict_json": True, **extra})
        return server._execute_code_from_request(data.encode())[0].response

    def test_requests_need_the_session_token(self) -> None:
        server._state.token = "secret-token"
        for extra in ({}, {"token": "wrong"}, {"token": None}, {"token": 1}):
            with self.subTest(extra=extra):
                response = self.request(**extra)
                self.assertEqual(response["status"], "error")
                self.assertIn("Refused", str(response["message"]))
        self.assertEqual(self.request(token="secret-token")["result"], {"ran": True})

    def test_nothing_runs_before_the_server_has_a_token(self) -> None:
        self.assertIn("Refused", str(self.request(token="")["message"]))

    def test_only_loopback_hosts(self) -> None:
        for host in ("0.0.0.0", "192.168.1.2", ""):
            with self.subTest(host=host), self.assertRaises(ValueError):
                server.start(host, 0)
        self.assertFalse(server.is_running())

    def test_token_path_prefers_a_private_runtime_folder(self) -> None:
        self.assertEqual(server.token_path(1234).parent, Path(self.runtime.name))
        os.chmod(self.runtime.name, 0o755)  # Others can enter it: not used.
        fallback = server.token_path(1234).parent
        self.assertNotEqual(fallback, Path(self.runtime.name))
        self.assertTrue(fallback.name.startswith("blender-agent-"))

    def test_start_writes_a_private_token_and_stop_removes_it(self) -> None:
        with socket.socket() as probe:
            probe.bind(("localhost", 0))
            port = int(probe.getsockname()[1])
        self.assertNotIn(port, (9876, 9877))
        server.start("localhost", port)
        path = server.token_path(port)
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        token = path.read_text(encoding="ascii")
        self.assertGreaterEqual(len(token), 40)
        self.assertEqual(self.request(token=token)["result"], {"ran": True})
        server.stop()
        self.assertFalse(path.exists())
        self.assertIn("Refused", str(self.request(token=token)["message"]))


if __name__ == "__main__":
    unittest.main()
