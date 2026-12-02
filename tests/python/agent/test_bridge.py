# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# The bridge's request execution is private to the add-on; this test drives it directly:
# pyright: reportPrivateUsage=false

"""The Agent MCP Bridge's request execution: rollback rules (in process, no socket)."""

import unittest
from typing import override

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
