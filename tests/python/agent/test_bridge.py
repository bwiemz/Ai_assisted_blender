# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# The bridge's request execution is private to the add-on; this test drives it directly:
# pyright: reportPrivateUsage=false
# unittest sets attributes up in setUp, not __init__:
# pyright: reportUninitializedInstanceVariable=false
# The test operators return plain sets of names, as Blender takes them; the stubs want Literals:
# pyright: reportIncompatibleMethodOverride=false

"""
The Agent MCP Bridge: rollback rules and the session token (in process; the start/stop test
binds an OS-assigned private port, never 9876 or 9877).
"""

import json
import os
import select
import socket
import stat
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, final, override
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


@final
class _CancelSilently(bpy.types.Operator):
    bl_idname = "agent_test.cancel_silently"
    bl_label = "Cancel Silently"

    @override
    def execute(self, context: bpy.types.Context) -> set[str]:
        return {'CANCELLED'}


@final
class _WarnAndFinish(bpy.types.Operator):
    bl_idname = "agent_test.warn_and_finish"
    bl_label = "Warn And Finish"

    @override
    def execute(self, context: bpy.types.Context) -> set[str]:
        self.report({'WARNING'}, "half the faces were skipped")
        return {'FINISHED'}


@final
class _ReportError(bpy.types.Operator):
    bl_idname = "agent_test.report_error"
    bl_label = "Report Error"

    @override
    def execute(self, context: bpy.types.Context) -> set[str]:
        self.report({'ERROR'}, "nothing to do here")
        return {'CANCELLED'}


@final
class _Raises(bpy.types.Operator):
    bl_idname = "agent_test.raises"
    bl_label = "Raises"

    @override
    def execute(self, context: bpy.types.Context) -> set[str]:
        raise ValueError("broken inside the operator")


@final
class _Nested(bpy.types.Operator):
    bl_idname = "agent_test.nested"
    bl_label = "Nested"

    @override
    def execute(self, context: bpy.types.Context) -> set[str]:
        _ = OPS.agent_test.warn_and_finish()
        self.report({'INFO'}, "outer done")
        return {'FINISHED'}


# `bpy.ops`, untyped: the test operators and `_op_create_function` are not in the stubs.
OPS: Any = bpy.ops

_TEST_OPERATORS = (_CancelSilently, _WarnAndFinish, _ReportError, _Raises, _Nested)


class BridgeOperatorTest(unittest.TestCase):
    """Operator results and reports in execute responses, and the file changes they made."""

    @override
    @classmethod
    def setUpClass(cls) -> None:
        for op in _TEST_OPERATORS:
            bpy.utils.register_class(op)

    @override
    @classmethod
    def tearDownClass(cls) -> None:
        for op in reversed(_TEST_OPERATORS):
            bpy.utils.unregister_class(op)

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        agent.checkpoint.clear()

    def run_code(self, code: str, *, checkpoint: bool = False) -> dict[str, Any]:
        return server._execute_code("import bpy\n" + code, strict_json=True, checkpoint=checkpoint).response

    def test_cancelled_operator_is_reported(self) -> None:
        response = self.run_code("bpy.ops.agent_test.cancel_silently()\nresult = {}")
        self.assertEqual(response["status"], "ok", response.get("message"))
        self.assertEqual([(c["op"], c["result"], c["reports"]) for c in response["operators"]],
                         [("agent_test.cancel_silently", ["CANCELLED"], [])])
        self.assertEqual(response["operators_total"], 1)
        self.assertEqual(response["warnings"], [(
            "bpy.ops.agent_test.cancel_silently returned CANCELLED without a reason: check the mode, "
            "the active object and the selection")])

    def test_operator_warning_is_structured(self) -> None:
        response = self.run_code("bpy.ops.agent_test.warn_and_finish()\n"
                                 "bpy.ops.mesh.primitive_cube_add()\n"
                                 "result = {}")
        self.assertEqual(response["status"], "ok", response.get("message"))
        # The cube call finished without reports: it is counted, not listed.
        self.assertEqual(response["operators_total"], 2)
        [call] = response["operators"]
        self.assertEqual(call["op"], "agent_test.warn_and_finish")
        self.assertEqual(call["result"], ["FINISHED"])
        self.assertEqual(call["reports"], [{"type": "WARNING", "message": "half the faces were skipped"}])
        self.assertGreaterEqual(call["seconds"], 0.0)
        self.assertIn("Warning: half the faces were skipped", response["stdout"])
        self.assertNotIn("warnings", response)

    def test_error_operator_recorded_and_raises(self) -> None:
        response = self.run_code("bpy.ops.agent_test.report_error()\nresult = {}")
        self.assertEqual(response["status"], "error")
        self.assertIn("nothing to do here", response["message"])
        [call] = response["operators"]
        self.assertEqual(call["result"], "ERROR")
        self.assertEqual(call["reports"], [{"type": "ERROR", "message": "nothing to do here"}])

    def test_python_error_in_operator_is_one_report(self) -> None:
        response = self.run_code("bpy.ops.agent_test.raises()\nresult = {}")
        self.assertEqual(response["status"], "error")
        [call] = response["operators"]
        self.assertEqual(call["result"], "ERROR")
        [report] = call["reports"]
        self.assertEqual(report["type"], "ERROR")
        self.assertIn("ValueError: broken inside the operator", report["message"])

    def test_poll_failure_is_recorded(self) -> None:
        # No active object: object.mode_set's poll fails and bpy.ops raises without a report.
        response = self.run_code("bpy.ops.object.mode_set(mode='EDIT')\nresult = {}")
        self.assertEqual(response["status"], "error")
        [call] = response["operators"]
        self.assertEqual((call["op"], call["result"]), ("object.mode_set", "ERROR"))
        self.assertIn("poll", call["reports"][0]["message"])

    def test_nested_operator_reports_stay_with_their_call(self) -> None:
        response = self.run_code("bpy.ops.agent_test.nested()\nresult = {}")
        self.assertEqual(response["status"], "ok", response.get("message"))
        self.assertEqual(response["operators_total"], 2)
        reports = {c["op"]: c["reports"] for c in response["operators"]}
        self.assertEqual(reports["agent_test.warn_and_finish"],
                         [{"type": "WARNING", "message": "half the faces were skipped"}])
        self.assertEqual(reports["agent_test.nested"], [{"type": "INFO", "message": "outer done"}])

    def test_no_operators_no_fields(self) -> None:
        response = self.run_code("result = {}")
        for key in ("operators", "operators_total", "warnings", "changes"):
            self.assertNotIn(key, response)

    def test_recording_restores_ops(self) -> None:
        original = OPS._op_create_function
        for code in ("raise ValueError('boom')", "bpy.ops.agent_test.report_error()"):
            with self.subTest(code=code):
                self.assertEqual(self.run_code(code)["status"], "error")
                self.assertIs(OPS._op_create_function, original)

    def test_execute_reports_changes(self) -> None:
        response = self.run_code("bpy.ops.mesh.primitive_cube_add()\nresult = {}", checkpoint=True)
        self.assertEqual(response["status"], "ok", response.get("message"))
        changes = response["changes"]
        self.assertEqual(changes["added"].get("OBJECT"), ["Cube"])
        self.assertEqual(changes["added"].get("MESH"), ["Cube"])
        self.assertIs(changes["truncated"], False)
        self.assertEqual(agent.checkpoint.list(), [])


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

    @unittest.skipUnless(os.name == "nt", "Windows keeps it elsewhere")
    def test_token_path_is_the_users_own_on_windows(self) -> None:
        self.assertEqual(server.token_path(1234).parent, Path(os.environ["LOCALAPPDATA"]) / "blender-agent")

    @unittest.skipIf(os.name == "nt", "a runtime folder is a Unix thing")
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
        if os.name != "nt":  # there the folder is private
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        token = path.read_text(encoding="ascii")
        self.assertGreaterEqual(len(token), 40)
        self.assertEqual(self.request(token=token)["result"], {"ran": True})
        server.stop()
        self.assertFalse(path.exists())
        self.assertIn("Refused", str(self.request(token=token)["message"]))


class BridgePollTest(unittest.TestCase):
    """Requests as a window's timer takes them: polled, never waited for."""

    @override
    def setUp(self) -> None:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = int(probe.getsockname()[1])
        self.runtime = tempfile.TemporaryDirectory()
        self.addCleanup(self.runtime.cleanup)
        patch = mock.patch.dict("os.environ", {"XDG_RUNTIME_DIR": self.runtime.name})
        _ = patch.start()
        self.addCleanup(patch.stop)
        server.start("localhost", port)
        self.addCleanup(server.stop)
        self.client = socket.create_connection(("localhost", port), timeout=10.0)
        self.addCleanup(self.client.close)
        code = "#" + "x" * 300_000 + "\nresult = {'ran': True}"
        self.data = json.dumps({"token": server.token_path(port).read_text(encoding="ascii"), "type": "execute",
                                "code": code, "strict_json": True, "checkpoint": False}).encode() + b"\0"

    def test_large_request_does_not_take_a_tick_per_chunk(self) -> None:
        sender = threading.Thread(target=self.client.sendall, args=(self.data,))
        sender.start()
        ticks, deadline = 0, time.monotonic() + 10.0
        while sender.is_alive() and time.monotonic() < deadline:  # more than the socket's buffers may hold
            _ = server.poll()
            ticks += 1
            time.sleep(0.01)
        sender.join()
        # The sockets' buffers may have taken it all before the first poll: poll until it is answered.
        while not select.select([self.client], [], [], 0.0)[0] and time.monotonic() < deadline:
            _ = server.poll()
        answer = b""
        while not answer.endswith(b"\0"):
            answer += self.client.recv(4096)
        self.assertEqual(json.loads(answer[:-1])["result"], {"ran": True})
        self.assertLess(ticks, 20)

    def test_half_a_request_keeps_the_timer_fast_until_it_is_given_up(self) -> None:
        self.client.sendall(self.data[:1000])
        time.sleep(0.05)
        self.assertTrue(server.poll())
        self.assertTrue(server.poll())
        with mock.patch.object(server.time, "monotonic", return_value=time.monotonic() + 60.0):
            _ = server.poll()
        self.assertIn(b"timed out", self.client.recv(4096))
        self.assertFalse(server.poll())
        self.assertFalse(server._state.clients)

    def test_a_client_that_leaves_is_forgotten(self) -> None:
        self.client.sendall(b"{")
        self.client.close()
        time.sleep(0.05)
        _ = server.poll()
        self.assertFalse(server._state.clients)


if __name__ == "__main__":
    unittest.main()
