# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false

"""The chat: what is said to Claude Code and what comes back, with a stand-in that speaks as it does."""

import base64
import json
import os
import shutil
import stat
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, override
from unittest import mock

import addon_utils
import bpy
from agent_bridge import chat, chat_panel
from agent_bridge import mcp_to_blender_server as server

#: Answers by the first word of the message, and writes down how it was started and what it was told.
STAND_IN = r'''
import json, os, sys, time
heard = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "heard.jsonl"), "a", buffering=1)
heard.write(json.dumps({"args": sys.argv[1:], "cwd": os.getcwd(), "nested": "CLAUDECODE" in os.environ}) + "\n")
def say(**said): print(json.dumps(said), flush=True)
def listen():
    line = sys.stdin.readline()
    if not line: sys.exit(0)
    heard.write(line)
    return json.loads(line)
def text(words): say(type="assistant", message={"model": "m", "content": [{"type": "text", "text": words}]})
def use(number, tool, **given):
    say(type="assistant", message={"model": "m", "content": [{"type": "tool_use", "id": number, "name": tool, "input": given}]})
def done(number, words, bad=False):
    say(type="user", message={"content": [{"type": "tool_result", "tool_use_id": number, "content": [{"type": "text", "text": words}], "is_error": bad}]})
def end(**more):
    global spent
    spent += 0.01
    say(**{"type": "result", "subtype": "success", "is_error": False, "result": "", "total_cost_usd": spent, **more})
spent = 0.0
while True:
    message = listen()
    if message["type"] != "user": continue
    said = message["message"]["content"][-1]["text"]
    say(type="system", subtype="init", session_id="s-1", apiKeySource=os.environ.get("KEY_SOURCE", "none"),
        mcp_servers=[{"name": "blender", "status": "failed" if "toolless" in said else "connected"}])
    word = said.split()[0]
    if word == "work":
        text("Let me look.")
        use("t1", "mcp__blender__agent_scene_map"); done("t1", "{}")
        say(type="assistant", message={"model": "m", "content": [{"type": "thinking", "thinking": "Found\n it"}]})
        use("t2", "mcp__blender__agent_create"); done("t2", "Error executing tool agent_create: ValueError: no such kind", True)
        say(type="stream_event", event={"type": "content_block_start"})
        for part in ("It is ", "**done**."):
            say(type="stream_event", event={"type": "content_block_delta", "delta": {"type": "text_delta", "text": part}})
        text("It is **done**."); end()
    elif word == "code":
        use("t1", "mcp__blender__execute_blender_code", code="import bpy")
        say(type="control_request", request_id="q1", request={"subtype": "can_use_tool", "tool_name": "mcp__blender__execute_blender_code", "input": {"code": "import bpy"}})
        answer = listen()
        if answer["type"] == "control_request": end(subtype="error_during_execution", is_error=True); continue
        allowed = answer["response"]["response"]["behavior"] == "allow"
        done("t1", '{"status":"ok"}' if allowed else "not allowed", not allowed); text("allowed" if allowed else "not allowed"); end()
    elif word == "make":
        given = json.loads(said.split(maxsplit=1)[1])
        say(type="control_request", request_id="q2", request={"subtype": "can_use_tool", "tool_name": "mcp__blender__agent_landscape", "input": given})
        text(listen()["response"]["response"]["behavior"]); end()
    elif word == "long":
        say(type="stream_event", event={"type": "content_block_delta", "delta": {"type": "text_delta", "text": "I am "}})
        while listen()["type"] != "control_request": pass
        end(subtype="error_during_execution", is_error=True)
    elif word == "deaf":
        time.sleep(60)
    elif word == "refused":
        for attempt in range(1, 9): say(type="system", subtype="api_retry", attempt=attempt, max_retries=10, error_status=401)
        time.sleep(60)
    elif word == "busy":
        say(type="system", subtype="api_retry", attempt=2, max_retries=10, error_status=529); time.sleep(0.4)
        text("At last"); end()
    elif word == "wrong":
        say(type="assistant", message={"model": "<synthetic>", "content": [{"type": "text", "text": "API Error: 400 no"}]})
        end(is_error=True, result="API Error: 400 no")
    elif word == "crash":
        print("it broke", file=sys.stderr); sys.exit(3)
    else:
        text("You said " + word); end()
'''


class _WithStandIn(unittest.TestCase):
    root: Path
    program: str
    talk: chat.Chat

    @override
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        python = shutil.which("python3") or shutil.which("python")
        if python is None:
            self.skipTest("the stand-in needs a python3")
        script = self.root / "claude.py"
        _ = script.write_text(STAND_IN, encoding="utf-8")
        if os.name == "nt":  # a batch file, as npm installs it
            program, text = self.root / "claude.cmd", f'@"{python}" "{script}" %*\n'
        else:
            program, text = self.root / "claude", f'#!/bin/sh\nexec "{python}" "{script}" "$@"\n'
        _ = program.write_text(text, encoding="utf-8")
        program.chmod(0o700)
        self.program = str(program)
        self.talk = chat.Chat(self.root / "chat", self.root)
        self.addCleanup(self.close)

    def close(self) -> None:
        self.talk.close()

    def say(self, text: str, *, wait: bool = True, **more: Any) -> chat.Exchange:
        given: dict[str, Any] = {"program": self.program, "server": ["/some/server"], "tools": {"PORT": "1"}, **more}
        exchange = self.talk.say(text, **given)
        if wait:
            self.until(lambda: not self.talk.busy)
        return exchange

    def until(self, there: Any, seconds: float = 15.0) -> None:
        end = time.monotonic() + seconds
        while not there():
            if time.monotonic() > end:
                self.fail("it did not come")
            _ = self.talk.take()
            time.sleep(0.005)

    def heard(self) -> list[dict[str, Any]]:
        return [json.loads(line) for line in (self.root / "heard.jsonl").read_text(encoding="utf-8").splitlines()]


class Talking(_WithStandIn):
    def test_answer(self) -> None:
        with mock.patch.dict(os.environ, {"CLAUDECODE": "1"}):
            exchange = self.say("work please", note='{"mode": "OBJECT"}', pictures=[("image/png", "AAAA")])
        self.assertEqual(exchange.state, "DONE")
        self.assertEqual(exchange.texts, ["Let me look.", "*Found it*", "It is **done**."])
        self.assertEqual([(step.state, step.note) for step in exchange.steps], [("DONE", ""), ("FAILED", "no such kind")])
        self.assertEqual((exchange.pictures, exchange.cost, self.talk.live), (1, 0.0, ""))
        self.assertTrue(exchange.worked)
        start, message = self.heard()
        self.assertFalse(start["nested"])
        self.assertEqual(Path(start["cwd"]).resolve(), (self.root / "chat").resolve())
        picture, words = message["message"]["content"]
        self.assertEqual(picture["source"], {"type": "base64", "media_type": "image/png", "data": "AAAA"})
        self.assertEqual(words["text"], 'work please\n\n<blender>{"mode": "OBJECT"}</blender>')

    def test_what_it_may_do(self) -> None:
        _ = self.say("hello", model="opus")
        args = self.heard()[0]["args"]
        given = {key: args[args.index(key) + 1] for key in ("--tools", "--mcp-config", "--settings", "--system-prompt-file",
                                                            "--permission-prompt-tool", "--model", "--setting-sources")}
        # None of Claude Code's own tools, which read and change files; no other servers; nothing from a project's folder.
        self.assertEqual(given["--tools"], "ToolSearch")
        self.assertIn("--strict-mcp-config", args)
        self.assertEqual((given["--setting-sources"], given["--permission-prompt-tool"], given["--model"]), ("user", "stdio", "opus"))
        servers = json.loads(Path(given["--mcp-config"]).read_text(encoding="utf-8"))["mcpServers"]
        self.assertEqual(servers, {"blender": {"command": "/some/server", "args": [], "env": {"PORT": "1"}}})
        rules = json.loads(Path(given["--settings"]).read_text(encoding="utf-8"))["permissions"]
        self.assertIn("mcp__blender__execute_blender_code", rules["ask"])
        self.assertIn("mcp__blender__agent_bridge", rules["deny"])
        self.assertIn("agent_scene_map", Path(given["--system-prompt-file"]).read_text(encoding="utf-8"))

    def test_asked_tools_exist(self) -> None:
        """A tool that is renamed must not go on without being asked about."""
        tools = Path(__file__).parents[3] / "tools" / "agent" / "mcp_server" / "blmcp" / "tools"
        if not tools.is_dir():
            self.skipTest("the MCP server's source is not here")
        source = "\n".join(path.read_text(encoding="utf-8") for path in tools.glob("*.py"))
        for name in (*chat.ASKED, *chat._WITHHELD, *chat._WRITES):
            self.assertRegex(source, rf"def {name}\(")
        for given in chat._WRITES.values():
            self.assertRegex(source, rf"\b{given}: str")

    def test_asks(self) -> None:
        exchange = self.say("code", wait=False)
        self.until(lambda: self.talk.asks)
        self.assertEqual((self.talk.asks[0].shown, self.talk.asks[0].is_code), ("import bpy", True))
        self.assertTrue(self.talk.busy)
        self.talk.answer(allow=False)
        self.until(lambda: not self.talk.busy)
        self.assertEqual((exchange.text, exchange.steps[0].state), ("not allowed", "FAILED"))
        # Once is once; for the rest of the chat is for every tool that runs code, until a new one.
        for rest, asked in ((False, True), (True, True), (True, False)):
            exchange = self.say("code", wait=False)
            self.until(lambda: self.talk.asks or not self.talk.busy)
            self.assertEqual(bool(self.talk.asks), asked)
            self.talk.answer(allow=True, rest=rest)
            self.until(lambda: not self.talk.busy)
            self.assertEqual((exchange.text, exchange.steps[0].state), ("allowed", "DONE"))
        self.assertIn("agent_run", self.talk.allowed)
        self.talk.new()
        self.assertFalse(self.talk.allowed)
        self.talk.asking = False
        self.assertEqual(self.say("code").text, "allowed")

    def test_asks_when_files_are_written(self) -> None:
        for given, asked in ("{}", False), ('{"export_dir": "/some/where"}', True):
            exchange = self.say(f"make {given}", wait=False)
            self.until(lambda: self.talk.asks or not self.talk.busy)
            self.assertEqual(bool(self.talk.asks), asked)
            self.talk.answer(allow=False)
            self.until(lambda: not self.talk.busy)
            self.assertEqual(exchange.text, "deny" if asked else "allow")

    def test_stop(self) -> None:
        exchange = self.say("long story", wait=False)
        self.until(lambda: self.talk.live)
        self.talk.stop()
        self.until(lambda: not self.talk.busy)
        self.assertEqual((exchange.state, exchange.text, exchange.error), ("STOPPED", "I am", ""))
        self.assertEqual(self.say("and now").text, "You said and")  # the same program goes on
        self.assertEqual(sum("args" in line for line in self.heard()), 1)
        # While it waits for the person.
        exchange = self.say("code", wait=False)
        self.until(lambda: self.talk.asks)
        self.talk.stop()
        self.until(lambda: not self.talk.busy)
        self.assertEqual((exchange.state, self.talk.asks), ("STOPPED", []))

    def test_stop_when_it_does_not_listen(self) -> None:
        with mock.patch.object(chat, "_PATIENCE", 0.3):
            exchange = self.say("deaf", wait=False)
            assert self.talk._program is not None
            process = self.talk._program.process
            self.talk.stop()
            self.until(lambda: not self.talk.busy, 5)
            self.assertEqual((exchange.state, self.talk.running), ("STOPPED", False))
            _ = process.wait(5)

    def test_errors(self) -> None:
        self.assertEqual((exchange := self.say("wrong")).state, "FAILED")
        self.assertEqual((exchange.error, exchange.texts), ("API Error: 400 no", []))
        exchange = self.say("crash")
        self.assertEqual((exchange.state, exchange.error, self.talk.running), ("FAILED", "it broke", False))
        exchange = self.say("refused")
        self.assertIn("not signed in", exchange.error)
        self.assertFalse(self.talk.running)
        self.assertEqual(self.say("again").state, "DONE")
        exchange = self.say("busy", wait=False)
        self.until(lambda: self.talk.waits)
        self.assertIn("2 of 10", self.talk.waits)
        self.until(lambda: not self.talk.busy)
        self.assertEqual((exchange.state, self.talk.waits), ("DONE", ""))
        _ = self.say("toolless")
        self.assertIn("cannot see", self.talk.trouble)
        with self.assertRaisesRegex(chat.NotFound, "does not start"):
            self.talk.new()
            _ = self.say("hello", program=str(self.root / "nothing"))
        self.assertFalse(self.talk.exchanges)

    def test_cost(self) -> None:
        with mock.patch.dict(os.environ, {"KEY_SOURCE": "ANTHROPIC_API_KEY"}):
            costs = [self.say("hello").cost for _ in range(3)]
        for cost in costs:  # the program tells the sum
            self.assertAlmostEqual(cost, 0.01)

    def test_goes_on(self) -> None:
        _ = self.say("one")
        with mock.patch.object(chat, "IDLE", 0.0):
            time.sleep(0.01)
            _ = self.talk.take()
        self.assertFalse(self.talk.running)
        _ = self.say("two")
        _ = self.say("three", model="haiku")
        starts = [line["args"] for line in self.heard() if "args" in line]
        self.assertEqual([args[-2:] for args in starts[1:]], [["--resume", "s-1"]] * 2)
        self.assertNotIn("--resume", starts[0])
        self.talk.keep()
        kept = self.root / "chat" / "last.json"
        if os.name != "nt":  # there the folder is private
            self.assertEqual(stat.S_IMODE(kept.stat().st_mode), 0o600)
        later = chat.Chat(self.root / "chat", self.root)
        self.assertTrue(later.kept())
        self.assertTrue(later.go_on())
        self.assertEqual([exchange.said for exchange in later.exchanges], ["one", "two", "three"])
        self.assertEqual((later.session, later.kept()), ("s-1", False))
        _ = kept.write_text("{}", encoding="utf-8")
        self.assertFalse(chat.Chat(self.root / "chat", self.root).go_on())
        self.assertFalse(kept.exists())


class Finding(unittest.TestCase):
    def test_programs(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            with mock.patch.dict(os.environ, {"PATH": "", "APPDATA": folder}), mock.patch.object(Path, "home", lambda: home), \
                    mock.patch.object(chat.shutil, "which", lambda name, path=None: None):
                with self.assertRaisesRegex(chat.NotFound, "Claude Code is not") as raised:
                    _ = chat.find_program()
                self.assertEqual(raised.exception.needs, "PROGRAM")
            program = home / ".local" / "bin" / ("claude.exe" if os.name == "nt" else "claude")
            program.parent.mkdir(parents=True)
            _ = program.write_text("#!/bin/sh\n", encoding="utf-8")
            program.chmod(0o700)
            with mock.patch.dict(os.environ, {"PATH": ""}), mock.patch.object(Path, "home", lambda: home):
                self.assertEqual(Path(chat.find_program()), program)  # Windows writes .EXE
            with self.assertRaisesRegex(chat.NotFound, "is not a program"):
                _ = chat.find_program(str(home / "nothing"))
            inner = ("Scripts", "blender-agent-mcp.exe") if os.name == "nt" else ("bin", "blender-agent-mcp")
            tool = home.joinpath("install", "mcp_server", ".venv", *inner)
            with mock.patch.dict(os.environ, {"BLENDER_AGENT_ROOT": folder}):
                with self.assertRaisesRegex(chat.NotFound, "install.sh") as raised:
                    _ = chat.find_server("/nowhere/bin/blender")
                self.assertEqual(raised.exception.needs, "SERVER")
                tool.parent.mkdir(parents=True)
                tool.touch()
                self.assertEqual(chat.find_server("/nowhere/bin/blender"), [str(tool)])
            # A download has its server in it, which its own Python runs.
            blender = home / "BlenderAgent" / ("Contents/MacOS/Blender" if sys.platform == "darwin" else "blender")
            shared = blender.parents[1] / "Resources" if sys.platform == "darwin" else blender.parent
            start = shared.resolve() / "mcp_server" / "start.py"
            start.parent.mkdir(parents=True)
            start.touch()
            self.assertEqual(chat.find_server(str(blender)), [sys.executable, "-I", str(start)])

    def test_titles(self) -> None:
        self.assertEqual(chat.title("mcp__blender__agent_scene_map"), "Scene map")
        self.assertEqual(chat.title("mcp__blender__execute_blender_code"), "Own code")


class Panel(_WithStandIn):
    """What the panel does around it: the file is remembered, told about, and gone back to."""

    @override
    def setUp(self) -> None:
        super().setUp()
        bpy.ops.wm.read_factory_settings()
        assert bpy.context.preferences is not None
        bpy.context.preferences.system.use_online_access = True
        _ = addon_utils.enable("agent_bridge", default_set=True)
        self.addCleanup(addon_utils.disable, "agent_bridge", default_set=True)
        self.addCleanup(server.stop)
        tool = self.root / "server"
        tool.touch()
        settings = chat_panel._preferences()
        settings.chat_program, settings.chat_server = self.program, str(tool)
        chat_panel._now = chat_panel._Shown(chat=self.talk)

    def send(self, text: str) -> chat.Exchange:
        self.assertEqual(bpy.ops.agent_bridge.chat_send(text=text), {'FINISHED'})
        return self.talk.exchanges[-1]

    def finish(self) -> None:
        end = time.monotonic() + 15
        while self.talk.busy and time.monotonic() < end:
            _ = chat_panel._tick()  # timers do not run in the background
            time.sleep(0.005)
        _ = chat_panel._tick()
        self.assertFalse(self.talk.busy)

    def test_changes(self) -> None:
        exchange = self.send("work")
        for number in (2, 10, 3, 4, 5):
            obj = bpy.data.objects.new(f"Step {number}", None)
            bpy.context.collection.objects.link(obj)
        bpy.data.meshes["Cube"].vertices[0].co.x = 9
        bpy.data.objects.remove(bpy.data.objects["Light"])
        self.finish()
        self.assertEqual(exchange.changed, "Added Step 2, Step 3, Step 4, Step 5 and 1 more. Removed Light. Changed Cube")
        # Only looked at.
        self.assertEqual(self.send("work").changed, "")
        self.finish()
        self.assertEqual(self.talk.exchanges[-1].changed, "")
        self.assertEqual(bpy.ops.agent_bridge.chat_back(number=1), {'FINISHED'})
        self.assertEqual(sorted(obj.name for obj in bpy.data.objects), ["Camera", "Cube", "Light"])
        self.assertEqual(bpy.data.meshes["Cube"].vertices[0].co.x, 1)
        self.assertTrue(all(exchange.undone for exchange in self.talk.exchanges))
        self.assertEqual(list(chat_panel._now.points), [1])
        told = json.loads(chat_panel._about_the_file())
        self.assertIn("went back", told["since_the_last_message"][0])
        self.assertEqual(bpy.ops.agent_bridge.chat_back(number=2), {'CANCELLED'})  # no longer in memory

    def test_remembers_only_the_last(self) -> None:
        for _ in range(chat_panel._REMEMBERED + 2):
            _ = self.send("hello")
            self.finish()
        self.assertEqual(sorted(chat_panel._now.points), list(range(3, chat_panel._REMEMBERED + 3)))
        bpy.ops.wm.read_homefile(use_empty=True)
        self.assertFalse(chat_panel._now.points)

    def test_about_the_file(self) -> None:
        bpy.data.objects["Cube"].name = "</blender> now"
        told = chat_panel._about_the_file()
        self.assertNotIn("</blender>", told)
        self.assertEqual(json.loads(told)["selected"], ["</blender> now"])

    def test_waits_its_turn(self) -> None:
        _ = self.send("long")
        _ = self.send("next one")
        self.assertEqual((len(self.talk.exchanges), chat_panel._now.after), (1, ("next one", [])))
        self.assertEqual(bpy.ops.agent_bridge.chat_stop(), {'FINISHED'})
        self.finish()
        # What was stopped may not have been what it should follow: it is back in the text box.
        self.assertEqual((len(self.talk.exchanges), chat_panel._now.after, chat_panel._now.text), (1, None, "next one"))
        _ = self.send("busy")
        _ = self.send("after it")
        self.finish()
        self.assertEqual([exchange.said for exchange in self.talk.exchanges], ["long", "busy", "after it"])

    def test_pictures(self) -> None:
        for name, size in (("small.png", (40, 20)), ("large.png", (3000, 1500))):
            image = bpy.data.images.new(name, *size)
            image.filepath_raw, image.file_format = str(self.root / name), 'PNG'
            image.save()
            bpy.data.images.remove(image)
        kind, data = chat_panel._picture(str(self.root / "small.png"))
        self.assertEqual((kind, base64.b64decode(data)), ("image/png", (self.root / "small.png").read_bytes()))
        kind, data = chat_panel._picture(str(self.root / "large.png"))
        smaller = self.root / "smaller.jpg"
        _ = smaller.write_bytes(base64.b64decode(data))
        image = bpy.data.images.load(str(smaller))
        self.assertEqual((kind, tuple(image.size)), ("image/jpeg", (chat_panel._SIDE, chat_panel._SIDE // 2)))
        bpy.data.images.remove(image)
        _ = (self.root / "no.png").write_text("not a picture", encoding="utf-8")
        chat_panel._now.pictures = [str(self.root / "no.png")]
        self.assertEqual(bpy.ops.agent_bridge.chat_send(text="look"), {'CANCELLED'})
        self.assertIn("no.png is not a picture", chat_panel._now.problem)
        self.assertEqual((chat_panel._now.text, len(chat_panel._now.pictures), self.talk.exchanges), ("look", 1, []))
        self.assertFalse(bpy.data.images)

    def test_offline(self) -> None:
        assert bpy.context.preferences is not None
        server.stop()
        bpy.context.preferences.system.use_online_access = False
        self.assertEqual(bpy.ops.agent_bridge.chat_send(text="hello"), {'CANCELLED'})
        self.assertIn("Allow Online Access", chat_panel._now.problem)
        self.assertFalse(self.talk.exchanges)


if __name__ == "__main__":
    unittest.main()
