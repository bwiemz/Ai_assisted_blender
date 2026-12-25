# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false, reportMissingImports=false
# The add-on's operators are not in the stubs:
# pyright: reportAttributeAccessIssue=false
# unittest sets attributes up in setUp, not __init__:
# pyright: reportUninitializedInstanceVariable=false, reportUnannotatedClassAttribute=false

"""
Speaking to the chat: the listener's program with stand-ins for its packages that hear tones as words
(``data/fake_listener``), what it does with long, quiet and dropped speech, and the Chat tab's side.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any, override
from unittest import mock

import addon_utils
import bpy
import numpy as np
from agent_generator.helper import Helper
from agent_listener import places, run
from agent_listener.setup import LISTENER

HERE = Path(__file__).resolve().parent
FAKES = HERE / "data" / "fake_listener"

sys.path.insert(0, str(FAKES))
try:
    from sherpa_onnx import PITCHES, words
finally:
    sys.path.remove(str(FAKES))


def spoken(text: str, *, pause: float = 0.1, loud: float = 0.3, rate: int = run.RATE) -> bytes:
    """``text`` as tones, a ``pause`` after each word; ``.`` is a pause of 0.7 seconds."""
    parts: list[Any] = [np.zeros(int(0.1 * rate))]
    for word in text.split():
        if word == ".":
            parts.append(np.zeros(int(0.7 * rate)))
            continue
        parts += [loud * np.sin(2 * np.pi * PITCHES[word] * np.arange(int(0.25 * rate)) / rate), np.zeros(int(pause * rate))]
    return (np.concatenate(parts) * 32767).astype("<i2").tobytes()


class CutTest(unittest.TestCase):
    def test_where_a_speech_is_cut(self) -> None:
        loud, quiet = [1.0], [0.0]
        for name, loudness, expected in (
                ("short", loud * 60, 0),
                ("no pause, not too long", loud * 200, 0),
                ("in the middle of the pause", loud * 100 + quiet * 12 + loud * 20, 106),
                ("the last of two", loud * 90 + quiet * 12 + loud * 30 + quiet * 12 + loud * 5, 138),
                ("a pause that may still go on", loud * 100 + quiet * 12, 0),
                ("a pause too early to be worth it", loud * 30 + quiet * 12 + loud * 90, 0),
                ("where it is quietest", loud * 250 + [0.3] * 5 + loud * 150, 252)):
            with self.subTest(name):
                self.assertEqual(run.cut(loudness, 0.05), expected)


class Mouth:
    """A microphone that hears what it is given at once, however long that is."""

    def __init__(self) -> None:
        self.heard: Callable[[bytes, int], None] = lambda _data, _rate: None
        self.failed: Callable[[str], None] = lambda _text: None
        self.opened: int = 0
        self.closed: int = 0

    def open(self, heard: Callable[[bytes, int], None], failed: Callable[[str], None]) -> Mouth:
        self.heard, self.failed = heard, failed
        self.opened += 1
        return self

    def close(self) -> None:
        self.closed += 1

    def say(self, sound: bytes, *, wait: float = 0.0, rate: int = run.RATE) -> None:
        for begin in range(0, len(sound), rate // 10 * 2):
            self.heard(sound[begin:begin + rate // 10 * 2], rate)
            time.sleep(wait)


class ListenerTest(unittest.TestCase):
    """The listener in this process."""

    @override
    def setUp(self) -> None:
        self.mouth = Mouth()
        self.told: list[dict[str, Any]] = []
        self.given: list[float] = []  # seconds of sound given to the model at a time
        self.came = threading.Condition()
        for patch in (mock.patch.object(run, "_microphone", self.mouth.open), mock.patch.object(run, "_AFTER", 0.0)):
            _ = patch.start()
            self.addCleanup(patch.stop)
        self.listener = run.Listener(self.tell, lambda: self.write)
        self.until("READY")

    def tell(self, what: str, **more: Any) -> None:
        with self.came:
            self.told.append({"is": what, **more})
            self.came.notify_all()

    def write(self, samples: Any, rate: int) -> str:
        self.given.append(len(samples) / rate)
        return words(samples, rate)

    def until(self, *kinds: str) -> dict[str, Any]:
        with self.came:
            self.assertTrue(self.came.wait_for(lambda: any(told["is"] in kinds for told in self.told), 20.0), self.told)
            found = next(told for told in self.told if told["is"] in kinds)
            self.told.clear()
        return found

    def heard(self, sound: bytes, **more: Any) -> dict[str, Any]:
        self.listener.listen()
        self.mouth.say(sound, **more)
        self.listener.done()
        return self.until("HEARD", "PROBLEM")

    def test_what_was_said(self) -> None:
        self.listener.listen()
        self.mouth.say(spoken("add a red cube"))
        self.assertTrue("add a red cube".startswith(self.until("WORDS")["text"].split(" ?")[0]))
        self.listener.listen()  # it already does
        self.assertEqual(self.mouth.opened, 1)
        self.listener.done()
        self.assertEqual(self.until("HEARD")["text"], "add a red cube")
        self.assertEqual(self.mouth.closed, 1)
        # Another go knows nothing of the last. A quiet voice is made louder, another rate is no matter.
        self.assertEqual(self.heard(spoken("break it", loud=0.02))["text"], "break it")
        self.assertEqual(self.heard(spoken("one two", rate=48000), rate=48000)["text"], "one two")

    def test_a_long_speech(self) -> None:
        count = "one two three four five"
        for name, text, pause in (("in sentences", f"{count} {count} . " * 8, 0.1), ("without a pause", f"{count} " * 20, 0.12)):
            with self.subTest(name):
                self.given.clear()
                self.assertEqual(self.heard(spoken(text, pause=pause), wait=0.001)["text"].split(), text.replace(".", "").split())
                self.assertLess(max(self.given), run._PART + 1.0)

    def test_a_slow_computer(self) -> None:
        # What takes longer than the person waits for is not written down before the end.
        with mock.patch.object(run, "_QUICK", -1.0):
            text = "add a red cube and break it"
            self.assertEqual(self.heard(spoken(text), wait=0.01)["text"], text)
        self.assertLessEqual(len(self.given), 2)

    def test_nothing(self) -> None:
        self.assertIn("no sound at all", self.heard(bytes(run.RATE))["message"])
        self.assertEqual(self.heard(spoken("add", loud=0.001))["text"], "")
        self.assertEqual(self.given, [])

    def test_dropped(self) -> None:
        self.listener.listen()
        self.mouth.say(spoken("one two three"))
        self.listener.drop()
        _ = self.until("DROPPED")
        self.mouth.say(spoken("four"))  # what still comes from the microphone
        self.assertEqual(self.heard(spoken("five"))["text"], "five")

    def test_too_long(self) -> None:
        with mock.patch.object(run, "LONGEST", 2.0):
            self.listener.listen()
            self.mouth.say(spoken("one two three four five one two three four five"))
            text = self.until("HEARD")["text"]
        self.assertTrue(text.startswith("one two three four five"), text)
        self.assertEqual(self.heard(spoken("two"))["text"], "two")

    def test_a_microphone_that_breaks(self) -> None:
        self.listener.listen()
        self.mouth.failed("it was pulled out")
        self.assertEqual(self.until("PROBLEM")["message"], "it was pulled out")
        with mock.patch.object(run, "_microphone", side_effect=run.Trouble("there is none")):
            self.listener.listen()
        self.assertEqual(self.until("PROBLEM")["message"], "there is none")
        self.assertEqual(self.heard(spoken("two"))["text"], "two")


class MicrophoneTest(unittest.TestCase):
    @unittest.skipIf(os.name == "nt", "Linux's recorders")
    def test_a_recorder(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        program = Path(folder.name) / "parec"
        heard = bytearray()
        failed = threading.Event()
        said: list[str] = []

        def fails(text: str) -> None:
            said.append(text)
            failed.set()

        with mock.patch.dict(os.environ, {"PATH": folder.name}), mock.patch.object(sys, "platform", "linux"):
            os.environ.pop(run.FILE_VARIABLE, None)
            with self.assertRaisesRegex(run.Trouble, "pulseaudio-utils"):
                _ = run._microphone(lambda _data, _rate: None, fails)
            # An odd number of bytes at a time, then it stops with a complaint.
            _ = program.write_text("#!/bin/sh\nprintf abc\n/bin/sleep 0.1\nprintf def\necho 'No such device' >&2\nexit 1\n")
            program.chmod(0o700)
            microphone = run._microphone(lambda data, _rate: heard.extend(data), fails)
            self.assertTrue(failed.wait(10.0))
            microphone.close()
        self.assertEqual((bytes(heard), said), (b"abcdef", ["The microphone cannot be opened: No such device"]))

    def test_a_device_with_a_rate_of_its_own(self) -> None:
        heard: list[int] = []
        with mock.patch.object(sys, "path", [str(FAKES), *sys.path]), mock.patch.object(sys, "platform", "darwin"):
            import sounddevice

            self.addCleanup(sys.modules.pop, "sounddevice", None)
            run._microphone(lambda _data, rate: heard.append(rate), self.fail).close()
            self.assertEqual(heard, [44100])
            with mock.patch.object(sounddevice, "RATE", 0), self.assertRaisesRegex(run.Trouble, "Privacy & Security"):
                _ = run._microphone(lambda _data, rate: heard.append(rate), self.fail)


class Ready(unittest.TestCase):
    """Tests with a listener that looks set up in a folder of their own, its packages the stand-ins."""

    root: Path

    @override
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        for patch in (mock.patch.dict(os.environ, {"BLENDER_AGENT_ROOT": str(self.root), "PYTHONDONTWRITEBYTECODE": "1"}),
                      mock.patch.object(Helper, "unsupported", return_value=None)):
            _ = patch.start()
            self.addCleanup(patch.stop)
        _ = shutil.copytree(FAKES, LISTENER.packages())  # NumPy is Blender's here
        LISTENER.models().mkdir(parents=True)
        checked: dict[str, list[Any]] = {}
        for entry in LISTENER.listed()["files"].values():
            path = LISTENER.models() / entry["file"]
            _ = path.write_bytes(b"model")
            checked[entry["file"]] = [entry["sha256"], 5, path.stat().st_mtime_ns]
        _ = (places.home() / "installed.json").write_text(json.dumps({
            "lock": LISTENER.lock_digest(), "python": LISTENER.python(), "checked": checked}))

    def speaks(self, text: str) -> None:
        """What the microphone hears from now on."""
        path = self.root / "said.wav"
        with wave.open(str(path), "wb") as file:
            file.setparams((1, 2, run.RATE, 0, "NONE", ""))
            file.writeframes(spoken(text))
        os.environ[run.FILE_VARIABLE] = str(path)  # `Ready` puts the environment back


class ProgramTest(Ready):
    def start(self, *arguments: str) -> subprocess.Popen[str]:
        environment = {**os.environ, "PYTHONPATH": str(Path(places.__file__).resolve().parents[1])}
        program = subprocess.Popen([LISTENER.python(), "-m", "agent_listener.run", *arguments], env=environment, text=True,
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.addCleanup(lambda: (program.kill(), program.communicate()))
        return program

    def until(self, program: subprocess.Popen[str], *kinds: str) -> dict[str, Any]:
        assert program.stdout is not None
        for line in program.stdout:
            said = json.loads(line)
            if said["is"] in kinds:
                return said
        self.fail(f"it ended: {program.stderr.read() if program.stderr is not None else ''}")

    def test_a_go(self) -> None:
        self.speaks("add a red cube")
        program = self.start()
        assert program.stdin is not None
        _ = program.stdin.write('not JSON\n{"do": "JUMP"}\n{"do": "LISTEN"}\n')
        program.stdin.flush()
        while not self.until(program, "LISTENING")["level"] > 0.0:
            pass
        while self.until(program, "WORDS")["text"] != "add a red cube":
            pass
        _ = program.stdin.write('{"do": "DONE"}\n')
        program.stdin.flush()
        self.assertEqual(self.until(program, "HEARD")["text"], "add a red cube")
        program.stdin.close()  # as when Blender ends, however it does
        self.assertEqual(program.wait(10.0), 0)

    def test_it_is_tried_out(self) -> None:
        said, wrong = self.start("--try").communicate(timeout=60.0)
        self.assertIn("It runs.", said, wrong)

    def test_a_model_that_does_not_load(self) -> None:
        LISTENER.model("encoder").unlink()
        program = self.start()
        self.assertIn("Set it up again", self.until(program, "PROBLEM")["message"])
        self.assertEqual(program.wait(10.0), 1)


class PanelTest(Ready):
    @override
    def setUp(self) -> None:
        super().setUp()
        bpy.ops.wm.read_factory_settings()
        _ = addon_utils.enable("agent_bridge", default_set=True)
        self.addCleanup(addon_utils.disable, "agent_bridge", default_set=True)
        from agent_bridge import chat_panel, voice_panel

        self.panel = voice_panel
        self.chat = chat_panel
        self.sent: list[str] = []
        self.chat._now = self.chat._Shown()
        for patch in (mock.patch.object(chat_panel, "_send_typed", lambda: self.sent.append(chat_panel._now.text)),
                      mock.patch.object(voice_panel, "now", voice_panel.Voice())):
            _ = patch.start()
            self.addCleanup(patch.stop)
        self.voice = voice_panel.now
        self.voice.heard = chat_panel._spoken
        self.addCleanup(self.voice.put_away)

    def until(self, there: Callable[[], bool]) -> None:
        end = time.monotonic() + 30.0
        while not there():
            self.assertLess(time.monotonic(), end, (self.voice.state, self.voice.words, self.voice.problem))
            _ = self.voice.take()  # timers do not run in the background
            time.sleep(0.01)

    def say(self, text: str) -> None:
        self.speaks(text)
        self.voice.listen()
        self.until(lambda: self.voice.words == text)
        self.panel.draw(mock.MagicMock())
        self.voice.done()
        self.until(lambda: self.voice.state == "OFF")

    def test_what_is_said_is_sent(self) -> None:
        self.say("add a red cube")
        self.assertEqual((self.sent, self.voice.problem), (["add a red cube"], ""))
        program = self.voice._program
        assert program is not None
        # It stays for the next words, and is put away when there are none for long.
        self.assertIsNotNone(self.voice.take())
        with mock.patch.object(self.panel, "IDLE", -1.0):
            self.assertIsNone(self.voice.take())
        self.assertEqual(program.process.wait(10.0), 0)

    def test_what_is_said_is_read_first(self) -> None:
        self.chat._preferences().voice_send = False
        self.chat._now.text = "please "
        self.say("break it")
        self.assertEqual((self.chat._now.text, self.sent), ("please break it", []))

    def test_forgotten_and_nothing_heard(self) -> None:
        self.speaks("one two three")
        self.voice.listen()
        self.until(lambda: bool(self.voice.words))
        self.assertEqual(bpy.ops.agent_bridge.voice_cancel(), {'FINISHED'})
        self.assertEqual(self.voice.state, "OFF")
        # What the listener said before it read that it is to forget it is not taken for the next words.
        assert self.voice._program is not None
        self.voice._program.heard.put({"is": "HEARD", "text": "one two three"})
        self.speaks("one")
        self.voice.listen()
        self.until(lambda: self.voice._dropping == 0)
        self.assertEqual((self.voice.state, self.sent), ("LISTENING", []))

    def test_it_stops_by_itself(self) -> None:
        self.speaks("one")
        self.voice.listen()
        assert self.voice._program is not None
        self.voice._program.process.kill()
        self.until(lambda: self.voice.state == "OFF")
        self.assertIn("The listener has stopped", self.voice.problem)
        self.panel.draw(mock.MagicMock())
        self.say("two")  # it is started again
        self.assertEqual(self.sent, ["two"])

    def test_setup(self) -> None:
        (places.home() / "installed.json").unlink()
        with self.assertRaisesRegex(RuntimeError, "not set up"):
            self.voice.listen()
        with mock.patch.object(Helper, "start") as start:
            with self.assertRaisesRegex(RuntimeError, "agree to the licences"):
                _ = bpy.ops.agent_bridge.voice_setup()
            start.assert_not_called()
            start.return_value = {"state": "RUNNING", "progress": 0.5, "message": "Downloading"}
            self.assertEqual(bpy.ops.agent_bridge.voice_setup(agree=True), {'FINISHED'})
            start.assert_called_once_with(agreed=True)
        self.assertTrue(self.voice.setting_up)
        with mock.patch.object(Helper, "state", return_value={"state": "FAILED", "error": "no space", "progress": 0.5}):
            self.assertIsNone(self.voice.take())
            layout = mock.MagicMock()
            self.panel.draw(layout)
        self.assertEqual(layout.label_multiline.call_args.kwargs["text"], "no space")

    def test_what_is_listed(self) -> None:
        for entry in LISTENER.listed()["files"].values():
            self.assertRegex(entry["url"], "^https://huggingface.co/.*/resolve/[0-9a-f]{40}/")
            self.assertRegex(entry["sha256"], "^[0-9a-f]{64}$")
        packages = (Path(places.__file__).parent / "requirements.txt").read_text(encoding="utf-8")
        for name in ("sherpa-onnx==", "sounddevice==", "--hash=sha256:"):
            self.assertIn(name, packages)
        with mock.patch("webbrowser.open") as opened:
            for licence in LISTENER.licences():
                self.assertEqual(bpy.ops.agent_bridge.helper_licence(url=licence["url"]), {'FINISHED'})
            self.assertEqual(opened.call_count, 3)


if __name__ == "__main__":
    import agent_test

    agent_test.main()
