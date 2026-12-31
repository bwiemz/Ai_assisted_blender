# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false, reportMissingImports=false
# The add-on's operators and properties are not in the stubs:
# pyright: reportAttributeAccessIssue=false
# unittest sets attributes up in setUp, not __init__:
# pyright: reportUninitializedInstanceVariable=false, reportUnannotatedClassAttribute=false

"""
The People panel (``agent_bridge.people_panel``): what it shows, its buttons, and the settings of a step, which are
carried out a moment after they were changed. What a click in the view means (``agent.people._click``).
"""

from __future__ import annotations

import sys
import unittest
from typing import Any, override
from unittest import mock

import addon_utils
import bpy
from agent import people
from agent.people import _click
from agent_generator.helper import Helper
from mathutils import Vector
from panel_fixtures import drawn
from people_fixtures import OnStage, bone, cube, delete, furniture, place
from speaker_fixtures import lines_of


class PanelCase(OnStage):
    @override
    def setUp(self) -> None:
        super().setUp()
        _ = addon_utils.enable("agent_bridge")
        self.addCleanup(addon_utils.disable, "agent_bridge")
        from agent_bridge import people_panel, people_speaker

        self.panel, self.speaker = people_panel, people_speaker
        self.ops = bpy.ops.agent_bridge
        self.now = bpy.context.window_manager.agent_people
        self.now.step = -1
        people_speaker.now._read = float("-inf")
        self.addCleanup(people_speaker.now.put_away)
        self.assertEqual(self.ops.people_select(name="Anna"), {'FINISHED'})

    def shown(self) -> list[tuple[str, Any]]:
        return drawn(self.panel.AGENT_BRIDGE_PT_people)

    def kinds(self, person: str = "Anna") -> list[str]:
        return [step["do"] for step in people.describe(person)["steps"]]


class ListTest(PanelCase):
    def test_who(self) -> None:
        for obj in bpy.context.selected_objects:
            obj.select_set(False)
        said = self.shown()
        self.assertIn(("label", "Who?"), said)
        self.assertEqual([text for name, text in said if name == "operator"], ["Anna", "Ben"])
        self.assertFalse(self.ops.people_do.poll())
        self.assertEqual(self.ops.people_select(name="Ben"), {'FINISHED'})
        self.assertEqual(bpy.context.view_layer.objects.active, self.ben)
        self.assertIn(("label", "What do they do first?"), self.shown())
        # A part of somebody stands for them.
        self.ben.select_set(False)
        skin = next(child for child in self.ben.children if child.type == 'MESH')
        bpy.context.view_layer.objects.active = skin
        skin.select_set(True)
        self.assertIn(("label", "Ben"), self.shown())
        for rig in (self.anna, self.ben):
            for obj in [*rig.children_recursive, rig]:
                bpy.data.objects.remove(obj)
        self.assertFalse([text for name, text in self.shown() if name == "operator"])

    def test_steps(self) -> None:
        self.assertEqual(self.ops.people_do(what="GO", at=(0, -2, 0)), {'FINISHED'})
        self.near(place(self.anna, "hips", bpy.context.scene.frame_current), (0, -2), 0.1, "xy")  # it shows how that ends
        self.assertEqual(self.ops.people_do(what="WAVE", target="Ben"), {'FINISHED'})
        self.assertEqual(self.ops.people_do(what="WAIT"), {'FINISHED'})
        self.assertEqual(self.now.step, 2)
        texts = [text for _name, text in self.shown()]
        for text in ("Go There", "Wave At Ben", "Wait 1.0 s", "Play", "Clear", "Earlier", "Later", "Remove", "together"):
            self.assertIn(text, texts)
        self.assertNotIn("Update", texts)
        self.assertEqual(self.ops.people_change(how="UP"), {'FINISHED'})
        self.assertEqual((self.kinds(), self.now.step), (["GO", "WAIT", "WAVE"], 1))
        self.assertEqual(self.ops.people_change(how="REMOVE"), {'FINISHED'})
        self.assertEqual(self.kinds(), ["GO", "WAVE"])
        self.assertEqual(self.ops.people_step(index=1), {'FINISHED'})  # it was shown, and is shut
        self.assertEqual(self.now.step, -1)
        self.assertEqual(self.ops.people_step(index=1), {'FINISHED'})
        self.assertEqual(bpy.context.scene.frame_current, people.describe("Anna")["steps"][1]["frames"][0])
        self.ben.location.y -= 1.0
        bpy.context.view_layer.update()
        self.assertIn("Update", [text for _name, text in self.shown()])
        self.assertEqual(self.ops.people_change(how="UPDATE"), {'FINISHED'})
        self.assertNotIn("Update", [text for _name, text in self.shown()])
        self.assertEqual(self.ops.people_change(how="KEEP"), {'FINISHED'})
        self.assertEqual(self.kinds(), [])
        _ = self.ops.people_do(what="NOD")
        self.assertEqual(self.ops.people_change(how="CLEAR"), {'FINISHED'})
        self.assertEqual(self.kinds(), [])

    def test_somebody_is_deleted(self) -> None:
        mug = furniture('MUG', (0, -2, 0))
        rests = mug.matrix_world.copy()
        _ = self.ops.people_do(what="PICK_UP", target=mug.name)
        self.assertNotIn("agent_bridge.people_put_back", [text for _name, text in self.shown()])
        delete(self.anna)
        self.assertIn("agent_bridge.people_put_back", [text for _name, text in self.shown()])
        self.assertEqual(self.ops.people_put_back(), {'FINISHED'})
        self.assertLess((mug.matrix_world.translation - rests.translation).length, 1e-4)
        self.assertNotIn("agent_bridge.people_put_back", [text for _name, text in self.shown()])

    def test_what_cannot_be_done(self) -> None:
        tall = cube("Cupboard", (1.0, 0.5, 2.0), (-2, -2, 1.0))
        self.assertEqual(self.ops.people_do(what="SIT", target=tall.name), {'FINISHED'})
        texts = " ".join(str(text) for _name, text in self.shown())
        self.assertIn("Nobody can sit on 'Cupboard'", texts)
        with self.assertRaisesRegex(RuntimeError, "SIT needs a target"):
            _ = self.ops.people_do(what="SIT")
        with self.assertRaisesRegex(RuntimeError, "is a person"):
            _ = self.ops.people_do(what="PICK_UP", target="Ben")

    def test_settings(self) -> None:
        _ = self.ops.people_do(what="GO", at=(0, -4, 0))
        _ = self.ops.people_do(what="WAVE")
        before = people.describe("Anna")["steps"][1]
        self.now.wave.seconds = 3.0
        self.now.wave.seconds = 4.5
        self.now.wave.hand = "LEFT"
        self.now.together = True
        self.assertEqual((self.now.wave.seconds, self.now.wave.hand, self.now.together), (4.5, "LEFT", True))
        self.assertEqual(people.describe("Anna")["steps"][1], before)  # not yet
        self.panel._carry_out()
        after = people.describe("Anna")["steps"][1]
        self.assertEqual((after["settings"], after["together"]), ({"seconds": 4.5, "hand": "LEFT"}, True))
        self.assertLess(after["frames"][0], before["frames"][0])
        self.now.start = 50
        self.panel._carry_out()
        self.assertEqual(people.describe("Anna")["start"], 50)
        # A change for one step is not lost when another one is shown at once.
        self.now.wave.seconds = 2.0
        self.now.step = 0
        self.now.go.pace = "RUN"
        self.panel._carry_out()
        steps = people.describe("Anna")["steps"]
        self.assertEqual((steps[1]["settings"]["seconds"], steps[0]["settings"]["pace"]), (2.0, "RUN"))


class TalkTest(PanelCase):
    def test_say(self) -> None:
        self.assertFalse(self.ops.people_say.poll())
        self.now.text = "Good morning"
        self.now.to = "Ben"
        self.assertEqual(self.ops.people_say(), {'FINISHED'})
        self.assertEqual(self.now.text, "")
        step = people.describe("Anna")["steps"][0]
        self.assertEqual((step["target"], step["settings"]["text"], step["problem"]), ("Ben", "Good morning", ""))
        self.assertIn("“Good morning”", [text for _name, text in self.shown()])
        # Ben answers who spoke to him.
        _ = self.ops.people_select(name="Ben")
        self.now.to = "AUTO"
        self.now.text = "Hello"
        _ = self.ops.people_say()
        self.assertEqual((people.describe("Ben")["steps"][0]["target"], people.describe("Ben")["steps"][0]["after"]), ("Anna", "Anna"))
        self.now.to = "NOBODY"
        self.now.text = "Well"
        _ = self.ops.people_say()
        self.assertIsNone(people.describe("Ben")["steps"][1]["target"])
        self.now.voice = "Otis"
        self.assertEqual(self.now.voice, "Otis")
        self.panel._carry_out()
        self.assertEqual(people.voice("Ben")["voice"], "Otis")
        self.now.say.text = "Hello there, how are you?"
        self.panel._carry_out()
        self.assertEqual(people.describe("Ben")["steps"][1]["settings"]["text"], "Hello there, how are you?")

    def test_a_recording(self) -> None:
        path = self.recording()
        self.now.text = "Aha"
        self.assertEqual(self.ops.people_file(filepath=str(path)), {'FINISHED'})
        step = people.describe("Anna")["steps"][0]
        self.assertEqual((step["settings"]["sound"], step["settings"]["text"], step["problem"]), (str(path), "Aha", ""))
        self.assertEqual(self.ops.people_file(filepath=str(self.root / "none.wav")), {'FINISHED'})
        self.assertIn("cannot be read", people.describe("Anna")["steps"][1]["problem"])
        for state, words in (("OPENING", "Opening the microphone"), ("RECORDING", "Speak now: 3 s"), ("ENDING", "Listening to it")):
            self.speaker.now.recording = {"state": state, "level": 0.4, "seconds": 3.2, "problem": "", "file": None}
            self.assertTrue(any(words in str(text) for _name, text in self.shown()), state)

    def test_hear(self) -> None:
        with mock.patch.object(self.speaker.now, "play") as play:
            self.assertEqual(self.ops.people_hear(), {'FINISHED'})
        self.assertTrue(str(play.call_args.args[0]).endswith(f"sample {people.voice('Anna')['voice']}.wav"))

    def test_setup(self) -> None:
        receipt = self.root / "speaker" / "installed.json"
        held = receipt.read_text(encoding="utf-8")
        self.no_speaker()
        self.now.text = "Can you hear me?"
        _ = self.ops.people_say()
        self.assertEqual(lines_of(bpy.context.scene), [])
        self.assertIn("Until then their lips move, but nothing is heard", " ".join(str(text) for _name, text in self.shown()))
        self.assertFalse(self.ops.people_hear.poll())
        with mock.patch.object(Helper, "start") as start:
            with self.assertRaisesRegex(RuntimeError, "agree to the licences"):
                _ = self.ops.people_setup()
            start.assert_not_called()
            start.return_value = {"state": "RUNNING", "progress": 0.5, "message": "Downloading"}
            self.assertEqual(self.ops.people_setup(agree=True), {'FINISHED'})
            start.assert_called_once_with(agreed=True)
        with mock.patch.object(Helper, "state", return_value={"state": "RUNNING", "progress": 0.5, "message": "Downloading"}):
            self.assertIn(("progress", "Downloading: 50%"), self.shown())
        with mock.patch.object(Helper, "state", return_value={"state": "FAILED", "error": "no space", "progress": 0.5}):
            self.assertIsNone(self.speaker.now.take())
            self.assertIn("no space", " ".join(str(text) for _name, text in self.shown()).lower())
        # Once it is there, what was only shown is heard.
        self.speaker.now.setup = {"state": "RUNNING", "progress": 0.9, "message": "Trying it out"}
        _ = receipt.write_text(held, encoding="utf-8")
        with mock.patch.object(Helper, "state", return_value={"state": "DONE", "progress": 1.0, "message": ""}):
            self.assertIsNone(self.speaker.now.take())
        self.assertEqual(len(lines_of(bpy.context.scene)), 1)
        self.assertEqual(people.describe("Anna")["steps"][0]["problem"], "")


class ClickTest(OnStage):
    def test_what_a_click_means(self) -> None:
        floor, chair, table = bpy.data.objects["Floor"], furniture('CHAIR', (-2, -2, 0)), furniture('TABLE', (2, -4, 0))
        up = Vector((0, 0, 1))
        first = _click.aims(self.anna, "GO", floor, Vector((1, -2, 0)), up)[0]
        self.assertEqual((first.target, tuple(first.at or ())), (None, (1.0, -2.0, 0.0)))
        self.assertIs(_click.aims(self.anna, "SIT", chair, Vector((-2, -2, 0.45)), up)[0].target, chair)
        self.assertIs(_click.aims(self.anna, "LOOK", self.ben.children[0], Vector((3, 0, 1)), Vector((-1, 0, 0)))[0].target, self.ben)
        down = _click.aims(self.anna, "PUT_DOWN", table, Vector((2, -4, 0.75)), up)[0]
        self.assertEqual(tuple(down.at or ()), (2.0, -4.0, 0.75))
        with self.assertRaisesRegex(ValueError, "Click on a thing"):
            _ = _click.aims(self.anna, "PICK_UP", None, Vector((1, -2, 0)), up)

    def test_whom_they_speak_to(self) -> None:
        self.assertIs(_click.partner(self.anna), self.ben)  # who is near
        self.assertEqual(bone(self.ben, "head"), bone(self.anna, "head"))
        self.ben.location.x = 60.0
        bpy.context.view_layer.update()
        self.assertIsNone(_click.partner(self.anna))
        _ = people.talk([{"person": "Ben", "to": "Anna", "text": "Hello over there"}])
        self.assertIs(_click.partner(self.anna), self.ben)


if __name__ == "__main__":
    sys.argv = [__file__, *(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])]
    unittest.main()
