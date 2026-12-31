# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false, reportMissingImports=false
# unittest sets attributes up in setUp, not __init__:
# pyright: reportUninitializedInstanceVariable=false, reportUnannotatedClassAttribute=false

"""
Voices for typed lines and for recordings: how the speaker's program reads a text, lays it over a recording and records,
with stand-ins for its packages that hum (``data/fake_speaker``), and what ``agent.speech`` makes of it.
"""

from __future__ import annotations

import itertools
import sys
import time
import unittest
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast, override
from unittest import mock

import bpy
import numpy as np
from agent import speech
from agent.speech import _lines, _mouth, _program
from agent_listener.run import FILE_VARIABLE, Trouble
from agent_speaker import fit, run, sounds, speak
from agent_speaker.setup import SPEAKER
from agent_speaker.voices import GREETINGS, LANGUAGES, VOICES, speaks
from speaker_fixtures import FAKES, SIGNS, WithSpeaker

sys.path.insert(0, str(FAKES))
try:
    from onnxruntime import hum
finally:
    sys.path.remove(str(FAKES))


class Words:
    """A reader that knows only these."""

    def __init__(self, **words: str) -> None:
        self.words: dict[str, str] = words
        self.voices: list[str] = []

    def __call__(self, text: str, voice: str) -> str:
        self.voices.append(voice)
        return " ".join(self.words.get(word, word) for word in text.split())


class SignsTest(unittest.TestCase):
    """Written words as the signs the model was taught."""

    def test_english(self) -> None:
        reader = Words(Hi="hˈa^ɪ", there="ðˈɛɹ", now="nˈa^ʊ", bird="bˈɜːd", go="ɡˈo^ʊ", water="wˈɔːɾɚ")
        self.assertEqual(sounds.signs(reader, "Hi there, bird! Go now", "en"), "hˈI ðˈɛɹ, bˈɜɹd! Gɔ nˈW")
        self.assertEqual(sounds.signs(reader, "water; go", "en"), "wˈɔTəɹ; ɡˈO")
        self.assertEqual(set(reader.voices), {"en-us"})

    def test_prices_are_said_the_other_way_round(self) -> None:
        for text, expected in (("$5", "5 dollars"), ("$1", "1 dollar"), ("£3.50", "3 pounds 50"), ("€1,200.00", "1,200 euros")):
            with self.subTest(text):
                self.assertEqual(sounds._PRICE.sub(sounds._price, text), expected)

    def test_another_language(self) -> None:
        reader = Words(Guten="ɡˈuːtən", Tag="tˈaːk", Zeit="t^sˈa^ɪt")
        self.assertEqual(sounds.signs(reader, "«Guten Tag» (Zeit)", "de"), "“ɡˈuːtən tˈaːk” (ʦˈIt)")
        self.assertEqual(set(reader.voices), {"de"})

    def test_parts(self) -> None:
        known = {chr(sign) for sign in range(97, 123)} | set(" .,!?ɡɹɔ")
        self.assertEqual(sounds.parts(Words(), "Mr. Fox sat. Then a dog ran!", "en", known)[0].count("."), 1)
        long = sounds.parts(Words(), "a dull day at sea and so on, " * 40, "en", known)
        self.assertGreater(len(long), 2)
        self.assertLessEqual(max(map(len, long)), sounds.LONGEST)
        whole = sounds.signs(Words(), "a dull day at sea and so on, " * 40, "en")
        self.assertEqual(" ".join(long).split(), "".join(sign for sign in whole if sign in known).split())  # cut between words
        self.assertEqual(sounds.parts(Words(), " \n ", "en", known), [])

    def test_every_language_has_what_it_needs(self) -> None:
        listed = SPEAKER.listed()["files"]
        for code in LANGUAGES:
            with self.subTest(code):
                self.assertIn(f"voices_{code}", listed)
                self.assertIn(code, sounds.ESPEAK)
                self.assertIn("{}", GREETINGS[code])
                self.assertTrue(any(speaks(voice, code) for voice in VOICES.values()))


class FitTest(unittest.TestCase):
    """When the sounds of a text are heard in somebody's own recording of it."""

    def test_slower_and_with_a_pause(self) -> None:
        tokens = [1, 11, 24, 15, 1, 31, 18, 27, 12, 1]
        steps = np.array([4, 6, 8, 5, 3, 7, 6, 9, 6, 4])
        said = hum(tokens, steps, 1.0)
        ends = np.cumsum(steps) * 0.025
        signs = [(sign, float(end - 0.025 * step), float(end)) for sign, end, step in zip(" abd fhij ", ends, steps, strict=True)]
        slower = np.array([9, 9, 9, 8, 24, 11, 7, 12, 9, 12])
        noise = np.random.default_rng(1).normal(0.0, 0.002, int(slower.sum()) * 600)
        found = fit.fitted((0.5 * hum(tokens, slower, 1.06) + noise).astype(np.float64), 24000, said.astype(np.float64), 24000, signs)
        wanted = np.cumsum(slower) * 0.025
        heard = [one for one in found if one[0].isalpha()]
        self.assertEqual("".join(sign for sign, _start, _end in heard), "abdfhij")
        for (sign, start, end), k in zip(heard, (1, 2, 3, 5, 6, 7, 8), strict=True):
            self.assertLess(abs(start - (wanted[k] - 0.025 * slower[k])), 0.07, sign)
            self.assertLess(abs(end - wanted[k]), 0.07, sign)


class MouthTest(unittest.TestCase):
    def test_shapes(self) -> None:
        track = _mouth.track([("m", 0.0, 0.1), ("ˈ", 0.1, 0.12), ("a", 0.12, 0.3), (" ", 0.3, 0.35), ("h", 0.35, 0.4), ("O", 0.4, 0.6),
                              (".", 0.6, 0.9), ("f", 0.9, 1.0)])
        self.assertEqual([one["viseme"] for one in track], ["MBP", "AA", "O", "O", "U", "REST", "FV"])
        self.assertTrue(all(a["end"] == b["start"] for a, b in itertools.pairwise(track)), track)
        self.assertEqual(track[1]["start"], 0.1)  # from its stress on

    def test_every_sign_has_a_shape_or_is_a_pause(self) -> None:
        from agent.lipsync import phonemes

        self.assertTrue(phonemes("hello"))
        for sign in "abdefhijklmnopstuvwxyzæðŋɑɔəɛɜɡɪɹʃʊʌʒθAIOWYQSTʣʤʦʧ":
            with self.subTest(sign):
                self.assertEqual(len(_mouth.track([(sign, 0.0, 0.1)])), 2 if sign in "AIOWYQ" else 1)


class Hums:
    """The voices in this process: every sign lasts 0.1 seconds."""

    def __init__(self) -> None:
        self.asked: list[tuple[str, str, str, float]] = []

    def say(self, text: str, voice: str, language: str, speed: float) -> speak.Spoken:
        self.asked.append((text, voice, language, speed))
        tokens = [SIGNS.get(sign, 1) for sign in text]
        return speak.Spoken(hum(tokens, [4] * len(tokens), 1.0), [(sign, 0.1 * k, 0.1 * k + 0.1) for k, sign in enumerate(text)])


class Mouth:
    """A microphone that hears at once what it is given."""

    def __init__(self) -> None:
        self.heard: Callable[[bytes, int], None] = lambda _data, _rate: None
        self.failed: Callable[[str], None] = lambda _text: None
        self.closed = 0

    def open(self, heard: Callable[[bytes, int], None], failed: Callable[[str], None]) -> Mouth:
        self.heard, self.failed = heard, failed
        return self

    def close(self) -> None:
        self.closed += 1


class VoiceTest(WithSpeaker):
    """The speaker in this process."""

    @override
    def setUp(self) -> None:
        super().setUp()
        self.told: list[dict[str, Any]] = []
        self.hums, self.mouth = Hums(), Mouth()
        for patch in (mock.patch.object(run, "microphone", self.mouth.open), mock.patch("time.sleep")):
            _ = patch.start()
            self.addCleanup(patch.stop)
        self.voice = run.Voice(self.tell, lambda: cast("Any", self.hums))

    def tell(self, what: str, **more: Any) -> None:
        self.told.append({"is": what, **more})

    def test_say(self) -> None:
        self.voice.say({"id": 3, "text": "oh no", "voice": "max", "language": "en", "speed": 1.5, "to": str(self.root / "new" / "a.wav")})
        self.assertEqual(self.hums.asked, [("oh no", "max", "en", 1.5)])
        told = self.told[-1]
        self.assertEqual((told["is"], told["id"], told["seconds"], len(told["sounds"])), ("SAID", 3, 0.5, 5))
        with wave.open(str(self.root / "new" / "a.wav")) as file:
            self.assertEqual((file.getnframes(), file.getframerate(), file.getnchannels()), (12000, 24000, 1))

    def test_fit(self) -> None:
        said = self.hums.say("abad", "", "", 1.0).samples
        path = self.root / "own.wav"
        speak.write(path, np.concatenate((np.zeros(4800), said)))
        self.voice.fit({"id": 1, "sound": str(path), "text": "abad", "voice": "max", "language": "en"})
        found = [one for one in self.told[-1]["sounds"] if one[0] != " "]
        self.assertEqual("".join(sign for sign, _start, _end in found), "abad")
        self.assertLess(max(abs(start - 0.2 - 0.1 * k) for k, (_sign, start, _end) in enumerate(found)), 0.06, found)
        speak.write(path, np.zeros(24000))
        with self.assertRaisesRegex(ValueError, "nothing to hear"):
            self.voice.fit({"sound": str(path), "text": "abad", "voice": "max", "language": "en"})

    def test_record(self) -> None:
        to = self.root / "mine.wav"
        self.voice.record({"id": 5, "to": str(to)})
        self.assertTrue(self.voice.busy)
        tone = 0.1 * np.sin(2 * np.pi * 220 * np.arange(8000) / 16000)
        for part in (np.zeros(16000), tone, np.zeros(16000)):
            self.mouth.heard((part * 32767).astype("<i2").tobytes(), 16000)
        self.voice.done({})
        self.assertEqual((self.told[-1]["is"], self.told[-1]["id"], self.mouth.closed), ("RECORDED", 5, 1))
        self.assertAlmostEqual(self.told[-1]["seconds"], 0.5 + 0.1 + 0.2, delta=0.02)  # the silence is cut off
        with wave.open(str(to)) as file:
            loudest = np.abs(np.frombuffer(file.readframes(file.getnframes()), dtype="<i2")).max() / 32768
        self.assertAlmostEqual(loudest, 0.7, delta=0.02)  # and it is as loud as the voices

    def test_nothing_is_heard(self) -> None:
        self.voice.record({"id": 5, "to": str(self.root / "mine.wav")})
        self.mouth.heard(bytes(32000), 16000)
        self.voice.done({})
        self.assertIn("no sound", self.told[-1]["message"])
        self.voice.record({"id": 6, "to": str(self.root / "mine.wav")})
        self.mouth.failed("It broke.")
        self.assertEqual((self.told[-1]["is"], self.told[-1]["message"], self.voice.busy), ("PROBLEM", "It broke.", False))
        with mock.patch.object(run, "microphone", side_effect=Trouble("There is none.")):
            self.voice.record({"id": 7, "to": ""})
        self.assertEqual((self.told[-1]["is"], self.told[-1]["id"]), ("PROBLEM", 7))
        self.voice.record({"id": 8, "to": ""})
        self.voice.drop({})
        self.assertEqual((self.told[-1]["is"], self.voice.busy), ("DROPPED", False))


class SpeechTest(WithSpeaker):
    """``agent.speech``, with the speaker's own program."""

    @override
    def setUp(self) -> None:
        super().setUp()
        bpy.ops.wm.read_factory_settings()

    def test_voices(self) -> None:
        found = speech.voices()
        self.assertIsNone(found["missing"])
        self.assertEqual(len(found["voices"]), len(VOICES))
        german = speech.voices("German")["voices"]
        self.assertTrue(german and all("German" in voice["languages"] for voice in german))
        with self.assertRaisesRegex(ValueError, "closest: 'German'"):
            _ = speech.voices("Germann")
        self.no_speaker()
        self.assertIn("not set up", speech.voices()["missing"])

    def test_say(self) -> None:
        said = speech.say("Oh, hallo!", voice="max", speed=2.0)
        sound = bpy.data.sounds[said["sound"]]
        self.assertIsNotNone(sound.packed_file)
        self.assertGreater(said["seconds"], 0.3)
        self.assertEqual({one["viseme"] for one in said["track"]} & {"O", "L", "AA"}, {"O", "L", "AA"})
        # Again it comes from the file, and in another file from the disk: neither starts the program.
        _program.end()
        with mock.patch.object(_lines, "ask", side_effect=AssertionError("it is known")):
            self.assertEqual(speech.say("Oh, hallo!", voice="max", speed=2.0), said)
            bpy.ops.wm.read_factory_settings()
            self.assertEqual(speech.say("Oh, hallo!", voice="max", speed=2.0), said)
        self.assertLess(said["seconds"], speech.say("Oh, hallo!", voice="max")["seconds"])

    def test_what_cannot_be_said(self) -> None:
        for wrong, words in (({"text": " "}, "nothing to say"), ({"text": "Hi", "voice": "Maxx"}, "closest: 'Max'"),
                             ({"text": "Hi", "language": "Klingon"}, "unknown language"), ({"text": "Hi", "speed": 9}, "speed"),
                             ({"text": "a" * 100_000}, "at most")):
            with self.subTest(words), self.assertRaisesRegex(ValueError, words):
                _ = speech.say(**cast("dict[str, Any]", wrong))
        with self.assertRaisesRegex(TypeError, "text must be"):
            _ = speech.say(cast("Any", 3))
        with self.assertRaisesRegex(RuntimeError, "nothing in it"):
            _ = speech.say("...")
        self.no_speaker()
        with self.assertRaisesRegex(RuntimeError, "not set up"):
            _ = speech.say("Hello")

    def test_a_program_that_ends(self) -> None:
        _ = speech.say("One")
        program = _program._now
        assert program is not None
        program.process.kill()
        _ = program.process.wait()
        self.assertGreater(speech.say("Two")["seconds"], 0.1)  # it is started again

    def test_sample(self) -> None:
        found = speech.sample("Lena")
        self.assertTrue(Path(found["file"]).is_file())
        self.assertGreater(found["seconds"], 0.5)
        self.assertEqual(len(bpy.data.sounds), 0)

    def test_a_recording(self) -> None:
        path = self.recording()
        known = speech.recorded(str(path), "abba")
        self.assertAlmostEqual(known["seconds"], 1.4, delta=0.01)
        self.assertIn("MBP", {one["viseme"] for one in known["track"]})
        by_ear = speech.recorded(path)
        shapes = [one["viseme"] for one in by_ear["track"] if one["viseme"] != "REST"]
        self.assertEqual((shapes[0], shapes[-1]), ("AA", "I"), by_ear["track"])
        path.unlink()
        with self.assertRaisesRegex(ValueError, "no sound file"):
            _ = speech.recorded(path)
        _ = path.write_bytes(b"not a sound")
        with self.assertRaisesRegex(ValueError, "no sound that can be read"):
            _ = speech.recorded(path)

    def until(self, state: str) -> dict[str, Any]:
        end = time.monotonic() + 30.0
        while (now := speech.recording())["state"] != state:
            self.assertLess(time.monotonic(), end, now)
            time.sleep(0.02)
        return now

    def test_the_microphone(self) -> None:
        with mock.patch.dict("os.environ", {FILE_VARIABLE: str(self.recording(3.0))}):
            self.assertEqual(speech.record()["state"], "OPENING")
            while self.until("RECORDING")["seconds"] < 0.6:
                time.sleep(0.02)
            self.assertGreater(speech.recording()["level"], 0.1)
            _ = speech.stop()
            done = self.until("DONE")
            self.assertTrue(Path(done["file"]).is_file())
            self.assertGreater(done["seconds"], 0.3)
            _ = speech.record()
            speech.cancel()
            self.assertEqual(speech.recording()["state"], "OFF")
        self.assertEqual(speech.stop()["state"], "OFF")


if __name__ == "__main__":
    sys.argv = [__file__, *(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])]
    unittest.main()
