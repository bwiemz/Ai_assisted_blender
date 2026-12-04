# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""``agent.lipsync``: phonemes from text, viseme tracks from timed text and from audio, and keys
on a head's ARKit shapes."""

import math
import struct
import sys
import tempfile
import unittest
import wave
from itertools import pairwise
from pathlib import Path
from typing import Any, override
from unittest import mock

import bpy
import numpy as np
from agent import lipsync
from agent.retopo import anime_head
from agent.rig import add_arkit_shapes

#: Fifty words of running dialogue (common words come round often, as in speech), and fifty
#: distinct, less common words of the kind a game's dialogue has, with their CMU dictionary
#: pronunciations (stress marks dropped; "|" separates the variants CMU lists).
PASSAGE = ("Listen, we have to leave before the storm reaches the village. Take the lantern and follow me down "
           "to the river. If anyone asks where we went, tell them we were looking for my brother. I will be back "
           "before morning, I promise. Go, and keep the old sword close.")
SAID: dict[str, str] = {
    "listen": "L IH S AH N", "we": "W IY", "have": "HH AE V", "to": "T UW", "leave": "L IY V",
    "before": "B IH F AO R", "the": "DH AH|DH IY", "storm": "S T AO R M", "reaches": "R IY CH AH Z|R IY CH IH Z",
    "village": "V IH L AH JH|V IH L IH JH", "take": "T EY K", "lantern": "L AE N T ER N", "and": "AH N D|AE N D",
    "follow": "F AA L OW", "me": "M IY", "down": "D AW N", "river": "R IH V ER", "if": "IH F",
    "anyone": "EH N IY W AH N", "asks": "AE S K S", "where": "W EH R|HH W EH R", "went": "W EH N T",
    "tell": "T EH L", "them": "DH EH M|DH AH M", "were": "W ER", "looking": "L UH K IH NG", "for": "F AO R|F ER",
    "my": "M AY", "brother": "B R AH DH ER", "i": "AY", "will": "W IH L", "be": "B IY", "back": "B AE K",
    "morning": "M AO R N IH NG", "promise": "P R AA M AH S|P R AA M IH S", "go": "G OW", "keep": "K IY P",
    "old": "OW L D", "sword": "S AO R D", "close": "K L OW S|K L OW Z",
}
REFERENCE: dict[str, str] = {
    "we": "W IY", "have": "HH AE V", "leave": "L IY V", "storm": "S T AO R M",
    "mountain": "M AW N T AH N", "keep": "K IY P", "sword": "S AO R D", "close": "K L OW S|K L OW Z",
    "follow": "F AA L OW", "river": "R IH V ER", "until": "AH N T IH L", "old": "OW L D",
    "tower": "T AW ER", "nobody": "N OW B AA D IY", "knows": "N OW Z", "waits": "W EY T S",
    "inside": "IH N S AY D", "stars": "S T AA R Z", "guide": "G AY D", "home": "HH OW M",
    "tonight": "T AH N AY T", "remember": "R IH M EH M B ER", "every": "EH V ER IY|EH V R IY",
    "light": "L AY T", "fades": "F EY D Z", "carry": "K AE R IY|K EH R IY", "lantern": "L AE N T ER N",
    "carefully": "K EH R F AH L IY", "friends": "F R EH N D Z", "shadow": "SH AE D OW",
    "dragon": "D R AE G AH N", "castle": "K AE S AH L", "forest": "F AO R AH S T|F AO R IH S T",
    "quickly": "K W IH K L IY", "strange": "S T R EY N JH", "silver": "S IH L V ER",
    "broken": "B R OW K AH N", "window": "W IH N D OW", "garden": "G AA R D AH N",
    "winter": "W IH N T ER", "morning": "M AO R N IH NG", "battle": "B AE T AH L",
    "secret": "S IY K R AH T|S IY K R IH T", "ready": "R EH D IY", "promise": "P R AA M AH S|P R AA M IH S",
    "danger": "D EY N JH ER", "hunter": "HH AH N T ER", "thunder": "TH AH N D ER",
    "spirit": "S P IH R AH T|S P IH R IH T", "crystal": "K R IH S T AH L",
}

RATE = 16000


def characters(spans: list[tuple[str, float, float]]) -> dict[str, list[Any]]:
    """An ElevenLabs character alignment."""
    return {"characters": [c for c, _, _ in spans],
            "character_start_times_seconds": [a for _, a, _ in spans],
            "character_end_times_seconds": [b for _, _, b in spans]}


#: "mama papa": each m and p 80 ms, each a 140 ms, and a 0.3 s pause.
MAMA_PAPA = characters([("m", 0.0, 0.08), ("a", 0.08, 0.22), ("m", 0.22, 0.30), ("a", 0.30, 0.44),
                        (" ", 0.44, 0.74),
                        ("p", 0.74, 0.82), ("a", 0.82, 0.96), ("p", 0.96, 1.04), ("a", 1.04, 1.18)])


def resonate(x: np.ndarray, frequency: float, bandwidth: float) -> np.ndarray:
    """``x`` through a two-pole resonator (Klatt's), unit gain at 0 Hz."""
    t = 1.0 / RATE
    c = -math.exp(-2.0 * math.pi * bandwidth * t)
    b = 2.0 * math.exp(-math.pi * bandwidth * t) * math.cos(2.0 * math.pi * frequency * t)
    a = 1.0 - b - c
    y = np.zeros_like(x)
    y1 = y2 = 0.0
    for n, value in enumerate(x.tolist()):
        y0 = a * value + b * y1 + c * y2
        y[n] = y0
        y1, y2 = y0, y1
    return y


def vowel(f1: float, f2: float, f3: float, seconds: float) -> np.ndarray:
    """A 120 Hz pulse train through three formant resonators."""
    x = np.zeros(round(seconds * RATE))
    x[::round(RATE / 120.0)] = 1.0
    for frequency, bandwidth in ((f1, 80.0), (f2, 90.0), (f3, 120.0)):
        x = resonate(x, frequency, bandwidth)
    return x / np.abs(x).max()


def silence(seconds: float) -> np.ndarray:
    return np.zeros(round(seconds * RATE))


A, I, U = (700.0, 1220.0, 2600.0), (270.0, 2290.0, 3010.0), (300.0, 870.0, 2240.0)


def speech() -> np.ndarray:
    """/a/ /i/ /u/ /a/ /a/: 300 ms each, 150 ms of silence between, and 50 between the last two."""
    parts = [vowel(*A, 0.3), silence(0.15), vowel(*I, 0.3), silence(0.15), vowel(*U, 0.3), silence(0.15),
             vowel(*A, 0.3), silence(0.05), vowel(*A, 0.3)]
    return 0.5 * np.concatenate(parts)


def write_wav(path: Path, samples: np.ndarray, *, width: int = 2, channels: int = 1, floating: bool = False) -> Path:
    """``samples`` (-1..1) as a WAV: PCM of ``width`` bytes, or 32-bit float."""
    data = np.repeat(samples[:, None], channels, axis=1).reshape(-1)
    if floating:
        payload = data.astype("<f4").tobytes()
        fmt = struct.pack("<HHIIHH", 3, channels, RATE, RATE * channels * 4, channels * 4, 32)
        riff = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(payload)) + payload
        path.write_bytes(b"RIFF" + struct.pack("<I", len(riff)) + riff)
        return path
    whole = np.round(data * (2 ** (8 * width - 1) - 1)).astype("<i4")
    payload = b"".join(int(v).to_bytes(4, "little", signed=True)[:width] for v in whole.tolist())
    with wave.open(str(path), "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(width)
        out.setframerate(RATE)
        out.writeframes(payload)
    return path


def visemes(track: list[dict[str, Any]]) -> list[str]:
    """The track's visemes, repeats merged."""
    out: list[str] = []
    for interval in track:
        if not out or out[-1] != interval["viseme"]:
            out.append(interval["viseme"])
    return out


class PhonemeTest(unittest.TestCase):
    def test_phonemes_known_words(self) -> None:
        self.assertEqual(lipsync.phonemes("hello"), [["HH", "AH", "L", "OW"]])
        self.assertEqual(lipsync.phonemes("Hello, world!"), [["HH", "AH", "L", "OW"], ["W", "ER", "L", "D"]])
        self.assertEqual(lipsync.phonemes("42"), [["F", "AO", "R", "T", "IY"], ["T", "UW"]])
        self.assertEqual(lipsync.phonemes(""), [])

        def right(word: str, phones: list[str], reference: dict[str, str]) -> bool:
            return phones in [variant.split() for variant in reference[word].split("|")]

        # Running speech, as the rules' 90 % was measured: 50 words, at least 45 right.
        words = [w.lower() for w in PASSAGE.replace(",", " ").replace(".", " ").split()]
        said = lipsync.phonemes(PASSAGE)
        self.assertEqual(len(words), 50)
        self.assertEqual(len(said), 50)
        missed = [(w, p) for w, p in zip(words, said, strict=True) if not right(w, p, SAID)]
        self.assertLessEqual(len(missed), 5, missed)
        # Less common words lean on the letter-to-sound rules: 40 of 50 (irregular spellings such
        # as sword, river and promise are beyond them).
        self.assertEqual(len(REFERENCE), 50)
        wrong = {w: lipsync.phonemes(w)[0] for w in REFERENCE if not right(w, lipsync.phonemes(w)[0], REFERENCE)}
        self.assertLessEqual(len(wrong), 10, wrong)
        for phones in lipsync.phonemes("the quick brown fox jumps over the lazy dog's xylophone"):
            self.assertTrue(phones)
            self.assertTrue(all(p in lipsync.ARPABET for p in phones), phones)

    def test_an_ed_or_ing_form_of_an_e_word(self) -> None:
        # "us" is a word too, but a stem like it (one vowel, one consonant) doubles that consonant
        # before -ed and -ing (hop, hopped): an undoubled form is the -e word's (hope, hoped).
        self.assertEqual(lipsync.phonemes("used using"), [["Y", "UW", "Z", "D"], ["Y", "UW", "Z", "IH", "NG"]])
        g2p = sys.modules["agent.lipsync.g2p"]
        known = {"hop": ("HH", "AA", "P"), "hope": ("HH", "OW", "P"), "wait": ("W", "EY", "T")}
        with mock.patch.dict(g2p._KNOWN, known):
            self.assertEqual(g2p._inflected("hoped"), ("HH", "OW", "P", "T"))
            self.assertEqual(g2p._inflected("hoping"), ("HH", "OW", "P", "IH", "NG"))
            self.assertEqual(g2p._inflected("waited"), ("W", "EY", "T", "IH", "D"))

    def test_curly_apostrophes(self) -> None:
        # LLM and TTS text writes contractions with U+2019; they read as with a straight apostrophe.
        for word in ("don\u2019t", "it\u2019s", "we\u2019ll", "I\u2019m"):
            self.assertEqual(lipsync.phonemes(word), lipsync.phonemes(word.replace("\u2019", "'")), word)
        self.assertEqual(lipsync.phonemes("don\u2019t go"), [["D", "OW", "N", "T"], ["G", "OW"]])

        def alignment(text: str) -> dict[str, Any]:
            return {"characters": list(text), "character_start_times_seconds": [0.1 * k for k in range(len(text))],
                    "character_end_times_seconds": [0.1 * (k + 1) for k in range(len(text))]}

        self.assertEqual(lipsync.track_from_alignment(alignment("don\u2019t go")),
                         lipsync.track_from_alignment(alignment("don't go")))

    def test_track_from_alignment(self) -> None:
        track = lipsync.track_from_alignment(MAMA_PAPA)
        self.assertEqual([t["start"] for t in track], sorted(t["start"] for t in track))
        closed = [t for t in track if t["viseme"] == "MBP"]
        self.assertEqual(len(closed), 4, track)
        for interval, (start, end) in zip(closed, ((0.0, 0.08), (0.22, 0.30), (0.74, 0.82), (0.96, 1.04)), strict=True):
            self.assertAlmostEqual(interval["start"], start, delta=0.01)
            self.assertAlmostEqual(interval["end"], end, delta=0.01)
        self.assertEqual(visemes(track), ["MBP", "AA", "MBP", "AA", "REST", "MBP", "AA", "MBP", "AA"])
        rest = next(t for t in track if t["viseme"] == "REST")
        self.assertAlmostEqual(rest["start"], 0.44, delta=0.01)
        self.assertAlmostEqual(rest["end"], 0.74, delta=0.01)
        # A word list shares each word's time among its phonemes, and a short gap is no rest.
        words = lipsync.track_from_alignment([{"word": "mama", "start": 0.0, "end": 0.4},
                                              {"word": "papa", "start": 0.45, "end": 0.9}])
        self.assertEqual(visemes(words), ["MBP", "AA", "MBP", "AA", "MBP", "AA", "MBP", "AA"])
        self.assertAlmostEqual(words[0]["start"], 0.0)
        self.assertAlmostEqual(words[-1]["end"], 0.9)
        self.assertTrue(all(t["end"] > t["start"] for t in words), words)

    def test_track_from_alignment_bad_input(self) -> None:
        bad: list[Any] = [
            {"characters": ["a"], "character_start_times_seconds": [0.0], "character_end_times_seconds": []},
            {"characters": ["a"], "character_start_times_seconds": [0.2], "character_end_times_seconds": [0.1]},
            [{"word": "a", "start": "soon", "end": 1.0}],
            [{"word": "a", "start": 10**400, "end": 1.0}],  # an int past the float range
            [{"text": "a", "start": 0.0, "end": 1.0}],
        ]
        for value in bad:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "alignment"):
                lipsync.track_from_alignment(value)
        with self.assertRaisesRegex(TypeError, "alignment"):
            lipsync.track_from_alignment("mama")  # pyright: ignore[reportArgumentType]
        with self.assertRaisesRegex(TypeError, "text"):
            lipsync.phonemes(5)  # pyright: ignore[reportArgumentType]


class AudioTest(unittest.TestCase):
    def test_track_from_audio_vowels(self) -> None:
        want = ["AA", "REST", "I", "REST", "U", "REST", "AA", "MBP", "AA"]
        with tempfile.TemporaryDirectory() as folder:
            samples = speech()
            formats: list[tuple[str, dict[str, Any]]] = [
                ("pcm16", {}), ("pcm24 stereo", {"width": 3, "channels": 2}), ("pcm32", {"width": 4}),
                ("float", {"floating": True})]
            for label, options in formats:
                with self.subTest(label):
                    path = write_wav(Path(folder) / f"{label}.wav", samples, **options)
                    track = lipsync.track_from_audio(path)
                    self.assertEqual(visemes(track), want, track)
                    middle = next(t for t in track if t["viseme"] == "I")
                    self.assertAlmostEqual(middle["start"], 0.45, delta=0.04)
                    self.assertAlmostEqual(middle["end"], 0.75, delta=0.04)
                    closed = next(t for t in track if t["viseme"] == "MBP")
                    self.assertGreater(closed["start"], 1.65 - 0.04)
                    self.assertLess(closed["end"], 1.70 + 0.04)
            with self.assertRaisesRegex(ValueError, "filepath"):
                lipsync.track_from_audio(Path(folder) / "missing.wav")

    def test_silence_and_dither_rest_and_a_blip_is_too_short(self) -> None:
        rng = np.random.default_rng(0)
        cases = {"digital": silence(0.5), "dither": rng.integers(-1, 2, round(0.5 * RATE)) / 32767.0}
        with tempfile.TemporaryDirectory() as folder:
            for label, samples in cases.items():
                with self.subTest(label):
                    track = lipsync.track_from_audio(write_wav(Path(folder) / f"{label}.wav", samples))
                    self.assertEqual(visemes(track), ["REST"], track)
                    self.assertAlmostEqual(track[-1]["end"], 0.5)
            # Under one 25 ms analysis frame: nothing to tell.
            self.assertEqual(lipsync.track_from_audio(write_wav(Path(folder) / "blip.wav", 0.5 * vowel(*A, 0.02))), [])
            (Path(folder) / "not.wav").write_bytes(b"not a wav file")
            with self.assertRaisesRegex(ValueError, "filepath"):
                lipsync.track_from_audio(Path(folder) / "not.wav")


class KeyTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 24

    @staticmethod
    def channelbag(head: bpy.types.Object) -> Any:
        from bpy_extras import anim_utils

        mesh: Any = head.data
        animation = mesh.shape_keys.animation_data
        return anim_utils.action_get_channelbag_for_slot(animation.action, animation.action_slot)

    def curve(self, head: bpy.types.Object, shape: str) -> Any:
        found = self.channelbag(head).fcurves.find(f'key_blocks["{shape}"].value')
        self.assertIsNotNone(found, shape)
        return found

    def test_key_on_arkit_head(self) -> None:
        head = anime_head()
        add_arkit_shapes(head)
        track = lipsync.track_from_alignment(MAMA_PAPA)
        with tempfile.TemporaryDirectory() as folder:
            sound = write_wav(Path(folder) / "voice.wav", speech())
            result = lipsync.key(head, track, start_frame=10, sound=str(sound))
        self.assertEqual(set(result), {"frames", "shapes", "visemes", "keys"})
        # The mouth forms up to ``smoothing`` (0.05 s, 1.2 frames) before the sound starts.
        self.assertEqual(result["frames"][0], 10 + math.floor(-0.05 * 24))
        self.assertIn("jawOpen", result["shapes"])
        self.assertEqual(result["visemes"], len([t for t in track if t["viseme"] != "REST"]))
        strips = bpy.context.scene.sequence_editor.strips
        self.assertEqual([(s.type, s.frame_start) for s in strips], [("SOUND", 10.0)])

        def at(curve: Any, seconds: float) -> float:
            return float(curve.evaluate(10 + seconds * 24.0))

        jaw, close = self.curve(head, "jawOpen"), self.curve(head, "mouthClose")
        mapped = lipsync.ARKIT_VISEMES["MBP"]["mouthClose"]
        closed = [t for t in track if t["viseme"] == "MBP"]
        for interval in closed:
            centre = (interval["start"] + interval["end"]) / 2.0
            self.assertGreaterEqual(at(close, centre), 0.9 * mapped, interval)
        # Between two lip closures the jaw peaks inside the open vowel.
        for before, after in pairwise(closed):
            first, last = (before["start"] + before["end"]) / 2.0, (after["start"] + after["end"]) / 2.0
            times = np.linspace(first, last, 200)
            top = float(times[int(np.argmax([at(jaw, t) for t in times]))])
            opens = [t for t in track if t["viseme"] == "AA" and t["start"] <= top <= t["end"]]
            self.assertTrue(opens, (top, before, after))
        values = [p.co.y for c in self.channelbag(head).fcurves for p in c.keyframe_points]
        self.assertEqual(len(values), result["keys"])
        self.assertTrue(all(0.0 <= v <= 1.0 for v in values))
        self.assertLess(result["keys"], len(result["shapes"]) * (result["frames"][1] - result["frames"][0] + 1),
                        "flat stretches are not keyed every frame")

    def test_mouth_closes_after_the_track(self) -> None:
        # However strong the shapes, the last key of every curve is 0: the mouth rests after the line.
        head = anime_head()
        add_arkit_shapes(head)
        track = [{"start": 0.0, "end": 1.0, "viseme": "WQ"}]
        cases: list[dict[str, Any]] = [{"intensity": 2.0}, {"intensity": 1.5, "fps": 60.0},
                                       {"mapping": {"WQ": {"jawOpen": 1.0, "mouthPucker": 1.0}}}]
        for options in cases:
            with self.subTest(options=repr(options)):
                result = lipsync.key(head, track, **options)
                for curve in self.channelbag(head).fcurves:
                    last = curve.keyframe_points[-1]
                    self.assertEqual(last.co.x, result["frames"][1], curve.data_path)
                    self.assertAlmostEqual(last.co.y, 0.0, places=6, msg=curve.data_path)

    def test_a_failed_assignment_plays_the_old_action_again(self) -> None:
        head = anime_head()
        add_arkit_shapes(head)
        track = [{"start": 0.0, "end": 0.5, "viseme": "AA"}]
        mesh: Any = head.data
        owner = mesh.shape_keys
        keys = sys.modules["agent.lipsync.keys"]

        def refused(target: Any, action: bpy.types.Action, _slot: Any) -> None:
            animation = target.animation_data or target.animation_data_create()
            animation.action = action
            raise RuntimeError("slot refused")

        actions = len(bpy.data.actions)
        with mock.patch.object(keys, "_play", refused), self.assertRaisesRegex(RuntimeError, "slot refused"):
            lipsync.key(head, track)
        self.assertIsNone(owner.animation_data, "no animation data is left behind")
        self.assertEqual(len(bpy.data.actions), actions)
        lipsync.key(head, track)
        playing, slot = owner.animation_data.action, owner.animation_data.action_slot
        with mock.patch.object(keys, "_play", refused), self.assertRaises(RuntimeError):
            lipsync.key(head, track)
        self.assertEqual((owner.animation_data.action, owner.animation_data.action_slot), (playing, slot))
        self.assertEqual(len(bpy.data.actions), actions + 1)

    def test_a_failed_undo_keeps_the_calls_error(self) -> None:
        """When putting back the animation fails too, the call's own error is raised, with a note
        saying so, and the sound strip, sequence editor and action still go."""
        head = anime_head()
        add_arkit_shapes(head)
        track = [{"start": 0.0, "end": 0.5, "viseme": "AA"}]
        keys = sys.modules["agent.lipsync.keys"]

        def refused(*_args: Any) -> None:
            raise RuntimeError("slot refused")

        def stuck(*_args: Any) -> None:
            raise RuntimeError("replay stuck")

        scene = bpy.context.scene
        scene.sequence_editor_clear()  # so the call makes one, to undo with the rest
        actions = len(bpy.data.actions)
        with tempfile.TemporaryDirectory() as folder:
            sound = write_wav(Path(folder) / "voice.wav", speech())
            with mock.patch.object(keys, "_play", refused), mock.patch.object(keys, "_replay", stuck), \
                    self.assertRaisesRegex(RuntimeError, "slot refused") as caught:
                lipsync.key(head, track, sound=str(sound))
        self.assertIn("replay stuck", "\n".join(getattr(caught.exception, "__notes__", [])))
        self.assertIsNone(scene.sequence_editor, "the sound strip and the editor made for it are removed")
        self.assertEqual(len(bpy.data.actions), actions, "the action is removed")

    def test_key_documents_its_arguments(self) -> None:
        doc = lipsync.key.__doc__ or ""
        for name in ("obj", "track", "start_frame", "fps", "intensity", "smoothing", "min_hold", "mapping", "sound"):
            self.assertIn(f":param {name}:", doc)
        head = anime_head()
        add_arkit_shapes(head)
        track = [{"start": 0.0, "end": 0.5, "viseme": "AA"}]
        for name in ("intensity", "smoothing", "min_hold", "fps"):
            with self.subTest(name), self.assertRaisesRegex(TypeError, name):
                lipsync.key(head, track, **{name: "1"})  # pyright: ignore[reportArgumentType]

    def test_missing_shapes_raise(self) -> None:
        head = anime_head()
        add_arkit_shapes(head, only=["jawOpen"])
        actions = len(bpy.data.actions)
        track = lipsync.track_from_alignment(MAMA_PAPA)
        with self.assertRaisesRegex(ValueError, "mouthClose") as caught:
            lipsync.key(head, track)
        self.assertIn("mouthPressLeft", str(caught.exception))
        self.assertNotIn("jawOpen", str(caught.exception))
        self.assertEqual(len(bpy.data.actions), actions)
        # A custom mapping needs only its own shapes.
        result = lipsync.key(head, track, mapping={"AA": {"jawOpen": 0.6}})
        self.assertEqual(result["shapes"], ["jawOpen"])
        with self.assertRaisesRegex(TypeError, "obj"):
            lipsync.key(bpy.data.objects.new("Empty", None), track)
        for name, value in (("smoothing", -1.0), ("intensity", 0.0), ("intensity", 10**400), ("fps", 0.0),
                            ("start_frame", 10**400)):
            options: dict[str, Any] = {name: value}
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                lipsync.key(head, track, **options)
        with self.assertRaisesRegex(ValueError, "track"):
            lipsync.key(head, [{"start": 0.0, "end": 0.1, "viseme": "BLAH"}])


if __name__ == "__main__":
    unittest.main()
