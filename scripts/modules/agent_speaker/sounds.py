# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Written words as the sounds the model reads: eSpeak NG says how words are pronounced, in the International Phonetic
Alphabet, and what it writes is brought into the few signs the model was taught. Those rules are the ones of the
``misaki`` library (Apache-2.0) and of the model's own reader, for the texts it was taught with went through them.
"""

from __future__ import annotations

__all__ = ("ESPEAK", "Reader", "parts", "signs")

import ctypes
import os
import re
from collections.abc import Callable, Collection
from pathlib import Path

#: What eSpeak NG calls each language.
ESPEAK = {"en": "en-us", "de": "de", "es": "es", "fr": "fr", "it": "it", "pt": "pt-br", "nl": "nl", "sv": "sv", "da": "da",
          "fi": "fi", "ru": "ru", "tr": "tr", "hi": "hi", "ko": "ko", "sw": "sw"}
#: The most sounds the model is given at once: it was taught with no longer lines.
LONGEST = 350

_MARKS = r';:,.!?¡¿—…"«»“”(){}\[\]'
#: Marks between words, but not those in a number, a time or a web address.
_BREAK = re.compile(rf"(\s*(?!(?<=\w)[.,:]\w)[{_MARKS}][{_MARKS}\s]*)")
_ENGLISH = sorted({
    "ʔˌn\u0329": "ʔn", "ʔn\u0329": "ʔn", "a^ɪ": "I", "a^ʊ": "W", "d^ʒ": "ʤ", "e^ɪ": "A", "e": "A", "t^ʃ": "ʧ", "ɔ^ɪ": "Y", "ə^l": "ᵊl",
    "ʲo": "jo", "ʲə": "jə", "ʲ": "", "ɚ": "əɹ", "r": "ɹ", "x": "k", "ç": "k", "ɐ": "ə", "ɬ": "l", "\u0303": "",
}.items(), key=lambda pair: -len(pair[0]))
_ENGLISH_AFTER = (("o^ʊ", "O"), ("ɜːɹ", "ɜɹ"), ("ɜː", "ɜɹ"), ("ɪə", "iə"), ("ː", ""), ("o", "ɔ"), ("ɾ", "T"), ("ʔ", "t"), ("ɹɹ", "ɹ"))
_OTHERS = sorted({
    "a^ɪ": "I", "a^ʊ": "W", "d^z": "ʣ", "d^ʒ": "ʤ", "e^ɪ": "A", "o^ʊ": "O", "ə^ʊ": "Q", "s^s": "S", "t^s": "ʦ", "t^ʃ": "ʧ", "ɔ^ɪ": "Y",
}.items())
_FOLDED = (("\u2009", " "), ("\t", " "), ("«", ""), ("»", ""), ("‘", ""), ("’", ""), ("'", ""), ("~", ""), ("·", ""), ("#", ""), ("g", "ɡ"))
#: English short forms whose full stop ends no sentence, and prices, which are said the other way round.
_SHORT = re.compile(r"\b(Mr|Mrs|Ms|Dr|St|Prof|Jr|Sr|vs|Mt)\.(?=\s)")
_PRICE = re.compile(r"([$€£])\s?(\d+(?:,\d{3})*)(?:\.(\d\d))?\b")
_MONEY = {"$": "dollar", "€": "euro", "£": "pound"}
_HINDI = re.compile("[ड़ढ़]|[डढ]\u093c")
_SENTENCE = re.compile(r"(?<=[.!?…।])\s+")


#: Gives the sounds of a text that a voice speaks: a ``Reader``.
type Reads = Callable[[str, str], str]


class Reader:
    """eSpeak NG, which knows how words are pronounced."""

    def __init__(self, library: Path, data: Path) -> None:
        """
        :param library: Its shared library.
        :param data: Its ``espeak-ng-data`` folder.
        :raises RuntimeError: When it does not start.
        """
        self._library: ctypes.CDLL = ctypes.CDLL(str(library))
        say = self._library.espeak_TextToPhonemes
        say.restype, say.argtypes = ctypes.c_char_p, [ctypes.POINTER(ctypes.c_char_p), ctypes.c_int, ctypes.c_int]
        # On Windows it opens files by names of one byte a letter, which a person's own folder may not have: so from
        # within that folder.
        here = Path.cwd()
        os.chdir(data.parent)
        try:
            if self._library.espeak_Initialize(2, 0, b".", 0) <= 0:
                raise RuntimeError("eSpeak NG does not start")
            for voice in ESPEAK.values():  # each is read from its file once
                if self._library.espeak_SetVoiceByName(voice.encode()) != 0:
                    raise RuntimeError(f"eSpeak NG has no {voice}")
        finally:
            os.chdir(here)
        self._data: Path = data
        self._voice: str = ""

    def __call__(self, text: str, voice: str) -> str:
        """``text`` in the phonetic alphabet, the parts of a double sound tied by ``^``; without its marks."""
        if voice != self._voice:
            here = Path.cwd()
            os.chdir(self._data.parent)
            try:
                _ = self._library.espeak_SetVoiceByName(voice.encode())
            finally:
                os.chdir(here)
            self._voice = voice
        left = ctypes.c_char_p(text.encode())
        out: list[str] = []
        while left.value:
            # 1: the text is UTF-8. 2: the phonetic alphabet, and 0x80 with a tie, U+0361.
            said = self._library.espeak_TextToPhonemes(ctypes.byref(left), 1, 0x82 | 0x361 << 8)
            if said:
                out.append(said.decode("utf-8", "replace"))
        said = re.sub(r"\([a-z-]+\)", "", " ".join(out)).replace("\u0361", "^").replace("_", "").replace("\n", " ")
        return re.sub(r" {2,}", " ", said).strip()


def _spoken(reader: Reads, text: str, voice: str) -> str:
    """The sounds of a text, its marks where they were."""
    pieces = _BREAK.split(text)
    return "".join(piece if k % 2 else reader(piece, voice) if piece.strip() else piece for k, piece in enumerate(pieces)).strip()


def _price(found: re.Match[str]) -> str:
    large = _MONEY[found[1]]
    whole = f"{found[2]} {large}{'' if found[2] == '1' else 's'}"
    return whole if found[3] in (None, "00") else f"{whole} {int(found[3])}"


def signs(reader: Reads, text: str, language: str) -> str:
    """The signs of a text as the model was taught them, with stress and marks."""
    text = text.replace("\n", " ")
    if language == "hi":
        text = text.replace("।", ".").replace("॥", ".")
    if language == "en":
        text = _PRICE.sub(_price, text.replace("’", "'"))
        said = _spoken(reader, text, ESPEAK[language])
        for old, new in _ENGLISH:
            said = said.replace(old, new)
        said = re.sub(r"(\S)\u0329", r"ᵊ\1", said).replace("\u0329", "")
        for old, new in _ENGLISH_AFTER:
            said = said.replace(old, new)
        said = said.replace("^", "")
    else:
        text = text.replace("«", "“").replace("»", "”").replace("(", "«").replace(")", "»")
        said = _spoken(reader, text, ESPEAK[language])
        for old, new in _OTHERS:
            said = said.replace(old, new)
        said = said.replace("^", "").replace("-", "").replace("«", "(").replace("»", ")")
    for old, new in _FOLDED:
        said = said.replace(old, new)
    if language == "hi":
        said = re.sub(r"r\.(?=[^\s.,?!;:…])", "ɽ", said.replace("r.h", "ɽʰ"))
        if _HINDI.search(text):
            said = said.replace("r.", "ɽ")
    return said


def _wrapped(said: str) -> list[str]:
    """Signs that are too many, cut between words."""
    out: list[str] = []
    while len(said) > LONGEST:
        at = said.rfind(" ", 0, LONGEST)
        at = at if at > 0 else LONGEST
        out.append(said[:at])
        said = said[at:].strip()
    return [*out, said] if said else out


def parts(reader: Reads, text: str, language: str, known: Collection[str]) -> list[str]:
    """
    The signs of a text in parts the model can take, cut where sentences end.

    :param known: The signs the model knows; others are left out.
    """
    out: list[str] = []
    text = text.strip()
    if language == "en":
        text = _SHORT.sub(r"\1", text)  # before it is cut at the ends of sentences
    for sentence in _SENTENCE.split(text):
        for said in _wrapped("".join(sign for sign in signs(reader, sentence, language) if sign in known).strip()):
            if out and len(out[-1]) + 1 + len(said) <= LONGEST:
                out[-1] += " " + said
            else:
                out.append(said)
    return out
