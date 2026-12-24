# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Text to phonemes, and timed text to a viseme track: English words said as ARPAbet phonemes (a
list of common words, then letter-to-sound rules), and an aligner's timings shared among them.
"""

from __future__ import annotations

__all__ = (
    "ARPABET",
    "VISEMES",
    "VISEME_OF",
    "phonemes",
    "track_from_alignment",
)

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from .._numbers import finite, shown
from ._words import RULES, WORDS

#: The mouth shapes a track names. KS covers C, D, G, K, N, S, T, X, Y and Z.
VISEMES: tuple[str, ...] = ("REST", "AA", "E", "I", "O", "U", "MBP", "FV", "L", "WQ", "TH", "CH", "KS")

#: The 39 ARPAbet phonemes of the CMU dictionary (without stress marks).
ARPABET: tuple[str, ...] = (
    "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH", "EH", "ER", "EY", "F", "G", "HH", "IH",
    "IY", "JH", "K", "L", "M", "N", "NG", "OW", "OY", "P", "R", "S", "SH", "T", "TH", "UH", "UW", "V",
    "W", "Y", "Z", "ZH",
)

#: Each phoneme's viseme. HH has none of its own: it takes the next phoneme's (KS at a word's end).
VISEME_OF: dict[str, str] = {
    **dict.fromkeys(("AA", "AE", "AH", "AW", "AY"), "AA"),
    **dict.fromkeys(("EH", "ER", "EY"), "E"),
    **dict.fromkeys(("IH", "IY"), "I"),
    **dict.fromkeys(("AO", "OW", "OY"), "O"),
    **dict.fromkeys(("UH", "UW"), "U"),
    **dict.fromkeys(("M", "B", "P"), "MBP"),
    **dict.fromkeys(("F", "V"), "FV"),
    "L": "L",
    **dict.fromkeys(("W", "R"), "WQ"),
    **dict.fromkeys(("TH", "DH"), "TH"),
    **dict.fromkeys(("CH", "JH", "SH", "ZH"), "CH"),
    **dict.fromkeys(("K", "G", "D", "T", "N", "NG", "S", "Z", "Y"), "KS"),
}

#: Typical lengths (seconds) in running speech, for sharing a word's time among its phonemes.
_LENGTH: dict[str, float] = {
    "AA": 0.12, "AE": 0.12, "AH": 0.07, "AO": 0.12, "AW": 0.16, "AY": 0.16, "EH": 0.10, "ER": 0.11,
    "EY": 0.14, "IH": 0.07, "IY": 0.10, "OW": 0.14, "OY": 0.17, "UH": 0.07, "UW": 0.11,
    "B": 0.06, "CH": 0.10, "D": 0.05, "DH": 0.04, "F": 0.09, "G": 0.06, "HH": 0.06, "JH": 0.08,
    "K": 0.07, "L": 0.06, "M": 0.07, "N": 0.06, "NG": 0.07, "P": 0.08, "R": 0.06, "S": 0.10,
    "SH": 0.10, "T": 0.06, "TH": 0.08, "V": 0.06, "W": 0.06, "Y": 0.05, "Z": 0.08, "ZH": 0.08,
}

_REST_GAP = 0.12  # seconds: a pause this long or longer is a rest

# --------------------------------------------------------------------------------------------
# Letter-to-sound rules


@dataclass(frozen=True)
class _Rule:
    left: str
    match: str
    right: str
    phones: tuple[str, ...]


def _load_rules() -> dict[str, list[_Rule]]:
    rules: dict[str, list[_Rule]] = {}
    for line in RULES.strip("\n").split("\n"):
        left, match, right, phones = line.split("|")
        rules.setdefault(match[0], []).append(_Rule(left, match, right, tuple(phones.split())))
    return rules


def _load_words() -> dict[str, tuple[str, ...]]:
    out: dict[str, tuple[str, ...]] = {}
    for line in WORDS.strip().split("\n"):
        for entry in line.split("|"):
            word, *phones = entry.split()
            out[word] = tuple(phones)
    return out


_RULES = _load_rules()
_KNOWN = _load_words()
_VOWELS = frozenset("AEIOU")
_VOICED = frozenset("BDVGJLMNRWZ")


def _vowel(text: str, j: int) -> bool:
    """Whether ``text[j]`` is a vowel: A E I O U, or a Y after a consonant (crystal, system)."""
    if not 0 <= j < len(text):
        return False
    c = text[j]
    return c in _VOWELS or (c == "Y" and j > 0 and text[j - 1].isalpha() and text[j - 1] not in _VOWELS)


def _consonant_at(text: str, j: int) -> bool:
    return 0 <= j < len(text) and text[j].isalpha() and not _vowel(text, j)


def _left(pattern: str, text: str, j: int) -> bool:
    """Whether the text ending at ``j`` (going left) fits ``pattern``, read from its end."""
    for p in reversed(pattern):
        here = text[j] if j >= 0 else " "
        if p == " ":
            if here.isalpha():
                return False
            j -= 1
        elif p == "#":
            if not _vowel(text, j):
                return False
            while _vowel(text, j):
                j -= 1
        elif p == ":":
            while _consonant_at(text, j):
                j -= 1
        elif p == "^":
            if not _consonant_at(text, j):
                return False
            j -= 1
        elif p == ".":
            if here not in _VOICED:
                return False
            j -= 1
        elif p == "+":
            if here not in "EIY":
                return False
            j -= 1
        elif p in "&@":
            pairs, singles = ("CS", "SCGZXJ") if p == "&" else ("TCS", "TSRDLZNJ")
            if here == "H" and j >= 1 and text[j - 1] in pairs:
                j -= 2
            elif here in singles:
                j -= 1
            else:
                return False
        elif here != p:
            return False
        else:
            j -= 1
    return True


def _right(pattern: str, text: str, i: int) -> bool:
    """Whether the text from ``i`` on fits ``pattern``."""
    n = len(text)
    for p in pattern:
        here = text[i] if i < n else " "
        if p == " ":
            if here.isalpha():
                return False
            i += 1
        elif p == "#":
            if not _vowel(text, i):
                return False
            while _vowel(text, i):
                i += 1
        elif p == ":":
            while _consonant_at(text, i):
                i += 1
        elif p == "^":
            if not _consonant_at(text, i):
                return False
            i += 1
        elif p == ".":
            if here not in _VOICED:
                return False
            i += 1
        elif p == "+":
            if here not in "EIY":
                return False
            i += 1
        elif p == "%":  # a suffix: -ER, -E, -ES, -ED, -ING, -ELY
            if text.startswith("ING", i):
                i += 3
            elif here == "E":
                i += 3 if text.startswith("ELY", i) else 2 if text[i + 1:i + 2] in ("R", "S", "D") else 1
            else:
                return False
        elif p in "&@":
            pairs, singles = ("CS", "SCGZXJ") if p == "&" else ("TCS", "TSRDLZNJ")
            if here in pairs and text[i + 1:i + 2] == "H":
                i += 2
            elif here in singles:
                i += 1
            else:
                return False
        elif here != p:
            return False
        else:
            i += 1
    return True


#: A word's phonemes, each with the letters (start, end) that say it; None where not known.
_Spoken = list[tuple[str, tuple[int, int] | None]]


def _by_rules(word: str) -> _Spoken:
    """``word`` (letters only) through the rules: each phoneme with the letters that made it."""
    text = f" {word.upper()} "
    out: _Spoken = []
    i = 1
    while i < len(text) - 1:
        for rule in _RULES.get(text[i], ()):
            end = i + len(rule.match)
            if text.startswith(rule.match, i) and _left(rule.left, text, i - 1) and _right(rule.right, text, end):
                out += [(p, (i - 1, end - 1)) for p in rule.phones]
                if not rule.phones:
                    out.append(("", (i - 1, end - 1)))  # silent letters: kept for their time
                i = end
                break
        else:
            i += 1  # a letter no rule knows (none do not): skipped
    # A consonant said twice in a row (battle: T T) is said once; its letters join.
    merged: _Spoken = []
    for phone, span in out:
        if merged and phone and phone == merged[-1][0] and phone not in _VOWEL_PHONES and span and merged[-1][1]:
            merged[-1] = (phone, (merged[-1][1][0], span[1]))
        else:
            merged.append((phone, span))
    return merged


_VOWEL_PHONES = frozenset(("AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"))


def _short_closed(stem: str) -> bool:
    """Whether ``stem`` ends in one consonant after one vowel (hop, us): such a stem doubles it
    before -ed and -ing (hopped), so an undoubled form comes from the -e word (hoped: hope)."""
    vowels = "aeiou"
    return (len(stem) >= 2 and stem[-1] not in vowels + "wxy" and stem[-2] in vowels
            and (len(stem) == 2 or stem[-3] not in vowels))


def _inflected(word: str) -> tuple[str, ...] | None:
    """A common word's -s, -es, -ed or -ing form (friends, wanted, looking), else None."""
    for ending, stems in (("s", (1,)), ("es", (2,)), ("ed", (2, 1)), ("ing", (3,))):
        if not word.endswith(ending):
            continue
        for cut in stems:
            base = word[:-cut]
            plain = _KNOWN.get(base)
            with_e = _KNOWN.get(base + "e") if ending in ("ed", "ing") else None
            stem = with_e if with_e is not None and (plain is None or _short_closed(base)) else plain
            if stem is None or (ending == "es" and stem[-1] not in _SIBILANT):
                continue
            last = stem[-1]
            if ending in ("s", "es"):
                tail = ("IH", "Z") if last in _SIBILANT else ("S",) if last in _VOICELESS else ("Z",)
            elif ending == "ed":
                tail = ("IH", "D") if last in ("T", "D") else ("T",) if last in _VOICELESS | {"S", "SH", "CH"} else ("D",)
            else:
                tail = ("IH", "NG")
            return (*stem, *tail)
    return None


_SIBILANT = frozenset(("S", "Z", "SH", "ZH", "CH", "JH"))
_VOICELESS = frozenset(("P", "T", "K", "F", "TH"))
_ENDINGS = {"ll": ("L",), "re": ("R",), "ve": ("V",), "d": ("D",), "m": ("M",)}


def _say(word: str) -> _Spoken:
    """One word (letters and apostrophes): from the list of common words, else by the rules."""
    lower = word.lower().replace("\u2019", "'")  # typographic apostrophes, as LLM and TTS text writes them
    known = _KNOWN.get(lower) or _KNOWN.get(lower.replace("'", "")) or _inflected(lower)
    if known is not None:
        return [(p, None) for p in known]
    if "'" in lower:
        stem, _, ending = lower.rpartition("'")
        if ending == "t" and stem.endswith("n") and len(stem) > 1:  # -n't
            return [*_say(stem[:-1]), *((p, (len(stem) - 1, len(lower))) for p in ("AH", "N", "T"))]
        if ending == "s" or ending in _ENDINGS:  # -'s, -'ll, -'re, -'ve, -'d, -'m
            base = _say(stem)
            said = [p for p, _ in base if p]
            if ending == "s":
                last = said[-1] if said else ""
                tail = ("IH", "Z") if last in _SIBILANT else ("S",) if last in _VOICELESS else ("Z",)
            else:
                tail = _ENDINGS[ending]
            return [*base, *((p, (len(stem), len(lower))) for p in tail)]
        # Some other apostrophe: read without it (the letters' places no longer line up).
        return [(p, None) for p, _ in _by_rules(lower.replace("'", "")) if p]
    return _by_rules(lower)


_ONES = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
         "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen")
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_ORDINAL = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth",
            "twelve": "twelfth"}


def _number(n: int) -> list[str]:
    """``n`` (0 or more) in words."""
    if n < 20:
        return [_ONES[n]]
    if n < 100:
        return [_TENS[n // 10]] + ([_ONES[n % 10]] if n % 10 else [])
    if n < 1000:
        return [_ONES[n // 100], "hundred"] + (_number(n % 100) if n % 100 else [])
    for size, word in ((10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")):
        if n >= size and n // size < 1000:
            return _number(n // size) + [word] + (_number(n % size) if n % size else [])
    return [_ONES[int(d)] for d in str(n)]  # too long to read as a number: digit by digit


def _spell(token: str) -> list[str]:
    """A number token (``1,024``, ``3.5``, ``21st``) in words."""
    match = re.fullmatch(r"([\d,]+)(?:\.(\d+))?(st|nd|rd|th)?", token.lower())
    if match is None:
        return [_ONES[int(d)] for d in token if d.isdigit()]
    whole, fraction, ordinal = match.groups()
    words = _number(int(whole.replace(",", "") or "0"))
    if fraction:
        words += ["point", *(_ONES[int(d)] for d in fraction)]
    elif ordinal:
        last = words[-1]
        words[-1] = _ORDINAL.get(last) or (last[:-1] + "ieth" if last.endswith("y") else last + "th")
    return words


_TOKEN = re.compile(r"\d[\d,]*(?:\.\d+)?(?:st|nd|rd|th)?|[A-Za-z]+(?:['\u2019][A-Za-z]+)*", re.IGNORECASE)


@dataclass
class _Word:
    start: int  # the token's characters in the text
    end: int
    said: list[_Spoken]  # one or more spoken words (a number may be several)


def _tokens(text: str) -> list[_Word]:
    out: list[_Word] = []
    for match in _TOKEN.finditer(text):
        token = match.group(0)
        if token[0].isdigit():
            said: list[_Spoken] = [[(p, None) for p, _ in _say(word)] for word in _spell(token)]
        else:
            said = [_say(token)]
        out.append(_Word(match.start(), match.end(), said))
    return out


def phonemes(text: str) -> list[list[str]]:
    """
    English ``text`` as ARPAbet phonemes (``ARPABET``, CMU dictionary symbols without stress
    marks), a list per word. Common words (about 300, with the numbers and contractions) are
    looked up; others are read by letter-to-sound rules (the US Naval Research Laboratory's,
    some 300), right for most regular spellings and wrong for many irregular ones. Numbers
    are spelled out ("42": forty two; "3.5": three point five; "21st": twenty first), a word
    each. Punctuation is skipped.

    :raises TypeError: For text that is not a string.
    """
    given = cast(object, text)  # MCP callers send any JSON type
    if not isinstance(given, str):
        raise TypeError(f"text must be a string, not {type(given).__name__}")
    return [[p for p, _ in spoken if p] for word in _tokens(text) for spoken in word.said]


# --------------------------------------------------------------------------------------------
# Timed text


@dataclass
class _Timed:
    start: float
    end: float
    phone: str


def _share(phones: Sequence[str], start: float, end: float) -> list[_Timed]:
    """``phones`` over ``start`` to ``end``, each its share by typical length."""
    lengths = [_LENGTH[p] for p in phones]
    total = sum(lengths)
    out: list[_Timed] = []
    at = start
    for phone, length in zip(phones, lengths, strict=True):
        step = (end - start) * length / total
        out.append(_Timed(at, at + step, phone))
        at += step
    if out:
        out[-1].end = end
    return out


def _word_timing(spoken: _Spoken, start: float, end: float, chars: Sequence[tuple[float, float]] | None) -> list[_Timed]:
    """A spoken word's phonemes timed: by their letters' times where known, else by sharing."""
    phones = [p for p, _ in spoken if p]
    if not phones:
        return []
    spans = [span for _, span in spoken]
    if chars is None or any(span is None for span in spans):
        return _share(phones, start, end)
    # The phonemes a rule made from the same letters share those letters' time.
    groups: list[tuple[list[str], tuple[int, int]]] = []
    for phone, span in spoken:
        assert span is not None
        if not groups or groups[-1][1] != span:
            groups.append(([], span))
        if phone:
            groups[-1][0].append(phone)
    out: list[_Timed] = []
    carry: float | None = None  # silent letters before any sound: their time goes to the next
    for said, (first, last) in groups:
        a, b = chars[first][0], chars[last - 1][1]
        if not said:
            if out:
                out[-1].end = max(out[-1].end, b)  # silent letters after a sound: lengthen it
            elif carry is None:
                carry = a
            continue
        out += _share(said, carry if carry is not None else a, b)
        carry = None
    return out


def _number_field(value: object, arg: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not finite(value):
        raise ValueError(f"{arg} must be a finite number of seconds, not {shown(value)}")
    return float(value)


def _words_of(alignment: object) -> list[tuple[str, float, float, list[tuple[float, float]] | None]]:
    """(text, start, end, per-letter times or None) for each word of either alignment form."""
    if isinstance(alignment, Mapping):
        found = cast("Mapping[str, Any]", alignment)
        keys = ("characters", "character_start_times_seconds", "character_end_times_seconds")
        missing = [k for k in keys if k not in found]
        if missing:
            raise ValueError(f"alignment: a character alignment needs {', '.join(missing)}")
        letters, starts, ends = (found[k] for k in keys)
        if not all(isinstance(v, Sequence) and not isinstance(v, str) for v in (letters, starts, ends)):
            raise ValueError("alignment: characters and their start and end times must be lists")
        if not len(letters) == len(starts) == len(ends):
            raise ValueError(f"alignment: {len(letters)} characters but {len(starts)} start and {len(ends)} end times")
        times: list[tuple[float, float]] = []
        for k, (letter, a, b) in enumerate(zip(letters, starts, ends, strict=True)):
            if not isinstance(letter, str):
                raise TypeError(f"alignment: characters[{k}] must be a string, not {letter!r}")
            first = _number_field(a, f"alignment: character_start_times_seconds[{k}]")
            last = _number_field(b, f"alignment: character_end_times_seconds[{k}]")
            if last < first:
                raise ValueError(f"alignment: character {k} ({letter!r}) ends at {last:g} s, before it starts at {first:g} s")
            times.append((first, last))
        text = "".join(letter[:1] or " " for letter in letters)
        out: list[tuple[str, float, float, list[tuple[float, float]] | None]] = []
        for match in _TOKEN.finditer(text):
            span = times[match.start():match.end()]
            out.append((match.group(0), span[0][0], span[-1][1], span))
        return out
    if isinstance(alignment, Sequence) and not isinstance(alignment, (str, bytes)):
        out = []
        for k, item in enumerate(alignment):
            if not isinstance(item, Mapping):
                raise TypeError(f"alignment[{k}] must be a dict with a word, start and end, not {item!r}")
            entry = cast("Mapping[str, Any]", item)
            if "word" not in entry:
                raise ValueError(f"alignment[{k}] has no word (it needs word, start and end): {item!r}")
            if not isinstance(entry["word"], str):
                raise TypeError(f"alignment[{k}].word must be a string, not {entry['word']!r}")
            first = _number_field(entry.get("start"), f"alignment[{k}].start")
            last = _number_field(entry.get("end"), f"alignment[{k}].end")
            if last < first:
                raise ValueError(f"alignment[{k}] ends at {last:g} s, before it starts at {first:g} s")
            out.append((str(entry["word"]), first, last, None))
        return sorted(out, key=lambda w: w[1])
    raise TypeError("alignment must be a character alignment (characters, character_start_times_seconds, "
                    f"character_end_times_seconds) or a list of words with start and end, not {type(alignment).__name__}")


def _visemes(timed: list[_Timed]) -> list[str]:
    """Each phoneme's viseme; HH takes the next one's (KS when it ends a word)."""
    out = [VISEME_OF.get(t.phone, "") for t in timed]
    for k in range(len(out) - 1, -1, -1):
        if not out[k]:
            out[k] = out[k + 1] if k + 1 < len(out) else "KS"
    return out


def track_from_alignment(alignment: Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """
    A viseme track from timed text: ``[{"start", "end", "viseme", "phoneme"}]`` (seconds, sorted,
    end to end), for ``key``. ``alignment`` is either

    * ElevenLabs' character alignment (``characters``, ``character_start_times_seconds``,
      ``character_end_times_seconds``): each phoneme gets the time of the letters that say it
      (shared by typical length when several letters say several phonemes, and per word for the
      common words, which are looked up whole); or
    * a list of words, ``[{"word", "start", "end"}]``: each word's time is shared among its
      phonemes by their typical lengths.

    Phonemes come from ``phonemes``. A pause of 0.12 s or more is a REST (phoneme ``""``); a
    shorter one is taken up by the phoneme before it.

    :raises TypeError: For an alignment of neither form.
    :raises ValueError: For missing fields, lists of different lengths, or times that are not
        numbers or end before they start (each naming the place).
    """
    timed: list[_Timed] = []
    visemes: list[str] = []
    for text, start, end, chars in _words_of(alignment):
        words = _tokens(text)
        if not words:
            continue
        if chars is not None and len(words) == 1 and len(words[0].said) == 1:
            phones = _word_timing(words[0].said[0], start, end, chars)
        else:  # a word list's entry (it may hold several words), or a number
            said = [p for word in words for spoken in word.said for p, _ in spoken if p]
            phones = _share(said, start, end) if said else []
        timed += phones
        visemes += _visemes(phones)
    out: list[dict[str, Any]] = []
    for t, viseme in zip(timed, visemes, strict=True):
        before = out[-1]["end"] if out else 0.0
        if t.start - before >= _REST_GAP:
            out.append({"start": before, "end": t.start, "viseme": "REST", "phoneme": ""})
        elif out and t.start > before:
            out[-1]["end"] = t.start
        start = max(t.start, before) if out else t.start
        out.append({"start": start, "end": max(t.end, start), "viseme": viseme, "phoneme": t.phone})
    return out
