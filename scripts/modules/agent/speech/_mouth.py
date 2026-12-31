# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Sounds of the phonetic alphabet, as the speaker says them, as the mouth's shapes (``agent.lipsync``'s visemes)."""

from __future__ import annotations

__all__ = ("track",)

from collections.abc import Sequence
from typing import Any

#: What a sign looks like on the lips. Two shapes: it goes from one to the other.
_SHAPES: dict[str, tuple[str, ...]] = {
    **dict.fromkeys("aɑɐʌæɒ", ("AA",)),
    **dict.fromkeys("eɛəɜɘᵊœøɚɝ", ("E",)),
    **dict.fromkeys("iɪɨᵻ", ("I",)),
    **dict.fromkeys("oɔɤ", ("O",)),
    **dict.fromkeys("uʊɯʉyʏ", ("U",)),
    "A": ("E", "I"), "I": ("AA", "I"), "O": ("O", "U"), "Q": ("E", "U"), "W": ("AA", "U"), "Y": ("O", "I"),
    **dict.fromkeys("pbm", ("MBP",)),
    **dict.fromkeys("fvʋβɸ", ("FV",)),
    **dict.fromkeys("lɭʎrɾɽ", ("L",)),
    **dict.fromkeys("wɥɹ", ("WQ",)),
    **dict.fromkeys("θð", ("TH",)),
    **dict.fromkeys("ʃʒɕʑʂʧʤʨʥ", ("CH",)),
    **dict.fromkeys("tdʈɖTnɲɳŋszʣʦSkgɡɟcçʝjʐɰ", ("KS",)),
    # Made in the throat: the mouth stands for what comes next.
    **dict.fromkeys("hɦxχɣʁʔʕħqɢ", ("",)),
}
_BEFORE = "ˈˌ"  # signs that belong to the sound after them
_AFTER = "ːˑʰʲˤ\u0303"  # and to the one before
_REST = 0.12  # seconds: a pause as long as this shuts the mouth


def track(sounds: Sequence[Sequence[Any]]) -> list[dict[str, Any]]:
    """
    What the mouth does, for ``lipsync``: ``[{"start", "end", "viseme", "phoneme"}]``, end to end.

    :param sounds: Each ``(sign, start, end)``, seconds.
    """
    out: list[dict[str, Any]] = []
    waiting: list[int] = []  # what takes the shape of the next sound
    begin: float | None = None  # where a stress mark before the next sound began
    pause = 0.0

    def put(viseme: str, sign: str, start: float, end: float) -> None:
        for k in waiting:
            out[k]["viseme"] = viseme
        waiting.clear()
        out.append({"start": start, "end": end, "viseme": viseme, "phoneme": sign})

    for sign, start, end in sounds:
        if sign in _BEFORE:
            begin = start if begin is None else begin
            continue
        if sign in _AFTER and out and pause == 0.0:
            out[-1]["end"] = end
            continue
        shapes = _SHAPES.get(sign)
        if shapes is None:  # a pause, or a mark
            pause += end - start
            begin = None
            continue
        start = start if begin is None else begin
        begin = None
        last = float(out[-1]["end"]) if out else 0.0
        if start - last >= _REST:
            put("REST", "", last, start)
        elif out:
            out[-1]["end"] = start
        else:
            start = last
        pause = 0.0
        if shapes == ("",):
            out.append({"start": start, "end": end, "viseme": "KS", "phoneme": sign})
            waiting.append(len(out) - 1)
        elif len(shapes) == 2:
            middle = start + 0.55 * (end - start)
            put(shapes[0], sign, start, middle)
            put(shapes[1], sign, middle, end)
        else:
            put(shapes[0], sign, start, end)
    return out
