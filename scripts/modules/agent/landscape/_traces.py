# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
What a footpath did to the looks of the ground, kept with it, so that taking it away gives them back to the last bit.

Each vertex a path changed is one path's: the last to change it. What was changed there again since, by hand or by a part
made anew, is not given back, as it is no longer the path's.
"""

from __future__ import annotations

import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import bpy
import numpy as np
import numpy.typing as npt

__all__ = ("Trace", "changed", "give_back", "packed", "read", "unpacked", "write")

F32 = npt.NDArray[np.float32]
Ints = npt.NDArray[np.int64]
Mask = npt.NDArray[np.bool_]
Looks = Mapping[str, F32]


@dataclass
class Trace:
    """The vertices of the ground a path changed, and what they looked like before and since, by attribute."""

    ids: Ints
    old: dict[str, F32]
    new: dict[str, F32]


def packed(values: npt.NDArray[Any]) -> bytes:
    """Numbers as a property holds them in little room."""
    return zlib.compress(values.tobytes(), 6)


def unpacked[T: np.generic](raw: object, kind: type[T]) -> npt.NDArray[T]:
    assert isinstance(raw, bytes)
    return np.frombuffer(zlib.decompress(raw), dtype=kind).copy()


def changed(before: Looks, after: Looks) -> Mask:
    """The vertices that look another way."""
    out = np.zeros(max((len(values) for values in before.values()), default=0), dtype=np.bool_)
    for key, values in after.items():
        other = before[key] != values
        out |= other.any(axis=1) if other.ndim == 2 else other
    return out


def write(obj: bpy.types.Object, name: str, trace: Trace) -> None:
    """Keep a trace with a path, under a property's name."""
    obj[name] = {"ids": packed(trace.ids), "old": {key: packed(values) for key, values in trace.old.items()},
                 "new": {key: packed(values) for key, values in trace.new.items()}}


def read(obj: bpy.types.Object, name: str) -> Trace | None:
    raw = obj.get(name)
    if raw is None:
        return None
    ids = unpacked(raw["ids"], np.int64)

    def looks(which: str) -> dict[str, F32]:
        found = {str(key): unpacked(values, np.float32) for key, values in raw[which].items()}
        return {key: values.reshape(len(ids), -1) if len(values) != len(ids) else values for key, values in found.items()}

    return Trace(ids, looks("old"), looks("new"))


def _same(ground: Looks, ids: Ints, looks: Looks) -> Mask:
    """Which of some vertices look as a trace has them."""
    out = np.ones(len(ids), dtype=np.bool_)
    for key, values in looks.items():
        if key not in ground:
            return np.zeros(len(ids), dtype=np.bool_)
        same = ground[key][ids] == values
        out &= same.all(axis=1) if same.ndim == 2 else same
    return out


def give_back(before: Looks, after: dict[str, F32], going: Sequence[Trace], staying: Sequence[Trace]) -> None:
    """
    Undo traces, the last first.

    :param before: What the ground looks like.
    :param after: What it is to look like without them as well as can be told; where a trace knows better, that is put in.
    :param staying: The traces of the paths that stay, which are brought up to date.
    """
    now = {key: values.copy() for key, values in before.items()}
    done = np.zeros(max((len(values) for values in now.values()), default=0), dtype=np.bool_)
    touched = done.copy()
    for trace in reversed(going):
        touched[trace.ids] = True
        good = _same(now, trace.ids, trace.new)
        for key, values in trace.old.items():
            if key in now:
                now[key][trace.ids[good]] = values[good]
        done[trace.ids[good]] = True
        for other in staying:
            # What this one found was the other's: now it has found what was there before that.
            _, mine, theirs = np.intersect1d(trace.ids, other.ids, assume_unique=True, return_indices=True)
            if len(mine):
                on = _same({key: values[mine] for key, values in trace.new.items()}, np.arange(len(mine)),
                           {key: values[theirs] for key, values in other.old.items()})
                for key, values in other.old.items():
                    values[theirs[on]] = trace.old[key][mine[on]]
    for other in staying:
        touched[other.ids] = True
    for key, values in after.items():
        values[done] = now[key][done]
        values[~touched] = before[key][~touched]
    for other in staying:
        good = _same(before, other.ids, other.new)
        for key, values in other.new.items():
            if key in after:
                values[good] = after[key][other.ids[good]]
