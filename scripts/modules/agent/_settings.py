# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""A setting of what the toolkit makes, and a value checked against it: the same for things and for materials."""

from __future__ import annotations

__all__ = ("Setting", "Value", "checked")

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from ._numbers import number, shown, whole
from ._styles import find, names
from .schema import suggest

Value = bool | int | float | str | tuple[float, float, float]


@dataclass(frozen=True)
class Setting:
    """
    One setting of a thing. Its kind is its default's: a switch, a whole number, a number, one of
    ``choices``, a text, or a colour (three numbers, linear).

    :ivar low, high: The least and most a number may be.
    :ivar reach: The slider's end, where ``high`` is far beyond the usual.
    :ivar metres: It is a length.
    :ivar only: Another setting -> the values of it this one matters for.
    :ivar free: Any text goes: ``TEXT`` what somebody writes, ``FILE`` a file's path.
    :ivar styles: Its choices go on with the person's own styles (``agent.themes``).
    """

    key: str
    label: str
    default: Value
    low: float | None = None
    high: float | None = None
    reach: float | None = None
    choices: tuple[str, ...] = ()
    note: str = ""
    metres: bool = False
    only: Mapping[str, tuple[Value, ...]] = field(default_factory=dict[str, tuple[Value, ...]])
    styles: bool = False
    free: str = ""


def checked(kind: str, setting: Setting, value: object) -> Value:
    """
    A setting's value, as its kind: a switch, a choice, a text, a colour or a number.

    :param kind: What it is a setting of, for the message.
    :raises TypeError: For a value of another sort.
    :raises ValueError: For an unknown choice, or a number out of its range.
    """
    what = f"{kind}: {setting.key}"
    default = setting.default
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise TypeError(f"{what} must be true or false, not {shown(value)}")
        return value
    if isinstance(default, str) and setting.free:
        if not isinstance(value, str):
            raise TypeError(f"{what} must be a string, not {shown(value)}")
        return value
    if isinstance(default, str):
        choices: Sequence[str] = setting.choices
        if setting.styles and isinstance(value, str) and value not in choices:
            own = find(value)
            if own is not None:
                return str(own["name"])
            choices = [*choices, *(name for name in names() if name not in choices)]
        if not isinstance(value, str) or value not in choices:
            raise ValueError(f"{what}: unknown {shown(value)}{suggest(str(value), choices)}; one of "
                             f"{', '.join(choices)}")
        return value
    if isinstance(default, tuple):
        if isinstance(value, str | bytes) or not isinstance(value, Sequence) or len(value) != 3:
            raise TypeError(f"{what} must be a colour (red, green, blue), not {shown(value)}")
        red, green, blue = (number(v, f"{what}[{k}]", low=0.0, high=1.0) for k, v in enumerate(value))
        return red, green, blue
    if isinstance(default, int):
        assert setting.low is not None
        return whole(value, what, low=int(setting.low), high=None if setting.high is None else int(setting.high))
    return number(value, what, low=setting.low, high=setting.high)
