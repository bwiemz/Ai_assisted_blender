# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""A setting's value checked against its table (``_things.Setting``): the same for things and for materials."""

from __future__ import annotations

__all__ = ("checked",)

from collections.abc import Sequence

from ._numbers import number, shown, whole
from ._things import Setting, Value
from .schema import suggest


def checked(kind: str, setting: Setting, value: object) -> Value:
    """
    A setting's value, as its kind: a switch, a choice, a colour or a number.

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
    if isinstance(default, str):
        if not isinstance(value, str) or value not in setting.choices:
            raise ValueError(f"{what}: unknown {shown(value)}{suggest(str(value), setting.choices)}; one of "
                             f"{', '.join(setting.choices)}")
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
