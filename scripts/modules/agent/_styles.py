# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The styles there are (``agent.building.styles``, ``agent.themes``) by name: the built-in ones, and
the person's own, in a folder and in the .blend file. By itself, so that a panel can list them as it
draws, and a setting be checked, without loading what builds things.
"""

from __future__ import annotations

__all__ = ("STYLES", "THEMES", "built_in", "carry", "find", "folder", "in_file", "in_folder", "names", "parsed", "write_text", "yours")

import json
import os
import re
from pathlib import Path
from typing import Any, cast

import bpy

from ._facades import STYLES
from ._numbers import shown
from ._places import THEMES
from ._result import returns

#: What a style can be called.
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _-]{0,62}\Z")
_IN_FILE = ".style.json"


def folder() -> str:
    """Where your styles are kept: ``AGENT_STYLES`` in the environment, else a folder of your Blender's own data."""
    return os.environ.get("AGENT_STYLES") or bpy.utils.user_resource('DATAFILES', path="agent_styles")


def in_folder() -> dict[str, Path]:
    """Your folder's styles: name -> file."""
    home = Path(folder())
    if not home.is_dir():
        return {}
    return {path.stem: path for path in sorted(home.glob("*.json"), key=lambda path: path.stem.casefold())
            if NAME.match(path.stem)}


def in_file() -> dict[str, bpy.types.Text]:
    """The styles in the .blend file: name -> text."""
    return {text.name[:-len(_IN_FILE)]: text for text in bpy.data.texts if text.name.endswith(_IN_FILE)}


def _label_of(name: str) -> str:
    """The name of the text a style is kept as in a .blend file."""
    return f"{name}{_IN_FILE}"


def yours() -> list[str]:
    """Your styles: the folder's, then those only this file has."""
    found: dict[str, str] = {}
    for name in (*in_folder(), *in_file()):
        _ = found.setdefault(name.casefold(), name)
    return list(found.values())


def names() -> list[str]:
    """The styles there are: buildings' own (``building.STYLES``), ``THEMES``, your folder's, and any only this file has."""
    return [*STYLES, *THEMES, *(name for name in yours() if built_in(name) is None)]


def built_in(name: str) -> str | None:
    """The built-in style of that name, however it is written."""
    plain = name.strip().upper().replace(" ", "_").replace("-", "_")
    return plain if plain in STYLES or plain in THEMES else None


@returns(dynamic=True)
def find(name: str) -> dict[str, Any] | None:
    """
    A style as it was written, with its ``name``; None when there is none of that name.

    Capitals do not matter. Your folder's comes before the copy a file has of it.

    :raises ValueError: For a file that holds no style.
    """
    plain = built_in(name)
    if plain is not None:
        return {"name": plain, **(STYLES[plain] if plain in STYLES else THEMES[plain])}
    wanted = name.strip().casefold()
    for called, path in in_folder().items():
        if called.casefold() == wanted:
            return {**parsed(path.read_text(encoding="utf-8"), str(path)), "name": called}
    for called, text in in_file().items():
        if called.casefold() == wanted:
            return {**parsed(text.as_string(), f"the text {text.name!r}"), "name": called}
    return None


def parsed(text: str, where: str) -> dict[str, Any]:
    try:
        found = json.loads(text)
    except ValueError as error:
        raise ValueError(f"{where} holds no style: it is not JSON ({error})") from error
    if not isinstance(found, dict):
        raise ValueError(f"{where} holds no style: not a dict, but {shown(found)}")  # noqa: TRY004
    return cast("dict[str, Any]", found)


def write_text(name: str, text: str, there: bpy.types.Text | None) -> None:
    block = bpy.data.texts.new(_label_of(name)) if there is None else there
    block.from_string(text)
    block.use_fake_user = True


def carry(name: str) -> None:
    """
    Keep a copy of your folder's style in the .blend file, with those it is based on, for what is made in it to be made again
    where that folder is not. Built-in ones need none. What makes a place in a style calls this.
    """
    held = in_file()
    at: str | None = name
    for _ in range(16):  # through what each is based on; more, or a ring, never got here
        found = None if at is None or built_in(at) is not None else find(at)
        if found is None:
            return
        called = str(found["name"])
        text = json.dumps(found, indent=2) + "\n"
        there = held.get(called)
        if there is None or there.as_string() != text:
            write_text(called, text, there)
        at = found.get("based_on")
