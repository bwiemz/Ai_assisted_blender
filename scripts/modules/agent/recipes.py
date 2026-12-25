# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Recipes: a sequence of steps that worked, kept under a name to be made again with other settings.

A recipe is a Python file in a folder of your own (``folder``): the code of the steps, and at its head
its settings with their defaults and ranges, which the code reads as plain names. It is tried in a
separate Blender before it is kept: in an empty file, twice over, beside something that is none of
its business, and with each setting changed. So what is kept makes the same thing anywhere, does not
clear or change the rest of the scene, and has no setting that does nothing.

What a recipe makes is one thing: a single object, or several under an Empty. It remembers its
settings, so ``change`` makes it again where it stands. Names of things already in the file do not
get in its way: a recipe that says ``bpy.data.objects["Top"]`` means the one it made itself.

Typical use::

    # The last requests that worked, when an agent works through the bridge:
    agent.recipes.steps()                                  # [{"step": 4, "title": "Table top", ...}, ...]
    agent.recipes.save("Market Stall", steps=[4, 5, 7], about="A stall with a striped awning",
                       settings={"width": {"low": 1.0, "high": 8.0}, "rows": {"default": 3, "low": 1, "high": 9}},
                       edits=[("range(3)", "range(rows)")])   # width: the code already says ``width = 2.0``

    made = agent.recipes.make("Market Stall", {"width": 3.5}, at=(4, 0, 0))
    agent.recipes.change(bpy.data.objects[made["object"]], {"rows": 5})
    agent.recipes.find("stall")
"""

from __future__ import annotations

__all__ = ("RECORD", "SLIDER", "RecipeError", "change", "edited", "find", "folder", "made_of", "make", "parts_of",
           "put_slider", "read", "recipe_of", "remove", "save", "settings", "slid", "steps")

import ast
import builtins
import json
import math
import os
import random
import re
import shutil
import subprocess
import symtable
import tempfile
import time
import traceback
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import _ran, checkpoint
from ._file_summary import object_fingerprint
from ._numbers import number, shown, whole
from ._result import returns
from .schema import suggest

Value = bool | int | float | str | tuple[float, ...]

#: The custom property a made thing remembers its recipe and settings in, as JSON.
RECORD = "agent_recipe"
#: On every object of it: the thing's own object, the name the code gave this one, and what it was like then.
_OF, _PART, _MARK = "agent_recipe_of", "agent_recipe_part", "agent_recipe_mark"
#: On the thing's own object: one property per setting, for sliders.
SLIDER = "recipe_"

_RUNNER = Path(__file__).with_name("_recipe_runner.py")
_KINDS = ("BOOL", "INT", "FLOAT", "CHOICE", "TEXT", "COLOR", "VECTOR", "OBJECT")
_ENTRY = ("default", "low", "high", "choices", "note", "type", "example")
_HEAD = "RECIPE"
_NAME = re.compile(r"[A-Za-z_]\w*\Z")
_COPY = re.compile(r"\.\d{3,}\Z")
#: What a recipe's code may find by name in ``bpy.data``, and so must not find of others.
_NAMED = ("objects", "meshes", "curves", "materials", "collections", "node_groups", "images", "armatures", "actions",
          "cameras", "lights", "lattices", "metaballs", "textures", "particles", "hair_curves", "pointclouds", "volumes")
#: What operators call what they add.
_DEFAULTS = frozenset((
    "Area", "Armature", "BezierCircle", "BezierCurve", "Camera", "Circle", "Collection", "Cone", "Cube", "Curve", "Curves",
    "Cylinder", "Empty", "GreasePencil", "Grid", "Icosphere", "Lattice", "Light", "Material", "Mball", "Mesh", "NurbsPath",
    "Plane", "Point", "PointCloud", "Sphere", "Spot", "Stroke", "Sun", "Suzanne", "Text", "Torus", "Volume"))
#: How long a trial may take, and how much of that is for trying the settings, in seconds.
_LONGEST, _FOR_SETTINGS = 240.0, 20.0


class RecipeError(ValueError):
    """A recipe that cannot be kept or made; the file is as it was."""


@dataclass(frozen=True)
class _Setting:
    key: str
    kind: str
    default: Value | None
    low: float | None = None
    high: float | None = None
    choices: tuple[str, ...] = ()
    note: str = ""


@dataclass(frozen=True)
class _Recipe:
    name: str
    about: str
    tags: tuple[str, ...]
    settings: dict[str, _Setting]
    #: What it made when it was tried: ``objects``, ``size``, ``seconds``; or None.
    makes: dict[str, Any] | None
    #: The names in ``from __future__ import``, which cannot stay in the middle of the code.
    future: tuple[str, ...]
    path: Path
    text: str
    #: The line of the file the code begins after.
    head: int = 0

    @property
    def code(self) -> str:
        return "".join(self.text.splitlines(keepends=True)[self.head:])

    @property
    def picture(self) -> str | None:
        beside = self.path.with_suffix(".png")
        return str(beside) if beside.is_file() else None


# -- Files ----------------------------------------------------------------------------------------


def folder() -> str:
    """Where recipes are kept: ``AGENT_RECIPES`` in the environment, else a folder of your Blender's own data."""
    given = os.environ.get("AGENT_RECIPES")
    return given or bpy.utils.user_resource('DATAFILES', path="agent_recipes")


def _file_name(name: str) -> str:
    stem = re.sub(r"\W+", "_", name).strip("_").lower()
    if not stem:
        raise ValueError(f"name must have a letter or a number in it, not {shown(name)}")
    # Windows keeps these for devices.
    return stem + "_" if re.fullmatch(r"con|prn|aux|nul|com\d|lpt\d", stem) else stem


def _entry(key: str, setting: _Setting) -> dict[str, Any]:
    found: dict[str, Any] = {"type": setting.kind}
    if setting.default is not None:
        found["default"] = setting.default
    for part, value in (("low", setting.low), ("high", setting.high), ("choices", list(setting.choices)), ("note", setting.note)):
        if value not in (None, [], ""):
            found[part] = int(value) if setting.kind == "INT" and isinstance(value, float) and value.is_integer() else value
    return found


def _written(recipe: _Recipe, code: str) -> str:
    head = {"name": recipe.name, "about": recipe.about, "tags": list(recipe.tags),
            "settings": {key: _entry(key, setting) for key, setting in recipe.settings.items()}, "makes": recipe.makes}
    if recipe.future:
        head["future"] = list(recipe.future)
    lines = ["{"]
    for key, value in head.items():
        if key == "settings" and value:
            lines += ["    'settings': {", *(f"        {name!r}: {entry!r}," for name, entry in value.items()), "    },"]
        else:
            lines.append(f"    {key!r}: {value!r},")
    return (f"# A recipe for Blender's agent toolkit: agent.recipes.make({recipe.name!r})\n"
            "# The settings are names in the code below; their defaults and ranges can be changed here.\n\n"
            f"{_HEAD} = {chr(10).join(lines)}\n}}\n\n{code}")


def _begins(text: str, line: int) -> int:
    """How many lines come before the code: the head's, and the empty ones after it."""
    lines = text.splitlines()
    while line < len(lines) and not lines[line].strip():
        line += 1
    return line


def _parsed(path: Path, text: str) -> _Recipe:
    """A recipe's file, read without running any of it."""
    try:
        tree = ast.parse(text)
        first = next(node for node in tree.body if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                     and node.targets[0].id == _HEAD)
        head = cast("dict[str, Any]", ast.literal_eval(first.value))
        settings = {str(key): _setting(str(key), entry) for key, entry in cast("dict[str, Any]", head["settings"]).items()}
        return _Recipe(str(head["name"]), str(head.get("about", "")), tuple(map(str, head.get("tags", ()))), settings,
                       head.get("makes"), tuple(map(str, head.get("future", ()))), path, text,
                       _begins(text, first.end_lineno or 0))
    except (AttributeError, KeyError, StopIteration, SyntaxError, TypeError, ValueError) as error:
        raise RecipeError(f"{path} is not a recipe: {type(error).__name__}: {error}") from error


_read: dict[Path, tuple[tuple[int, int], _Recipe | str]] = {}


def _all() -> tuple[list[_Recipe], dict[str, str]]:
    """Every recipe of the folder by name, and the files that are none, with the reason."""
    found: list[_Recipe] = []
    bad: dict[str, str] = {}
    try:
        files = sorted(Path(folder()).glob("*.py"))
    except OSError:
        files = []
    for path in files:
        try:
            stat = path.stat()
            stamp = (stat.st_mtime_ns, stat.st_size)
            held = _read.get(path)
            if held is None or held[0] != stamp:
                try:
                    held = (stamp, _parsed(path, path.read_text(encoding="utf-8")))
                except (RecipeError, UnicodeDecodeError) as error:
                    held = (stamp, str(error))
                _read[path] = held
        except OSError as error:
            bad[path.name] = str(error)
            continue
        if isinstance(held[1], str):
            bad[path.name] = held[1]
        else:
            found.append(held[1])
    return sorted(found, key=lambda recipe: recipe.name.lower()), bad


def _recipe(name: object) -> _Recipe:
    if not isinstance(name, str) or not name:
        raise TypeError(f"name must be a recipe's name, not {shown(name)}")
    known, bad = _all()
    stem = _file_name(name)
    found = next((recipe for recipe in known if recipe.name == name or recipe.path.stem == stem), None)
    if found is None:
        if stem + ".py" in bad:
            raise RecipeError(bad[stem + ".py"])
        names = [recipe.name for recipe in known]
        raise ValueError(f"no recipe named {name!r}{suggest(name, names)}; there are: {', '.join(names) or 'none yet'}")
    return found


@returns("recipes", "folder", "unreadable", nested={"recipes": ("name", "about", "tags", "settings", "makes", "picture")})
def find(query: str = "", tags: Sequence[str] = ()) -> dict[str, Any]:
    """
    The recipes there are.

    :param query: Words that must be in the name, the description or the tags.
    :param tags: Tags it must have.
    :return: ``recipes``: ``name``, ``about``, ``tags``, ``settings`` (setting -> default), ``makes``
        (``objects``, ``size`` in metres and ``seconds`` when it was tried; or None) and ``picture`` (its
        file, or None); ``folder``; ``unreadable``: file -> what is wrong with it.
    """
    if not isinstance(cast(object, query), str):
        raise TypeError(f"query must be a string, not {shown(query)}")
    words, wanted = query.lower().split(), {str(tag).lower() for tag in tags}
    known, bad = _all()
    chosen = [recipe for recipe in known if wanted <= {tag.lower() for tag in recipe.tags}
              and all(word in " ".join((recipe.name, recipe.about, *recipe.tags)).lower() for word in words)]
    return {"recipes": [{"name": recipe.name, "about": recipe.about, "tags": list(recipe.tags),
                         "settings": {key: setting.default for key, setting in recipe.settings.items()},
                         "makes": recipe.makes, "picture": recipe.picture} for recipe in chosen],
            "folder": folder(), "unreadable": bad}


@returns("name", "about", "tags", "settings", "makes", "picture", "file", "code", nested={"settings": ("*",)})
def read(name: str) -> dict[str, Any]:
    """
    One recipe: what ``find`` tells, its ``settings`` whole (setting -> ``type``, ``default``, ``low``,
    ``high``, ``choices``, ``note`` where it has them), its ``file`` and its ``code``.

    :raises ValueError: When there is none of that name.
    """
    recipe = _recipe(name)
    return {"name": recipe.name, "about": recipe.about, "tags": list(recipe.tags),
            "settings": {key: _entry(key, setting) for key, setting in recipe.settings.items()}, "makes": recipe.makes,
            "picture": recipe.picture, "file": str(recipe.path), "code": recipe.code}


def remove(name: str) -> str:
    """
    Take a recipe away: its file and picture. What it made stays.

    :return: The file that was removed.
    :raises ValueError: When there is none of that name.
    """
    recipe = _recipe(name)
    recipe.path.unlink()
    recipe.path.with_suffix(".png").unlink(missing_ok=True)
    return str(recipe.path)


def steps(step: int | None = None) -> list[dict[str, Any]]:
    """
    The requests that worked since Blender started, when an agent works through the bridge: what
    ``save`` takes ``steps`` from. Those that only looked are left out.

    :param step: Only this one, with its ``code``.
    :return: Per request ``step`` (its number), ``title``, ``lines`` and ``seconds``.
    :raises ValueError: For a number there is not.
    """
    kept = _ran.steps()
    if step is None:
        return [{"step": one.number, "title": one.title, "lines": one.code.count("\n"), "seconds": one.seconds} for one in kept]
    found = _step(whole(step, "step", low=1), {one.number: one for one in kept})
    return [{"step": found.number, "title": found.title, "lines": found.code.count("\n"), "seconds": found.seconds,
             "code": found.code}]


def _step(wanted: int, kept: Mapping[int, _ran.Step]) -> _ran.Step:
    if wanted not in kept:
        known = f"{min(kept)} to {max(kept)}" if kept else "none: nothing was run through the bridge yet"
        raise ValueError(f"steps: there is no step {wanted}; there are {known}")
    return kept[wanted]


# -- Settings -------------------------------------------------------------------------------------


def _kind_of(key: str, value: object, choices: Sequence[object]) -> str:
    if isinstance(value, bool):
        return "BOOL"
    if isinstance(value, int):
        return "INT"
    if isinstance(value, float):
        return "FLOAT"
    if isinstance(value, str):
        return "CHOICE" if choices else "TEXT"
    if isinstance(value, (tuple, list)) and 2 <= len(value) <= 4:
        return "COLOR" if len(value) >= 3 and re.search(r"colou?r|tint", key.lower()) else "VECTOR"
    raise TypeError(f"settings: {key}: a default must be true or false, a number, text, a colour or a vector, not {shown(value)}")


def _setting(key: str, given: object) -> _Setting:
    """A setting from a default, or from a dict of what is known of it."""
    entry = dict(cast("Mapping[str, Any]", given)) if isinstance(given, Mapping) else {"default": given}
    for part in entry:
        if part not in _ENTRY:
            raise ValueError(f"settings: {key} has no {shown(part)}{suggest(str(part), _ENTRY)}; it takes {', '.join(_ENTRY)}")
    kind = entry.get("type")
    default, choices = entry.get("default"), entry.get("choices", ())
    if isinstance(choices, str) or not isinstance(choices, Sequence):
        raise TypeError(f"settings: {key}: choices must be a list of words, not {shown(choices)}")
    if kind is None:
        if default is None:
            raise ValueError(f"settings: {key} needs a default, or a line `{key} = ...` in the code to take it from")
        kind = _kind_of(key, default, choices)
    elif kind not in _KINDS:
        raise ValueError(f"settings: {key}: unknown type {shown(kind)}{suggest(str(kind), _KINDS)}; one of {', '.join(_KINDS)}")
    low, high = (None if entry.get(part) is None else number(entry[part], f"settings: {key}: {part}") for part in ("low", "high"))
    if low is not None and high is not None and low >= high:
        raise ValueError(f"settings: {key}: low {low:g} must be less than high {high:g}")
    setting = _Setting(key, kind, None, low, high, tuple(map(str, choices)), str(entry.get("note", "")))
    if kind == "OBJECT":
        return setting
    return _Setting(key, kind, _value(setting, default), low, high, setting.choices, setting.note)


def _value(setting: _Setting, value: object) -> Value:
    """A value for a setting, checked."""
    what = f"settings: {setting.key}"
    if setting.kind == "BOOL":
        if not isinstance(value, bool):
            raise TypeError(f"{what} must be true or false, not {shown(value)}")
        return value
    if setting.kind == "INT":
        return whole(value, what, low=-(2**31) if setting.low is None else math.ceil(setting.low),
                     high=2**31 - 1 if setting.high is None else math.floor(setting.high))
    if setting.kind == "FLOAT":
        return number(value, what, low=setting.low, high=setting.high)
    if setting.kind in {"CHOICE", "TEXT"}:
        if not isinstance(value, str) or (setting.kind == "CHOICE" and value not in setting.choices):
            raise ValueError(f"{what}: unknown {shown(value)}{suggest(str(value), setting.choices)}; one of "
                             f"{', '.join(setting.choices)}" if setting.choices else f"{what} must be text, not {shown(value)}")
        return value
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{what} must be a list of numbers, not {shown(value)}")
    size = len(value) if setting.default is None else len(cast("tuple[float, ...]", setting.default))
    if len(value) != size:
        raise ValueError(f"{what} must have {size} numbers, not {len(value)}")
    low, high = (0.0, 1.0) if setting.kind == "COLOR" else (setting.low, setting.high)
    return tuple(number(part, f"{what}[{k}]", low=low, high=high) for k, part in enumerate(value))


def _filled(recipe: _Recipe, given: Mapping[str, object] | None, base: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Every setting: ``given``'s, else ``base``'s, else the default. Objects as objects."""
    if given is not None and not isinstance(cast(object, given), Mapping):
        raise TypeError(f"settings must be a dict of setting -> value, not {shown(given)}")
    for key in given or ():
        if key not in recipe.settings:
            raise ValueError(f"{recipe.name} has no setting {shown(key)}{suggest(str(key), recipe.settings)}; it has "
                             f"{', '.join(recipe.settings) or 'none'}")
    values: dict[str, Any] = {}
    for key, setting in recipe.settings.items():
        if setting.kind == "OBJECT":
            chosen: object = (given or {}).get(key, (base or {}).get(key))
            obj = bpy.data.objects.get(chosen) if isinstance(chosen, str) else chosen
            if not isinstance(obj, bpy.types.Object):
                close = suggest(chosen, bpy.data.objects.keys()) if isinstance(chosen, str) else ""
                raise ValueError(f"settings: {key} must be an object to work on"
                                 + ("" if chosen is None else f", and there is no {shown(chosen)}{close}"))
            values[key] = obj
        elif given is not None and key in given:
            values[key] = _value(setting, given[key])
        else:
            values[key] = setting.default
            if base is not None and key in base:
                try:
                    values[key] = _value(setting, base[key])
                except (TypeError, ValueError):  # the recipe's range has changed since
                    pass
    return values


def _plain(values: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value.name if isinstance(value, bpy.types.Object) else list(value) if isinstance(value, tuple) else value
            for key, value in values.items()}


# -- Keeping --------------------------------------------------------------------------------------


def _joined(code: str | None, chosen: Sequence[int] | None) -> str:
    if (code is None) == (chosen is None):
        raise ValueError("give either code, or steps: numbers from steps()")
    if code is not None:
        if not isinstance(cast(object, code), str) or not code.strip():
            raise TypeError("code must be Python code")
        return code if code.endswith("\n") else code + "\n"
    if isinstance(chosen, (str, bytes)) or not isinstance(chosen, Sequence) or not chosen:
        raise TypeError(f"steps must be a list of step numbers, not {shown(chosen)}")
    kept = {one.number: one for one in _ran.steps()}
    parts = [_step(whole(one, "steps", low=1), kept) for one in chosen]
    if len(parts) == 1:
        return parts[0].code
    return "\n\n".join(f"# -- Step {k} --\n\n{part.code}" for k, part in enumerate(parts, 1))


def _edited(code: str, edits: Sequence[Sequence[str]]) -> str:
    for k, pair in enumerate(edits):
        if isinstance(pair, str) or not isinstance(cast(object, pair), Sequence) or len(pair) not in (2, 3) \
                or not all(isinstance(cast(object, part), str) for part in pair):
            raise TypeError(f"edits[{k}] must be (old text, new text), and \"ALL\" to replace every one, not {shown(pair)}")
        old, new = pair[0], pair[1]
        every = len(pair) == 3 and pair[2].upper() == "ALL"
        count = code.count(old) if old else 0
        if count == 0:
            close = suggest(old, [line.strip() for line in code.splitlines()])
            raise ValueError(f"edits[{k}]: {shown(old)} is not in the code{close}")
        if count > 1 and not every:
            lines = [code.count("\n", 0, at.start()) + 1 for at in re.finditer(re.escape(old), code)]
            raise ValueError(f"edits[{k}]: {shown(old)} is in the code {count} times (lines {', '.join(map(str, lines[:8]))}): "
                             "give more of the line, or add \"ALL\"")
        code = code.replace(old, new)
    return code


def _without(code: str, nodes: Sequence[ast.stmt]) -> str:
    """Code less some of its statements, each alone on its lines."""
    lines = code.splitlines(keepends=True)
    for node in sorted(nodes, key=lambda node: -node.lineno):
        del lines[node.lineno - 1:node.end_lineno]
    return "".join(lines)


def _taken(code: str, given: Mapping[str, Any]) -> tuple[str, dict[str, Any], tuple[str, ...]]:
    """The code less the lines that gave the settings a fixed value; the settings, with those values as their
    defaults; and what it imported from ``__future__``."""
    tree = _parse(code)
    lines = code.splitlines()
    dropped: list[ast.stmt] = []
    future: list[str] = []
    entries = {key: dict(value) if isinstance(value, Mapping) else {} if value is None else {"default": value}
               for key, value in given.items()}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            future += [alias.name for alias in node.names]
            dropped.append(node)
            continue
        target = node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else \
            node.target if isinstance(node, ast.AnnAssign) else None
        if not isinstance(target, ast.Name) or target.id not in entries or node.end_lineno is None:
            continue
        alone = lines[node.lineno - 1][:node.col_offset].strip() == "" and re.match(
            r"\s*(#.*)?\Z", lines[node.end_lineno - 1].encode()[node.end_col_offset or 0:].decode())
        try:
            value = ast.literal_eval(cast("ast.Assign", node).value)
        except (TypeError, ValueError):
            continue
        entry = entries[target.id]
        if not alone or entry.get("type") == "OBJECT":
            continue
        said = lines[node.end_lineno - 1].partition("#")[2].strip()
        if said and "#" not in ast.unparse(node):
            entry.setdefault("note", said)
        _ = entry.setdefault("default", value)
        dropped.append(node)
    return _without(code, dropped), entries, tuple(dict.fromkeys(future))


def _parse(code: str) -> ast.Module:
    try:
        return ast.parse(code)
    except (SyntaxError, ValueError) as error:
        line = getattr(error, "lineno", None)
        raise RecipeError(f"the code does not read as Python: {error}" + ("" if line is None else
                          f": {(code.splitlines() or [''])[min(line, code.count(chr(10))) - 1].strip()!r}")) from None


def _check_names(code: str, keys: Sequence[str]) -> None:
    """Every setting is read by the code, and not set again by it."""
    top = symtable.symtable(code, "recipe", "exec")
    read_: set[str] = set()
    set_: set[str] = set()

    def walk(table: symtable.SymbolTable) -> None:
        for symbol in table.get_symbols():
            if table is top or symbol.is_global():
                if symbol.is_referenced():
                    read_.add(symbol.get_name())
                if symbol.is_assigned() or symbol.is_imported():
                    set_.add(symbol.get_name())
        for inner in table.get_children():
            walk(inner)

    walk(top)
    for key in keys:
        if key in set_:
            at = next((node.lineno for node in ast.walk(ast.parse(code)) if isinstance(node, ast.Name) and node.id == key
                       and isinstance(node.ctx, ast.Store)), 0)
            raise ValueError(f"settings: {key} is set again on line {at} of the code, so the setting would do nothing: "
                             "change that line with edits, or name the setting otherwise")
        if key not in read_:
            raise ValueError(f"settings: {key} is nowhere in the code: put it in place of a number with edits, such as "
                             f"(\"size=2.0\", \"size={key}\")")


@returns("name", "file", "settings", "makes", "picture", "warnings", nested={"settings": ("*",)})
def save(name: str, code: str | None = None, *, steps: Sequence[int] | None = None,
         settings: Mapping[str, Any] | Sequence[str] = (), edits: Sequence[Sequence[str]] = (), about: str = "",
         tags: Sequence[str] = (), replace: bool = False, check: bool = True) -> dict[str, Any]:
    """
    Keep code that worked as a recipe, after trying it in a separate Blender: in an empty file; a second
    time beside the first; and with each setting changed.

    :param name: What to call it: what it makes, such as ``Market Stall``.
    :param code: The code. It may use anything Blender's Python has.
    :param steps: Or numbers from :func:`steps`, in the order to run them.
    :param settings: What can be set: name -> default, or name -> a dict of ``default``, ``low``, ``high``,
        ``choices``, ``note``, ``type``. The code reads each as a plain name. Where the code has a line
        ``name = value``, that is its default and the line is taken out: a list of names is enough then.
        ``{"type": "OBJECT", "example": "Wall"}`` is an object to work on, tried with the one named.
    :param edits: Changes to make to the code first: (old text, new text), and ``"ALL"`` to replace every one.
    :param about: A line on what it makes.
    :param tags: Words to find it by.
    :param replace: Take the place of a recipe of that name.
    :param check: Try it. Without that nothing is known of it until it is made.
    :return: ``name``, ``file``, ``settings``, ``makes`` (``objects``, ``size``, ``seconds``; None unchecked),
        ``picture`` and ``warnings``: settings that change nothing or fail at the end of their range.
    :raises RecipeError: When it does not work on its own, with the line: it needs something that was in
        the file, clears the scene, or cannot be made twice. Nothing is kept then.
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For a name already taken, a step there is not, an edit that does not fit, or a
        setting the code does not use.
    """
    if not isinstance(cast(object, name), str) or not name.strip():
        raise TypeError(f"name must be a recipe's name, not {shown(name)}")
    name = name.strip()
    path = Path(folder()) / (_file_name(name) + ".py")
    if path.exists() and not replace:
        raise ValueError(f"name: there is a recipe {name!r} already; replace=True takes its place")
    if isinstance(settings, str) or not isinstance(cast(object, settings), (Mapping, Sequence)):
        raise TypeError(f"settings must be a dict of name -> default, or a list of names, not {shown(settings)}")
    given = dict(settings) if isinstance(settings, Mapping) else dict.fromkeys(settings)
    for key in given:
        if not isinstance(cast(object, key), str) or not _NAME.match(key) or key in dir(builtins) or key in {"bpy", "result"}:
            raise ValueError(f"settings: {shown(key)} cannot be a name in the code")
    if isinstance(tags, str) or not all(isinstance(cast(object, tag), str) for tag in tags):
        raise TypeError(f"tags must be a list of words, not {shown(tags)}")
    text, entries, future = _taken(_edited(_joined(code, steps), edits), given)
    known = {key: _setting(key, entry) for key, entry in entries.items()}
    if text.strip() == "":
        raise ValueError("code: there is nothing left to do in it")
    _ = _parse(text)
    _check_names(text, list(known))
    recipe = _Recipe(name, str(about).strip(), tuple(tags), known, None, future, path, "")
    examples: dict[str, bpy.types.Object] = {}
    for key, setting in known.items():
        if setting.kind != "OBJECT" or not check:
            continue
        example = bpy.data.objects.get(str(entries[key].get("example")))
        if example is None:
            raise ValueError(f"settings: {key} needs an example, the name of an object to try it with, or check=False")
        examples[key] = example

    warnings: list[str] = []
    with tempfile.TemporaryDirectory(prefix="agent_recipe_") as place:
        draft = Path(place) / path.name
        draft.write_text(_written(recipe, text), encoding="utf-8")
        if check:
            told = _tried(draft, examples, Path(place))
            warnings = told["warnings"]
            recipe = _Recipe(name, recipe.about, recipe.tags, known, told["makes"], future, path, "")
            draft.write_text(_written(recipe, text), encoding="utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        beside = draft.with_suffix(".png")
        path.with_suffix(".png").unlink(missing_ok=True)
        for made in (beside, draft):  # the picture first: the recipe is there once its file is
            if made.is_file():
                partial = path.with_name(made.name + ".partial")
                shutil.copyfile(made, partial)
                os.replace(partial, path.with_name(made.name))
    kept = _parsed(path, path.read_text(encoding="utf-8"))
    return {"name": name, "file": str(path), "settings": {key: _entry(key, setting) for key, setting in known.items()},
            "makes": kept.makes, "picture": kept.picture, "warnings": warnings}


def _tried(draft: Path, examples: Mapping[str, bpy.types.Object], place: Path) -> dict[str, Any]:
    """Try a recipe in a Blender of its own (``_recipe_runner.py``)."""
    given = place / "given.blend"
    if examples:
        whole_ones = {part for obj in examples.values() for part in (obj, *cast("Sequence[bpy.types.Object]", obj.children_recursive))}
        bpy.data.libraries.write(str(given), cast("set[bpy.types.ID]", whole_ones))
    job, told = place / "job.json", place / "told.json"
    job.write_text(json.dumps({"recipe": str(draft), "given": str(given) if examples else None,
                               "examples": {key: obj.name for key, obj in examples.items()}, "told": str(told),
                               "seconds": _FOR_SETTINGS, "picture": str(draft.with_suffix(".png"))}), encoding="utf-8")
    command = [bpy.app.binary_path, "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(_RUNNER),
               "--", str(job)]
    try:
        done = subprocess.run(command, cwd=place, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace",
                              timeout=_LONGEST, check=False)
    except subprocess.TimeoutExpired:
        raise RecipeError(f"it was not done after {_LONGEST:g} s in a Blender of its own; check=False keeps it untried") from None
    if not told.is_file():
        last = "\n".join((done.stderr or done.stdout).strip().splitlines()[-6:])
        raise RecipeError(f"the Blender it was tried in stopped (exit code {done.returncode}): {last}")
    found = cast("dict[str, Any]", json.loads(told.read_text(encoding="utf-8")))
    if found.get("error"):
        raise RecipeError(str(found["error"]))
    return found


# -- Making ---------------------------------------------------------------------------------------


def _strings(tree: ast.Module) -> tuple[set[str], tuple[str, ...]]:
    """The names a recipe's code may look things up by: its strings, and how those put together begin."""
    whole_ones: set[str] = set()
    begun: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr) and node.values and isinstance(node.values[0], ast.Constant):
            begun.add(str(node.values[0].value))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and 0 < len(node.value) < 256:
            whole_ones.add(_COPY.sub("", node.value))
    return whole_ones, tuple(one for one in begun if one.strip())


@contextmanager
def _aside(tree: ast.Module) -> Generator[None]:
    """Give the things already in the file other names for as long as a recipe runs, where it may mean its own."""
    names, begun = _strings(tree)
    names |= _DEFAULTS
    held: list[tuple[bpy.types.ID, str]] = []
    for kind in _NAMED:
        for block in getattr(bpy.data, kind):
            name = block.name
            if block.library is None and (_COPY.sub("", name) in names or name.startswith(begun)):
                held.append((block, name))
    for k, (block, _name) in enumerate(held):
        block.name = f"\u00b7aside {k}"
    try:
        yield
    finally:
        for block, name in held:
            try:
                _ = block.rename(name, mode='ALWAYS')
            except ReferenceError:  # the recipe took it away
                continue


@contextmanager
def _fresh(scene: bpy.types.Scene) -> Generator[None]:
    """What code finds as it does in a new file: nothing selected, the cursor at the origin, the same random numbers."""
    layer, own = bpy.context.view_layer, scene.session_uid
    selected = [obj.name for obj in layer.objects.selected]
    active = None if layer.objects.active is None else layer.objects.active.name
    cursor = scene.cursor.matrix.copy()
    chance, chances = random.getstate(), np.random.get_state()
    for obj in list(layer.objects.selected):
        obj.select_set(False)
    layer.objects.active = None
    scene.cursor.matrix = Matrix()
    random.seed(0)
    np.random.seed(0)
    try:
        yield
    finally:
        random.setstate(chance)
        np.random.set_state(chances)
        layer = bpy.context.view_layer
        if bpy.context.scene.session_uid == own:  # else it opened another file, which is refused
            scene.cursor.matrix = cursor
            now = layer.objects.active
            if now is not None and now.mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
            for obj in list(layer.objects.selected):
                obj.select_set(False)
            for name in selected:
                found = layer.objects.get(name)
                if found is not None:
                    found.select_set(True)
            layer.objects.active = None if active is None else layer.objects.get(active)


def _said(error: BaseException, recipe: _Recipe) -> str:
    """An error in a recipe's code, with the line it came from."""
    at = [frame.lineno for frame in traceback.extract_tb(error.__traceback__) if frame.filename == str(recipe.path)]
    text = f"{type(error).__name__}: {error}".strip().removesuffix(":")
    if not at or at[-1] is None:
        return text
    line = recipe.text.splitlines()[at[-1] - 1].strip()
    return f"line {at[-1] - recipe.head}, `{line[:160]}`: {text}"


def _ran_code(recipe: _Recipe, tree: ast.Module, values: Mapping[str, Any]) -> None:
    import __future__

    flags = 0
    for feature in recipe.future:
        flags |= getattr(__future__, feature).compiler_flag
    code = compile(tree, str(recipe.path), "exec", flags=flags, dont_inherit=True)
    namespace: dict[str, Any] = {"__name__": "__main__", "__file__": str(recipe.path), "result": {}, **values}
    try:
        exec(code, namespace)  # noqa: S102 (a recipe is code, kept by the person or their agent)
    except (Exception, SystemExit) as error:
        raise RecipeError(f"{recipe.name}: {_said(error, recipe)}") from error


@dataclass(eq=False)
class _Made:
    """What a run of a recipe made."""

    root: bpy.types.Object | None
    parts: list[bpy.types.Object]
    #: Where the recipe itself puts the root.
    base: Matrix = field(default_factory=Matrix)
    seconds: float = 0.0


def _tidy(before: set[int]) -> None:
    """New materials that are copies of ones the file had before give way to those."""
    from .memory import _COPY as NUMBERED
    from .memory import _material_key

    old: dict[str, list[bpy.types.Material]] = {}
    new = [material for material in bpy.data.materials if material.session_uid not in before]
    names = {NUMBERED.sub("", material.name) for material in new}
    for material in bpy.data.materials:
        if material.session_uid in before and NUMBERED.sub("", material.name) in names:
            old.setdefault(NUMBERED.sub("", material.name), []).append(material)
    for material in new:
        candidates = old.get(NUMBERED.sub("", material.name))
        key = _material_key(material) if candidates else None
        same = None if key is None else next((one for one in candidates or () if _material_key(one) == key), None)
        if same is not None:
            material.user_remap(same)
            bpy.data.materials.remove(material)


def _numbered(names: Mapping[int, str]) -> dict[int, str]:
    """The names a run gave, numbered from the first of each as in an empty file: the same every time, whatever else is
    called so."""
    seen: dict[str, int] = {}
    found: dict[int, str] = {}
    for uid in sorted(names):  # as they were made
        stem = _COPY.sub("", names[uid])
        count = seen[stem] = seen.get(stem, -1) + 1
        found[uid] = f"{stem}.{count:03d}" if count else stem
    return found


def _perform(recipe: _Recipe, values: Mapping[str, Any]) -> _Made:
    """Run a recipe and gather what it made under one object. The caller restores the file if this fails."""
    scene = bpy.context.scene
    assert scene is not None
    tree = _parse(recipe.text)
    tree.body = [node for node in tree.body if node.lineno > recipe.head]
    own = scene.session_uid
    started = time.perf_counter()
    before = {obj.session_uid: obj.name for obj in bpy.data.objects}
    materials = {material.session_uid for material in bpy.data.materials}
    # The code may take these away, to put its own in their place.
    given = {value.session_uid for value in values.values() if isinstance(value, bpy.types.Object)}
    names: dict[int, str] = {}
    with _fresh(scene), _aside(tree):
        _ran_code(recipe, tree, values)
        if bpy.context.scene is None or bpy.context.scene.session_uid != own:
            raise RecipeError(f"{recipe.name}: it opened another file or scene, and a recipe adds to the one there is")
        names = _numbered({obj.session_uid: obj.name for obj in bpy.data.objects if obj.session_uid not in before})
        gone = set(before) - given - {obj.session_uid for obj in bpy.data.objects}
    if gone:
        lost = sorted(before[uid] for uid in gone)
        raise RecipeError(f"{recipe.name}: it deletes things it did not make ({', '.join(lost[:5])}"
                          f"{' ...' if len(lost) > 5 else ''}): take out the lines that clear the scene")
    _tidy(materials)
    bpy.context.view_layer.update()
    parts = [obj for obj in bpy.data.objects if obj.session_uid in names and obj.users_scene]
    made = _Made(None, parts)
    if parts:
        made.root = _rooted(recipe, parts)
        made.base = made.root.matrix_world.copy()
        for obj in made.parts:
            obj[_PART] = names[obj.session_uid]
            obj[_OF] = made.root
        if made.root not in parts:
            made.root[_OF] = made.root
            made.root[_PART] = ""
            made.parts.insert(0, made.root)
    made.seconds = time.perf_counter() - started
    return made


def _rooted(recipe: _Recipe, parts: Sequence[bpy.types.Object]) -> bpy.types.Object:
    """The object all of them hang on: the only one that hangs on nothing, else a new Empty."""
    own = {obj.session_uid for obj in parts}
    tops = [obj for obj in parts if obj.parent is None or obj.parent.session_uid not in own]
    free = [obj for obj in tops if obj.parent is None]
    if len(tops) == 1 and tops[0].animation_data is None and not tops[0].constraints:
        return tops[0]
    root = bpy.data.objects.new(recipe.name, None)
    corners = np.array([obj.matrix_world @ Vector(corner) for obj in parts for corner in obj.bound_box])
    root.empty_display_size = 0.25 * max(float(np.ptp(corners, axis=0).max()), 0.1)
    home = next((c for c in tops[0].users_collection), bpy.context.scene.collection)
    home.objects.link(root)
    bpy.context.view_layer.update()
    for obj in free:
        obj.parent = root
    bpy.context.view_layer.update()
    return root


def _remember(recipe: _Recipe, made: _Made, values: Mapping[str, Any]) -> None:
    """Leave on the made thing what ``change`` needs, and a slider per setting."""
    root = made.root
    assert root is not None
    root[RECORD] = json.dumps({"recipe": recipe.name, "settings": _plain(values), "base": [list(row) for row in made.base],
                               "parts": len(made.parts), "seconds": round(made.seconds, 3)})
    for key, value in values.items():
        put_slider(root, recipe.settings[key], value)
    for obj in made.parts:
        obj[_MARK] = object_fingerprint(obj, place=obj != root).hex()


def put_slider(root: bpy.types.ID, setting: Any, value: Any) -> None:
    """A custom property for a setting, with its range, drawn as Blender draws one of its own."""
    key = SLIDER + setting.key
    if setting.kind == "CHOICE":
        root[key] = setting.choices.index(value)
        root.id_properties_ui(key).update(items=[(name, name.replace("_", " ").title(), "", k)
                                                 for k, name in enumerate(setting.choices)], description=setting.note)
        return
    root[key] = value
    if setting.kind == "OBJECT":
        return
    shown_: dict[str, Any] = {} if setting.note == "" else {"description": setting.note}
    if setting.kind in {"INT", "FLOAT", "VECTOR"}:
        to = math.ceil if setting.kind == "INT" else float
        for part, end in (("min", setting.low), ("max", setting.high)):
            if end is not None:
                shown_[part] = shown_["soft_" + part] = to(end) if part == "min" or setting.kind != "INT" else math.floor(end)
    elif setting.kind == "COLOR":
        shown_.update(subtype='COLOR', min=0.0, max=1.0, soft_min=0.0, soft_max=1.0)
    root.id_properties_ui(key).update(**shown_)


def slid(root: bpy.types.ID, setting: Any) -> Any:
    """What a setting's custom property holds now; None when it is gone."""
    value = root.get(SLIDER + setting.key)
    if value is None or setting.kind == "OBJECT":
        return value
    if setting.kind == "CHOICE":
        return setting.choices[value] if isinstance(value, int) and 0 <= value < len(setting.choices) else None
    if setting.kind == "BOOL":
        return bool(value)
    if setting.kind in {"COLOR", "VECTOR"}:
        return tuple(round(float(part), 6) for part in value)
    return round(value, 6) if isinstance(value, float) else value


def _place(at: object, turned: object) -> Matrix | None:
    turn = number(turned, "turned")
    if at is None:
        return None if turn == 0.0 else Matrix.Rotation(math.radians(turn), 4, 'Z')
    if isinstance(at, (str, bytes)) or not isinstance(at, Sequence) or len(at) != 3:
        raise TypeError(f"at must be a point (x, y, z), not {shown(at)}")
    return Matrix.Translation([number(v, f"at[{k}]") for k, v in enumerate(at)]) @ Matrix.Rotation(math.radians(turn), 4, 'Z')


def _ready() -> None:
    if bpy.context.mode != 'OBJECT':
        raise ValueError(f"go to Object Mode first (it is {bpy.context.mode.replace('_', ' ').title()} now)")


@contextmanager
def _whole() -> Generator[None]:
    """The file as it was, and the recipe's own error, when something fails."""
    try:
        with checkpoint.transaction():
            yield
    except checkpoint.RolledBack as rolled:
        if isinstance(rolled.original, RecipeError):
            raise rolled.original from rolled.original.__cause__
        raise


def _told(recipe: _Recipe, made: _Made, values: Mapping[str, Any]) -> dict[str, Any]:
    size = [0.0, 0.0, 0.0]
    if made.root is not None:
        back = made.root.matrix_world.inverted_safe()
        corners = np.array([back @ obj.matrix_world @ Vector(corner) for obj in made.parts if obj.type != 'EMPTY'
                            for corner in obj.bound_box] or [(0.0, 0.0, 0.0)])
        scale = np.array(made.root.matrix_world.to_scale())
        size = [round(float(v), 4) for v in np.ptp(corners, axis=0) * np.abs(scale)]
    return {"object": None if made.root is None else made.root.name, "recipe": recipe.name, "settings": _plain(values),
            "objects": sum(obj.type != 'EMPTY' for obj in made.parts), "size": size, "seconds": round(made.seconds, 3)}


@returns("object", "recipe", "settings", "objects", "size", "seconds")
def make(name: str, settings: Mapping[str, Any] | None = None, *, at: Sequence[float] | None = None,
         turned: float = 0.0) -> dict[str, Any]:
    """
    Make what a recipe makes.

    :param name: The recipe.
    :param settings: Settings to give it; the others keep their defaults. One for an object takes the
        object or its name.
    :param at: Where its origin goes, in world space; None is where the recipe makes it, about the world's origin.
    :param turned: Degrees to turn it about Z.
    :return: ``object`` (the name of the one object it is, or that its parts hang on; None for a recipe that
        only changes the object it is given), ``recipe``, ``settings``, ``objects`` (how many), ``size``
        in metres and ``seconds``.
    :raises RecipeError: When its code fails, with the line. The file is as it was then.
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For an unknown recipe or setting, or a value out of range.
    """
    recipe = _recipe(name)
    _ready()
    place = _place(at, turned)
    given = _plain(_filled(recipe, settings))
    with _whole():
        values = _filled(recipe, given)
        made = _perform(recipe, values)
        if made.root is not None:
            if place is not None:
                made.root.matrix_world = place @ made.base
                bpy.context.view_layer.update()
            _remember(recipe, made, values)
        told = _told(recipe, made, values)
    return told


# -- What was made --------------------------------------------------------------------------------


def _record(obj: bpy.types.Object) -> dict[str, Any] | None:
    raw = obj.get(RECORD)
    if not isinstance(raw, str):
        return None
    try:
        record = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return cast("dict[str, Any]", record) if isinstance(record, dict) and {"recipe", "settings", "base"} <= set(record) else None


def made_of(obj: bpy.types.Object | None) -> bpy.types.Object | None:
    """The object of the thing a recipe made that this is, or is a part of; None when there is none."""
    at = obj
    while at is not None:
        root = at.get(_OF)
        if isinstance(root, bpy.types.Object) and _record(root) is not None:
            return root
        if _record(at) is not None:
            return at
        at = at.parent
    return None


def _made(obj: object) -> tuple[bpy.types.Object, dict[str, Any]]:
    if not isinstance(obj, bpy.types.Object):
        raise TypeError(f"obj must be an object, not {shown(obj)}")
    root = made_of(obj)
    record = None if root is None else _record(root)
    if root is None or record is None:
        raise ValueError(f"obj: {obj.name!r} was not made by a recipe")
    return root, record


def parts_of(obj: bpy.types.Object) -> list[bpy.types.Object]:
    """
    All the objects of a thing a recipe made, its own first.

    :raises TypeError: For something that is not an object.
    :raises ValueError: For an object no recipe made.
    """
    root = _made(obj)[0]
    return [root, *(other for other in bpy.data.objects if other != root and other.get(_OF) == root)]


@returns(dynamic=True)
def settings(obj: bpy.types.Object) -> dict[str, Any]:
    """
    The settings a thing was made with. ``recipe`` is not among them: see the object's custom property.

    :raises TypeError: For something that is not an object.
    :raises ValueError: For an object no recipe made.
    """
    root, record = _made(obj)
    return {**record["settings"], **{key: value.name for key, value in _objects_of(root, record).items()}}


def recipe_of(obj: bpy.types.Object) -> str:
    """The name of the recipe that made an object."""
    return str(_made(obj)[1]["recipe"])


def _objects_of(root: bpy.types.Object, record: Mapping[str, Any]) -> dict[str, bpy.types.Object]:
    """The objects it was made with, whatever they are called now."""
    held = {key: root.get(SLIDER + key) for key in record["settings"]}
    return {key: value for key, value in held.items() if isinstance(value, bpy.types.Object)}


def edited(obj: bpy.types.Object) -> list[str]:
    """
    The parts of a made thing that were worked on by hand since: remodelled, moved within it, given
    another material, or taken away. Making it again would lose that. Moving it whole does not count.

    :raises TypeError: For something that is not an object.
    :raises ValueError: For an object no recipe made.
    """
    root, record = _made(obj)
    parts = parts_of(root)
    changed = [part.name for part in parts if part.get(_MARK) != object_fingerprint(part, place=part != root).hex()]
    missing = int(record.get("parts", len(parts))) - len(parts)
    return changed + ([f"{missing} taken away"] if missing > 0 else [])


@returns("object", "recipe", "settings", "objects", "size", "seconds")
def change(obj: bpy.types.Object, settings: Mapping[str, Any] | None = None, *, force: bool = False) -> dict[str, Any]:
    """
    Make a thing again with other settings, where it stands now, under the same names. What pointed to
    its parts (a parent, a constraint, a modifier) points to the new ones.

    :param obj: The thing, or any part of it.
    :param settings: The settings to change; the others stay. None makes it again as it is, with the recipe
        as it is now.
    :param force: Also when parts were worked on by hand (``edited``), which is lost.
    :return: What ``make`` returns.
    :raises RecipeError: When its code fails, with the line. The thing is as it was then.
    :raises TypeError: For something that is not an object, or an argument of the wrong type.
    :raises ValueError: For an object no recipe made, an unknown setting, a value out of range, a recipe
        that is gone, or parts worked on by hand without ``force``.
    """
    root, record = _made(obj)
    recipe = _recipe(record["recipe"])
    _ready()
    given = _plain(_filled(recipe, settings, {**record["settings"], **_objects_of(root, record)}))
    if not force:
        by_hand = edited(root)
        if by_hand:
            raise ValueError(f"obj: {root.name!r} was worked on by hand ({', '.join(by_hand[:4])}); force=True makes it "
                             "again and loses that")
    name = root.name
    with _whole():
        root = bpy.data.objects[name]
        made = _again(recipe, root, record, _filled(recipe, given))
        told = _told(recipe, made, _filled(recipe, given))
    return told


def _again(recipe: _Recipe, root: bpy.types.Object, record: Mapping[str, Any], values: Mapping[str, Any]) -> _Made:
    layer = bpy.context.view_layer
    old = parts_of(root)
    own = {part.session_uid for part in old}
    if any(isinstance(value, bpy.types.Object) and value.session_uid in own for value in values.values()):
        raise ValueError("settings: it cannot work on a part of itself")
    place = root.matrix_world @ Matrix(record["base"]).inverted_safe()
    parent, kind, bone, inverse = root.parent, root.parent_type, root.parent_bone, root.matrix_parent_inverse.copy()
    was_active = layer.objects.active is not None and layer.objects.active.session_uid in own
    was_selected = any(part.select_get() for part in old if part.name in layer.objects)
    # By the name the code gives them: that is the same each time.
    before: dict[str, bpy.types.Object] = {}
    for part in old:
        _ = before.setdefault("" if part == root else str(part.get(_PART, part.name)), part)
    kept_names = {key: part.name for key, part in before.items()}
    homes = {key: list(part.users_collection) for key, part in before.items()}

    made = _perform(recipe, values)
    if made.root is None:
        raise RecipeError(f"{recipe.name}: with these settings it makes nothing")
    after = {"" if part == made.root else str(part.get(_PART, part.name)): part for part in made.parts}
    ours = {c.session_uid for part in old for c in part.users_collection}
    for key, part in after.items():
        there = homes.get(key, homes[""])
        if key in before:
            for home in there:  # the old one's place in it is passed on, and would be a second one
                if part.name in home.objects:
                    home.objects.unlink(part)
            before[key].user_remap(part)
        for home in there:
            if part.name not in home.objects:
                home.objects.link(part)
        for home in list(part.users_collection):
            if home not in there and home.session_uid not in ours and len(there):
                home.objects.unlink(part)
    _removed(old)
    for key, part in after.items():
        if key in kept_names:
            part.name = kept_names[key]
    new = made.root
    if parent is not None:
        new.parent, new.parent_type, new.parent_bone, new.matrix_parent_inverse = parent, kind, bone, inverse
    new.matrix_world = place @ made.base
    layer.update()
    if was_selected or was_active:
        for part in made.parts:
            part.select_set(was_selected and part == new)
        if was_active:
            layer.objects.active = new
    _remember(recipe, made, values)
    return made


def _removed(old: Sequence[bpy.types.Object]) -> None:
    """Take objects away, with what only they used."""
    blocks: dict[int, bpy.types.ID] = {}
    for obj in old:
        data = cast("bpy.types.ID | None", obj.data)
        used = [data, *(slot.material for slot in obj.material_slots)]
        for owner in (obj, data):
            animation = getattr(owner, "animation_data", None)
            used.append(None if animation is None else animation.action)
        blocks.update((block.session_uid, block) for block in used if block is not None and block.library is None)
    empty = {c.session_uid: c for obj in old for c in obj.users_collection if c != bpy.context.scene.collection}
    bpy.data.batch_remove(list(old))
    for _round in range(2):  # a mesh, then the materials it had
        spent = [uid for uid, block in blocks.items() if block.users == 0]
        bpy.data.batch_remove([blocks.pop(uid) for uid in spent])
    for home in empty.values():
        if not home.all_objects and home.name in bpy.data.collections and home != bpy.context.collection:
            bpy.data.collections.remove(home)


# -- Trying (in a Blender of its own) --------------------------------------------------------------


def _try(job: Mapping[str, Any]) -> dict[str, Any]:
    """
    Try a recipe in this Blender, which is a separate one with nothing in it: ``makes`` and ``warnings``, or
    ``error``. Called by ``_recipe_runner.py``.
    """
    from . import image
    from ._eye import _overview, see
    from ._file_summary import compare, summarize
    from .pointing import _drawn

    path = Path(job["recipe"])
    recipe = _parsed(path, path.read_text(encoding="utf-8"))
    bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
    if job["given"]:
        with bpy.data.libraries.load(job["given"]) as (there, here):
            here.objects = list(there.objects)
        for obj in here.objects:
            bpy.context.scene.collection.objects.link(cast("bpy.types.Object", obj))
    # Something that is none of its business: it must be there, and the same, after.
    mesh = bpy.data.meshes.new("Bystander")
    mesh.from_pydata([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)], [], [(0, 1, 2)])
    mesh.materials.append(bpy.data.materials.new("Bystander"))
    bystander = bpy.data.objects.new("Bystander", mesh)
    bystander.location = (0.0, 0.0, -50.0)
    bpy.context.scene.collection.objects.link(bystander)
    bpy.context.view_layer.update()
    start = checkpoint.push("start")
    before = summarize()
    values = _filled(recipe, job["examples"])
    try:
        made = _perform(recipe, values)
    except RecipeError as error:
        return {"error": f"{error} (tried on its own, in an empty file)"}
    after = summarize()
    touched = compare(before, after, 50)
    others = [name for name in [*touched["changed"], *(f"{kind}:{name}" for kind, names in touched["removed"].items() for name in names)]
              if name.partition(":")[2] == "Bystander"]
    if others:
        return {"error": f"{recipe.name}: it changes things it did not make: it reaches for everything in the file (a loop over "
                         "bpy.data.objects, or select all) where it should name what it made"}
    if made.root is None and not (touched["changed"] or touched["added"]):
        return {"error": f"{recipe.name}: it makes nothing"}
    told = _told(recipe, made, values)
    makes = {key: told[key] for key in ("objects", "size", "seconds")}

    warnings: list[str] = []
    if made.root is not None:
        made.root.matrix_world = Matrix.Translation((0.0, 0.0, -100.0)) @ made.base
        first = len(made.parts), sorted(str(part[_PART]) for part in made.parts)
        try:
            second = _perform(recipe, _filled(recipe, job["examples"]))
        except RecipeError as error:
            return {"error": f"{error} (the second time it was made in one file; the first went well)"}
        if (len(second.parts), sorted(str(part[_PART]) for part in second.parts)) != first:
            return {"error": f"{recipe.name}: made a second time in one file it makes {len(second.parts)} objects, not "
                             f"{first[0]}: it mixes up its own things with those already there"}
    checkpoint.restore(start)
    _ = _perform(recipe, _filled(recipe, job["examples"]))
    bpy.data.objects.remove(bpy.data.objects["Bystander"])
    bpy.context.view_layer.update()
    if told["object"] is not None or job["examples"]:
        for obj in list(bpy.context.view_layer.objects.selected):
            obj.select_set(False)  # no outline round it
        _ = image.write(job["picture"], _drawn(see(_overview(320)), [], []), origin="TOP")

    base = _settled(after)
    until = time.perf_counter() + float(job["seconds"])
    left: list[str] = []
    for key, setting in recipe.settings.items():
        same = True
        others_ = _others(setting)
        for other in others_:
            if time.perf_counter() + float(told["seconds"]) > until:
                left.append(key)
                same = False
                break
            checkpoint.restore(start)
            try:
                _ = _perform(recipe, {**_filled(recipe, job["examples"]), key: other})
            except RecipeError as error:
                warnings.append(f"with {key}={shown(other)}: {str(error).removeprefix(recipe.name + ': ')}")
                same = False
                continue
            same = same and _settled(summarize()) == base
        if same and others_:
            warnings.append(f"{key} changes nothing (tried {', '.join(map(shown, others_))})")
    if left:
        warnings.append(f"there was no time to try {', '.join(dict.fromkeys(left))}")
    return {"makes": makes, "warnings": warnings}


def _settled(summary: Mapping[str, Mapping[str, Mapping[str, bytes]]]) -> dict[str, dict[str, dict[str, bytes]]]:
    """A summary without the notes a recipe leaves on what it makes."""
    return {kind: {name: {aspect: value for aspect, value in aspects.items() if aspect != "custom_properties"}
                   for name, aspects in blocks.items()} for kind, blocks in summary.items()}


def _others(setting: _Setting) -> list[Value]:
    """Values to try a setting with besides its default: the ends of its range."""
    default = setting.default
    if isinstance(default, bool):
        return [not default]
    if setting.kind == "CHOICE":
        return [choice for choice in setting.choices if choice != default][:6]
    if isinstance(default, (int, float)):
        step: float = max(1, abs(default) // 4) if setting.kind == "INT" else 0.25 * abs(default) or 0.5
        ends: list[float] = [end for end in (setting.low, setting.high) if end is not None and end != default]
        if setting.high is None:
            ends.append(default + step)
        return [math.floor(end) if setting.kind == "INT" else float(end) for end in ends if end != default]
    if setting.kind == "COLOR":
        return [tuple(1.0 - part if abs(part - 0.5) > 0.1 else 0.9 for part in cast("tuple[float, ...]", default))]
    if setting.kind == "VECTOR":
        return [tuple(min(part + 0.25 * (abs(part) or 1.0), math.inf if setting.high is None else setting.high)
                      for part in cast("tuple[float, ...]", default))]
    if setting.kind == "TEXT":
        return [f"{default} 2"]
    return []
