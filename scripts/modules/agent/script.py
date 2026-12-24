# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Scripts run with ``blender --background --python script.py -- --option value``: their options,
a clean file to start from, and a result the MCP server (or any caller) can read.

The whole of a script::

    import agent

    @agent.script.main(size=512, views=["front", "back"], fast=False)
    def run(args):
        # args == {"size": 512, "views": ["front", "back"], "fast": False}, from the command line
        ...
        return {"objects": len(bpy.data.objects)}

``main`` runs ``run`` only when the file is the script Blender was started with; imported, it
does nothing. It starts from an empty file only in ``--background`` with no .blend given:
``blender -b scene.blend --python script.py`` works on scene.blend, and a script run from the
Text Editor never throws away the open file. The result is printed as one line,
``RESULT_PREFIX`` and JSON; an exception as ``ERROR_PREFIX`` and JSON (``message``,
``traceback``), after which Blender exits with 1.
"""

from __future__ import annotations

__all__ = (
    "ERROR_PREFIX",
    "RESULT_PREFIX",
    "args",
    "emit",
    "main",
    "reset",
    "select_only",
)

import json
import math
import sys
import traceback
from collections.abc import Callable, Iterable, Mapping
from typing import Any, cast

import bpy

from ._result import returns
from .schema import suggest

#: Lines the MCP server reads from Blender's output; keep in step with its
#: ``tools_helpers/blender_cli.py``.
RESULT_PREFIX = "__BLMCP_RESULT__"
ERROR_PREFIX = "__BLMCP_ERROR__"

_TRUE = ("1", "true", "yes", "on")
_FALSE = ("0", "false", "no", "off")


def _usage(defaults: dict[str, object]) -> str:
    parts: list[str] = []
    for name, default in defaults.items():
        option = "--" + name.replace("_", "-")
        if isinstance(default, bool):
            parts.append(f"[{option} | --no-{option[2:]}]")
        elif isinstance(default, (list, tuple)):
            parts.append(f"[{option} a,b,...]")
        else:
            kind = type(default).__name__ if default is not None else "str"
            parts.append(f"[{option} {kind.upper()}]")
    return "usage: blender --background --python <script> -- " + " ".join(parts)


def _fail(defaults: dict[str, object], message: str) -> SystemExit:
    text = f"{message}\n{_usage(defaults)}"
    print(text, file=sys.stderr, flush=True)
    # The error line too, so the MCP server and a job report what was wrong, not only exit code 2.
    print(ERROR_PREFIX + json.dumps({"message": text, "traceback": ""}), flush=True)
    return SystemExit(2)


def _convert(name: str, default: object, text: str) -> object:
    """``text`` as the type of ``default``; ``ValueError`` if it is not one."""
    if isinstance(default, bool):
        lowered = text.lower()
        if lowered in _TRUE or lowered in _FALSE:
            return lowered in _TRUE
        raise ValueError(f"--{name} takes no value (or one of {', '.join(_TRUE + _FALSE)}), not {text!r}")
    if isinstance(default, (list, tuple)):
        items: list[Any] = list(default)  # pyright: ignore[reportUnknownArgumentType]
        sample: object = items[0] if items else ""
        parts = [_convert(name, sample, part.strip()) for part in text.split(",") if part.strip()]
        return tuple(parts) if isinstance(default, tuple) else parts
    kind = type(default) if isinstance(default, (int, float)) else str
    needs = f"--{name} needs {'an' if kind is int else 'a'} {kind.__name__}, not {text!r}"
    try:
        value = kind(text)
    except ValueError:
        raise ValueError(needs) from None
    if isinstance(value, float) and math.isnan(value):
        raise ValueError(needs)
    return value


@returns(dynamic=True)
def args(**defaults: object) -> dict[str, object]:
    """
    The script's options, from the command line after ``--``.

    Each keyword names an option and gives its default, whose type is the option's type:
    ``size=512`` takes ``--size 1024``; ``fast=False`` takes ``--fast`` and ``--no-fast``;
    ``views=["front"]`` takes ``--views front,back`` (the items have the type of the default's
    first item, else ``str``; a tuple default gives a tuple); a ``None`` default takes text; a
    float option refuses ``nan``. Underscores in names are dashes
    on the command line (``texture_size`` is ``--texture-size``), and ``--name=value`` works too.

    :return: Every option, given or not.
    :raises SystemExit: With code 2, after printing a usage line to stderr and the error line
        (``ERROR_PREFIX`` and JSON) to stdout, for an unknown option, a value of the wrong type,
        or a missing value.
    """
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parsed: dict[str, object] = dict(defaults)
    by_option = {name.replace("_", "-"): name for name in defaults}
    i = 0
    while i < len(argv):
        word = argv[i]
        i += 1
        if not word.startswith("--") or word == "--":
            raise _fail(defaults, f"unexpected argument {word!r}")
        option, has_value, value = word[2:].partition("=")
        negated = option.startswith("no-") and option[3:] in by_option and isinstance(defaults[by_option[option[3:]]], bool)
        name = by_option.get(option[3:] if negated else option)
        if name is None:
            raise _fail(defaults, f"unknown option --{option}{suggest(option, list(by_option))}")
        default = defaults[name]
        if isinstance(default, bool) and not has_value:
            parsed[name] = not negated
            continue
        if negated:
            raise _fail(defaults, f"--no-{option[3:]} takes no value")
        if not has_value:
            if i >= len(argv):
                raise _fail(defaults, f"--{option} needs a value")
            value = argv[i]
            i += 1
        try:
            parsed[name] = _convert(option, default, value)
        except ValueError as ex:
            raise _fail(defaults, str(ex)) from None
    return parsed


def reset(*, units: str = "METRIC", scale_length: float = 1.0) -> None:
    """
    Start from an empty file with factory settings (no cube, camera or light, no user
    preferences) and set the scene's units.

    :param units: ``"METRIC"``, ``"IMPERIAL"`` or ``"NONE"``.
    :param scale_length: The unit scale.
    """
    _ = bpy.ops.wm.read_factory_settings(use_empty=True)
    unit_settings = bpy.context.scene.unit_settings
    unit_settings.system = units
    unit_settings.scale_length = scale_length


def _object(item: bpy.types.Object | str) -> bpy.types.Object:
    if isinstance(item, bpy.types.Object):
        return item
    obj = bpy.data.objects.get(item)
    if obj is None:
        raise ValueError(f"no object {item!r}{suggest(item, bpy.data.objects.keys())}")
    return obj


def select_only(objects: Iterable[bpy.types.Object | str], *, active: bpy.types.Object | str | None = None) -> None:
    """
    Select exactly ``objects`` in the view layer, and make ``active`` (else the first of them)
    the active object, as operators expect.

    :raises ValueError: An unknown name, or an object not in the view layer.
    """
    chosen = [_object(item) for item in objects]
    view_layer = bpy.context.view_layer
    for obj in chosen:
        if view_layer.objects.get(obj.name) is not obj:
            raise ValueError(f"{obj.name!r} is not in the view layer {view_layer.name!r}")
    for obj in view_layer.objects:
        obj.select_set(False)
    for obj in chosen:
        obj.select_set(True)
    if active is not None:
        view_layer.objects.active = _object(active)
    elif chosen:
        view_layer.objects.active = chosen[0]


def emit(value: object) -> None:
    """Print ``value`` as the script's result: ``RESULT_PREFIX`` and JSON on one line."""
    print(RESULT_PREFIX + json.dumps(value, default=repr), flush=True)


_reset_file = reset


def _may_reset() -> str | None:
    """Why the open file must be kept (a window, or a .blend Blender opened); None to reset."""
    if not bpy.app.background:
        return "Blender has a window"
    if bpy.data.filepath:
        return f"Blender opened {bpy.data.filepath}"
    return None


def main(*, reset: bool = True, options: Mapping[str, object] | None = None,
         **defaults: object) -> Callable[[Callable[[dict[str, object]], object]], Callable[[dict[str, object]], object]]:
    """
    Make ``run(args)`` a script: when its file is the one Blender runs (``__main__``), parse the
    options (``args(**defaults)``), start from an empty file (``reset``), run, and ``emit`` the
    result. An exception prints ``ERROR_PREFIX`` and JSON (``message``, ``traceback``) and exits
    Blender with 1; a usage error exits with 2. Imported, the function is returned unchanged.

    :param reset: Start from an empty file first (``agent.script.reset()``), but only in
        ``--background`` with no .blend opened: otherwise the open file is kept (and stderr says
        so), so a script run from the Text Editor or on a given file never discards it.
    :param options: More options and their defaults, for an option named like a parameter of
        ``main`` itself: ``main(options={"reset": False})`` takes ``--reset``.
    :param defaults: The options and their defaults, as for ``args``.
    :raises TypeError: ``options`` is not a mapping, or names an option ``defaults`` names too.
    """
    if options is not None and not isinstance(cast(object, options), Mapping):
        raise TypeError(f"options must be a dict of options and defaults, not {type(options).__name__}")
    twice = sorted(set(options or {}) & set(defaults))
    if twice:
        raise TypeError(f"options and the keywords both name {', '.join(twice)}")
    every: dict[str, object] = {**(options or {}), **defaults}

    def decorate(run: Callable[[dict[str, object]], object]) -> Callable[[dict[str, object]], object]:
        if getattr(run, "__module__", None) != "__main__":
            return run
        parsed = args(**every)
        try:
            if reset:
                kept = _may_reset()
                if kept is None:
                    _reset_file()
                else:
                    print(f"agent.script: kept the open file ({kept}); no reset", file=sys.stderr, flush=True)
            value = run(parsed)
        except Exception as ex:  # noqa: BLE001 (every failure becomes the error line and exit 1)
            text = traceback.format_exc()
            print(text, file=sys.stderr, flush=True)
            print(ERROR_PREFIX + json.dumps({"message": f"{type(ex).__name__}: {ex}", "traceback": text}), flush=True)
            raise SystemExit(1) from None
        emit(value)
        return run

    return decorate
