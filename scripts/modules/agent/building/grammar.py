# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
A split grammar for facades: rules that cut a rectangle into parts until every part is a
terminal (``TERMINALS``), each kept as a ``Cell``.

Rules are JSON-able dicts, by name:

- ``{"split": "X" | "Y", "parts": [{"size": ..., "rule": name}, ...]}`` cuts the rectangle across
  its width (X, parts left to right) or up its height (Y, parts bottom to top). A part's size is
  ``"<m>m"`` (that many metres), ``"<w>r"`` (a weight: the parts share what the metre-sized
  parts leave, in proportion) or ``"~<m>m"`` (repeated as often as it fits, about ``m`` each,
  stretched to fill what the metre-sized parts leave). A split has repeated or weighted parts,
  not both. A repeated part's ``rule`` may be a list of names, used in turn (``["bay", "bay",
  "oriel"]``: every third repeat an oriel). A part naming a terminal may give ``"args"``, a dict
  passed to that terminal's builder. A split whose parts are all metre-sized must fill its
  rectangle: give one a weight or a repeat to take up the rest.
- ``{"choose": [{"rule": name, "weight": w}, ...]}`` picks one option for the whole rectangle,
  at random by the seed (with ``"args"`` like a part).

A rule must not lead back to itself, directly or through others: rules cut down to terminals.

Typical use::

    rules = {"facade": {"split": "Y", "parts": [{"size": "3m", "rule": "ground"}, {"size": "~3m", "rule": "WINDOW"}]},
             "ground": {"choose": [{"rule": "DOOR", "weight": 1}, {"rule": "SHOPFRONT", "weight": 2}]}}
    cells = agent.building.grammar.evaluate(rules, "facade", 6.0, 9.0, seed=1)
"""

from __future__ import annotations

__all__ = ("SPLITS", "TERMINALS", "Cell", "evaluate")

import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from .._numbers import number, seeded, shown
from ..schema import suggest

#: The parts a grammar ends in, each a mesh piece ``building.facade`` builds.
TERMINALS: tuple[str, ...] = ("WALL", "WINDOW", "DOOR", "ARCH_WINDOW", "BAY_WINDOW", "CORNICE", "BALCONY",
                              "SHOPFRONT", "PILLAR", "SIGN", "CURTAIN_WALL", "EAVE", "LATTICE_WINDOW", "POST",
                              "TRACERY_WINDOW", "POINTED_DOOR", "BUTTRESS", "PIER", "STEEL_WINDOW", "ROLLER_DOOR")
#: The ways a rule splits: across the width (X) or up the height (Y).
SPLITS: tuple[str, ...] = ("X", "Y")

_SIZE = re.compile(r"^(~?)(\d+(?:\.\d*)?|\.\d+)([mr])$")
_MOST_DEPTH = 64  # rules within rules
_MOST_CELLS = 100_000
_MOST_SIZE = 100_000.0  # metres
_LEAST = 1e-6  # metres: a part narrower than this is dropped


@dataclass(frozen=True)
class Cell:
    """
    A terminal's rectangle on the facade, in metres from its bottom-left corner.

    :param rule: The terminal (one of ``TERMINALS``).
    :param x: Its left edge.
    :param y: Its bottom edge.
    :param w: Its width.
    :param h: Its height.
    :param path: The rules that led to it, ``/``-separated from the start rule, each repeat's
        index after ``#`` (``"facade/floor#2/bay#0/WINDOW"``).
    :param args: The ``args`` its part gave, for the terminal's builder.
    """

    rule: str
    x: float
    y: float
    w: float
    h: float
    path: str = ""
    args: Mapping[str, Any] = field(default_factory=dict[str, Any])


@dataclass(frozen=True)
class _Part:
    kind: str  # "m", "r" or "~"
    amount: float
    rules: tuple[str, ...]
    args: Mapping[str, Any]


@dataclass(frozen=True)
class _Split:
    axis: str
    parts: tuple[_Part, ...]


@dataclass(frozen=True)
class _Choice:
    options: tuple[tuple[str, float, Mapping[str, Any]], ...]


def _args(value: object, where: str, rules: Sequence[str]) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"{where}: args must be a dict, not {shown(value)}")
    if any(name not in TERMINALS for name in rules):
        raise ValueError(f"{where}: args are for terminals; {', '.join(n for n in rules if n not in TERMINALS)} is a rule")
    return dict(cast(Mapping[str, Any], value))


def _size(value: object, where: str) -> tuple[str, float]:
    if not isinstance(value, str):
        raise TypeError(f"{where}: size must be a string such as '3m', '1r' or '~3m', not {shown(value)}")
    found = _SIZE.match(value.strip())
    if found is None or (found.group(1) and found.group(3) == "r"):
        raise ValueError(f"{where}: size must be '<metres>m', '<weight>r' or '~<metres>m', not {value!r}")
    amount = float(found.group(2))
    if not 0.0 < amount <= _MOST_SIZE:
        raise ValueError(f"{where}: size must be over 0 and at most {_MOST_SIZE:g}, not {value!r}")
    return ("~" if found.group(1) else found.group(3)), amount


def _names(value: object, where: str, repeated: bool) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    if repeated and isinstance(value, Sequence) and value and all(isinstance(v, str) for v in value):
        return tuple(cast(Sequence[str], value))
    what = "a rule name or, for a repeated part, a list of them" if repeated else "a rule name"
    raise TypeError(f"{where}: rule must be {what}, not {shown(value)}")


def _compile(name: str, rule: object) -> _Split | _Choice:
    if not isinstance(rule, Mapping):
        raise TypeError(f"rule {name!r} must be a dict, not {shown(rule)}")
    body = cast(Mapping[str, object], rule)
    if "split" in body:
        extra = sorted(set(body) - {"split", "parts"})
        if extra:
            raise ValueError(f"rule {name!r}: unknown key {extra[0]!r}; a split has 'split' and 'parts'")
        axis = body["split"]
        if axis not in SPLITS:
            raise ValueError(f"rule {name!r}: split must be 'X' or 'Y', not {shown(axis)}")
        given = body.get("parts")
        if isinstance(given, str | bytes | Mapping) or not isinstance(given, Sequence) or not given:
            raise ValueError(f"rule {name!r}: parts must be a non-empty list")
        parts: list[_Part] = []
        for k, entry in enumerate(given):
            where = f"rule {name!r} part {k}"
            if not isinstance(entry, Mapping):
                raise TypeError(f"{where} must be a dict with 'size' and 'rule', not {shown(entry)}")
            part = cast(Mapping[str, object], entry)
            unknown = sorted(set(part) - {"size", "rule", "args"})
            if unknown:
                raise ValueError(f"{where}: unknown key {unknown[0]!r}; a part has 'size', 'rule' and 'args'")
            kind, amount = _size(part.get("size"), where)
            rules = _names(part.get("rule"), where, kind == "~")
            parts.append(_Part(kind, amount, rules, _args(part.get("args"), where, rules)))
        kinds = {part.kind for part in parts}
        if {"~", "r"} <= kinds:
            raise ValueError(f"rule {name!r}: a split has repeated (~) or weighted (r) parts, not both")
        return _Split(cast(str, axis), tuple(parts))
    if "choose" in body:
        if len(body) != 1:
            raise ValueError(f"rule {name!r}: a choice has only 'choose'")
        given = body["choose"]
        if isinstance(given, str | bytes | Mapping) or not isinstance(given, Sequence) or not given:
            raise ValueError(f"rule {name!r}: choose must be a non-empty list of options")
        options: list[tuple[str, float, Mapping[str, Any]]] = []
        for k, entry in enumerate(given):
            where = f"rule {name!r} option {k}"
            if not isinstance(entry, Mapping):
                raise TypeError(f"{where} must be a dict with 'rule' and 'weight', not {shown(entry)}")
            option = cast(Mapping[str, object], entry)
            unknown = sorted(set(option) - {"rule", "weight", "args"})
            if unknown:
                raise ValueError(f"{where}: unknown key {unknown[0]!r}; an option has 'rule', 'weight' and 'args'")
            (target,) = _names(option.get("rule"), where, False)
            weight = number(option.get("weight", 1.0), f"{where} weight", low=0.0)
            options.append((target, weight, _args(option.get("args"), where, (target,))))
        if sum(weight for _target, weight, _args_ in options) <= 0.0:
            raise ValueError(f"rule {name!r}: the options' weights add up to 0")
        return _Choice(tuple(options))
    raise ValueError(f"rule {name!r} must have 'split' or 'choose'")


def _targets(rule: _Split | _Choice) -> list[str]:
    """The rules (and terminals) ``rule`` names."""
    if isinstance(rule, _Split):
        return [target for part in rule.parts for target in part.rules]
    return [target for target, _weight, _args_ in rule.options]


def _refuse_loops(found: Mapping[str, _Split | _Choice]) -> None:
    """Raise naming the first rule that leads back to itself: such rules would cut forever."""
    done: set[str] = set()
    for root in found:
        if root in done:
            continue
        path = [root]
        todo: list[Iterator[str]] = [iter(_targets(found[root]))]
        while todo:  # depth first, without Python's recursion limit
            target = next(todo[-1], None)
            if target is None:
                done.add(path.pop())
                _ = todo.pop()
            elif target in path:
                loop = " -> ".join([*path[path.index(target):], target])
                raise ValueError(f"rule {target!r} leads back to itself ({loop}); rules must not loop")
            elif target in found and target not in done:
                path.append(target)
                todo.append(iter(_targets(found[target])))


def _compiled(rules: object) -> dict[str, _Split | _Choice]:
    if not isinstance(rules, Mapping):
        raise TypeError(f"rules must be a dict of name -> rule, not {shown(rules)}")
    found: dict[str, _Split | _Choice] = {}
    for name, rule in cast(Mapping[object, object], rules).items():
        if not isinstance(name, str) or not name:
            raise TypeError(f"rule names must be non-empty strings, not {shown(name)}")
        if name in TERMINALS:
            raise ValueError(f"rule {name!r} has a terminal's name")
        found[name] = _compile(name, rule)
    for name, rule in found.items():
        for target in _targets(rule):
            if target not in found and target not in TERMINALS:
                known = [*found, *TERMINALS]
                raise ValueError(f"rule {name!r} names an unknown rule {target!r}{suggest(target, known)}")
    _refuse_loops(found)
    return found


def _given_args(rules: object) -> list[tuple[str, str, Mapping[str, Any]]]:  # pyright: ignore[reportUnusedFunction] (facade checks the args with it)
    """
    Every terminal the rules give ``args`` to, on each part and option whether a seed would pick
    it or not: (``<rule>/<terminal>``, the terminal, its args).
    """
    found: list[tuple[str, str, Mapping[str, Any]]] = []
    for name, rule in _compiled(rules).items():
        given = ([(target, part.args) for part in rule.parts for target in part.rules] if isinstance(rule, _Split)
                 else [(target, args) for target, _weight, args in rule.options])
        found.extend((f"{name}/{target}", target, args) for target, args in given if args)
    return found


def _sizes(split: _Split, extent: float, name: str) -> list[tuple[_Part, int, float]]:
    """Each part's slices along the split: (part, repeat index, size)."""
    fixed = sum(part.amount for part in split.parts if part.kind == "m")
    if fixed > extent + 1e-9:
        raise ValueError(f"rule {name!r}: its metre-sized parts take {fixed:g} m of {extent:g} m")
    if fixed < extent - 1e-6 and all(part.kind == "m" for part in split.parts):  # else a hole in the facade
        raise ValueError(f"rule {name!r}: its parts are all metre-sized and take {fixed:g} m of {extent:g} m; "
                         "give one a weight ('1r') or a repeat ('~') to fill the rest")
    left = max(extent - fixed, 0.0)
    weights = sum(part.amount for part in split.parts if part.kind == "r")
    nominal = sum(part.amount for part in split.parts if part.kind == "~")
    slices: list[tuple[_Part, int, float]] = []
    for part in split.parts:
        if part.kind == "m":
            slices.append((part, 0, part.amount))
        elif part.kind == "r":
            slices.append((part, 0, left * part.amount / weights))
        else:
            share = left * part.amount / nominal  # repeated parts share what is left by their nominal sizes
            repeats = share / part.amount
            if repeats > _MOST_CELLS:  # refused before any is made (and before an infinite count)
                raise ValueError(f"rule {name!r}: its ~{part.amount:g}m part would repeat {repeats:.3g} times in "
                                 f"{share:g} m, over the {_MOST_CELLS} cells the rules may make")
            count = max(1, math.floor(repeats + 1e-9))
            slices.extend((part, k, share / count) for k in range(count))
    return slices


def evaluate(rules: Mapping[str, Mapping[str, Any]], start: str, width: float, height: float, *,
             seed: int = 0) -> list[Cell]:
    """
    Apply ``rules`` from ``start`` to a ``width`` x ``height`` rectangle until every part is a
    terminal.

    :param rules: Rule name -> rule (see the module's description). Names must not be terminals'.
    :param start: The rule (or terminal) the whole rectangle starts as.
    :param width: The rectangle's width in metres, over 0 and at most 100,000.
    :param height: Its height in metres, over 0 and at most 100,000.
    :param seed: Picks the ``choose`` options; the same seed gives the same cells.
    :return: The terminal cells, in the order the rules made them (depth first; parts left to
        right, bottom to top). Parts under 1e-6 m are dropped.
    :raises TypeError: For a rule, part, size or name of the wrong type.
    :raises ValueError: For an unknown rule (named), a rule that leads back to itself, a bad size
        or split, metre-sized parts that do not fit (or, alone in a split, do not fill it), rules
        nested over 64 deep, or over 100,000 cells (a repeat that would make them is refused before
        it is made).
    """
    compiled = _compiled(rules)
    if not isinstance(cast(object, start), str) or (start not in compiled and start not in TERMINALS):
        known = [*compiled, *TERMINALS]
        raise ValueError(f"start: unknown rule {start!r}{suggest(str(start), known)}")
    wide = number(width, "width", low=0.0, high=_MOST_SIZE, above=True)
    tall = number(height, "height", low=0.0, high=_MOST_SIZE, above=True)
    chance = seeded(seed)
    cells: list[Cell] = []

    def apply(name: str, x: float, y: float, w: float, h: float, path: str, args: Mapping[str, Any],
              depth: int) -> None:
        if w < _LEAST or h < _LEAST:
            return
        if name in TERMINALS:
            cells.append(Cell(name, x, y, w, h, path, args))
            if len(cells) > _MOST_CELLS:
                raise ValueError(f"the rules make over {_MOST_CELLS} cells; is a repeated size too small?")
            return
        if depth > _MOST_DEPTH:
            raise ValueError(f"rule {name!r} is nested over {_MOST_DEPTH} deep")
        rule = compiled[name]
        if isinstance(rule, _Choice):
            pick = chance.random() * sum(weight for _target, weight, _args_ in rule.options)
            for k, (target, weight, option_args) in enumerate(rule.options):
                pick -= weight
                if pick < 0.0 or k == len(rule.options) - 1:  # the last option takes any rounding left
                    apply(target, x, y, w, h, f"{path}/{target}", option_args, depth + 1)
                    return
            return
        at = x if rule.axis == "X" else y
        for part, index, size in _sizes(rule, w if rule.axis == "X" else h, name):
            target = part.rules[index % len(part.rules)]
            step = f"{path}/{target}#{index}" if part.kind == "~" else f"{path}/{target}"
            if rule.axis == "X":
                apply(target, at, y, size, h, step, part.args, depth + 1)
            else:
                apply(target, x, at, w, size, step, part.args, depth + 1)
            at += size

    apply(start, 0.0, 0.0, wide, tall, start, {}, 0)
    return cells
