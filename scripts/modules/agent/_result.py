# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Results that name their keys.

``@returns("islands", "min", "max", ...)`` declares the keys of the dict a function returns.
The declaration is on the function (``__agent_returns__``), ``agent.docs`` lists it, and each
call's dict comes back as a ``Result``: a plain ``dict`` (JSON, pickle and ``isinstance`` see a
dict) whose missing keys raise a ``KeyError`` that lists the keys there are and the closest one.

With ``AGENT_CHECK_RESULTS=1`` in the environment (the test runner sets it) every call is
checked against its declaration: each declared key but the optional ones is present, and no
other key is.
"""

from __future__ import annotations

__all__ = (
    "Result",
    "Returns",
    "describe",
    "returns",
)

import difflib
import functools
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ParamSpec, TypeVar, cast, override

P = ParamSpec("P")
R = TypeVar("R")

#: ``(source, key)`` pairs already hinted about by ``Result.get``.
_hinted: set[tuple[str, str]] = set()


@dataclass(frozen=True)
class Returns:
    """
    The keys of a dict: ``keys`` always there, ``optional`` only sometimes; ``dynamic`` when
    other keys are named by the data (channels, bones). ``children`` describe the dicts (or
    lists of dicts) under some keys; the child ``"*"`` describes every value of a dynamic dict.
    """

    keys: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()
    dynamic: bool = False
    children: dict[str, Returns] = field(default_factory=dict[str, "Returns"])

    @property
    def declared(self) -> tuple[str, ...]:
        return self.keys + self.optional


def _split(keys: Iterable[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Keys ending with ``?`` are optional; ``*`` (other keys, named by the data) is neither."""
    required = tuple(k for k in keys if not k.endswith("?") and k != "*")
    optional = tuple(k[:-1] for k in keys if k.endswith("?"))
    return required, optional


def _shape(keys: Sequence[str], optional: Sequence[str], nested: Mapping[str, Sequence[str]],
           dynamic: bool) -> Returns:
    """
    The declaration as a tree. ``nested`` maps a path of keys (``"area"``, ``"poses"``,
    ``"bones.*"``) to the keys of the dict there; ``*`` stands for every key of a dynamic dict.
    """
    required, marked = _split(keys)
    root = Returns(required, marked + tuple(optional), dynamic)
    for path, child_keys in sorted(nested.items(), key=lambda item: item[0].count(".")):
        node = root
        parts = path.split(".")
        for part in parts[:-1]:
            if part not in node.children:
                if part != "*" and part not in node.declared and not node.dynamic:
                    raise ValueError(f"nested key {path!r}: {part!r} is not one of the declared keys {node.declared}")
                node.children[part] = Returns(dynamic=True)
            node = node.children[part]
        last = parts[-1]
        if last != "*" and last not in node.declared and not node.dynamic:
            raise ValueError(f"nested key {path!r} is not one of the declared keys {node.declared}")
        child_required, child_optional = _split(child_keys)
        node.children[last] = Returns(child_required, child_optional, dynamic="*" in child_keys)
    return root


class _Where:
    """
    Where a part of a result is (``uv.distortion['area']``, ``export.verify['checks'][3]``): kept as
    its parent and key, and spelled out only when a message names it.
    """

    __slots__: tuple[str, ...] = ("_key", "_parent")

    def __init__(self, parent: str | _Where, key: object) -> None:
        self._parent: str | _Where = parent
        self._key: object = key

    @override
    def __str__(self) -> str:
        return f"{self._parent}[{self._key!r}]"


class ResultKeyError(KeyError):
    """A ``KeyError`` whose message reads as written (``KeyError`` shows its argument's repr)."""

    @override
    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


class Result(dict[str, Any]):
    """
    The dict a toolkit function returns. Missing keys raise a ``KeyError`` naming the keys
    there are and the closest; ``get`` of a key the function never returns prints a hint once.
    """

    __slots__: tuple[str, ...] = ("_declaration", "_source")

    def __init__(self, data: Mapping[str, Any], *, source: str | _Where, declaration: Returns | None = None) -> None:
        super().__init__(data)
        self._source: str | _Where = source
        self._declaration: Returns = declaration if declaration is not None else Returns(dynamic=True)

    def __missing__(self, key: object) -> Any:
        keys = [str(k) for k in self]
        known = list(dict.fromkeys(keys + list(self._declaration.declared)))
        listed = ", ".join(keys) or "(none)"
        message = f"{key!r} is not in {self._source}'s result. Keys: {listed}."
        if isinstance(key, str):
            if key in self._declaration.optional:
                message = f"{key!r} is not in this {self._source} result (it is there only sometimes). Keys: {listed}."
            else:
                close = difflib.get_close_matches(key, known, n=1)
                if close:
                    message += f" Did you mean {close[0]!r}?"
        raise ResultKeyError(message)

    @override
    def get(self, key: str, default: Any = None, /) -> Any:
        declaration = self._declaration
        if (key not in self and not declaration.dynamic and key not in declaration.declared
                and (str(self._source), str(key)) not in _hinted):
            _hinted.add((str(self._source), str(key)))
            print(f"agent: {key!r} is not a key of {self._source}'s result "
                  f"(keys: {', '.join(str(k) for k in self) or 'none'})")
        return super().get(key, default)

    @override
    def __reduce__(self) -> tuple[type[dict[str, Any]], tuple[dict[str, Any]]]:
        # A plain dict for pickle and deepcopy: the declaration stays with the function.
        return (dict, (dict(self),))


def _wrap(value: Any, declaration: Returns, source: str | _Where,
          made: dict[int, list[tuple[Returns, Any]]] | None = None) -> Any:
    """
    ``value`` with its dicts (and the dicts in its lists) as ``Result``s of ``source``. A
    ``Result`` another declared function returned becomes this one's. A dict or list found in two
    places of ``value`` declared alike (a check listed under ``checks`` and ``failed``) is one
    object in both; in two places declared differently it is wrapped for each, as each declares it.
    """
    if not isinstance(value, (list, dict)):
        return value
    made = {} if made is None else made  # id of each dict or list of value -> (declaration, wrapped copy)
    copies = made.setdefault(id(cast(object, value)), [])
    for declared, copy in copies:
        if declared == declaration:
            return copy
    if isinstance(value, list):
        items: list[Any] = []
        copies.append((declaration, items))
        for i, item in enumerate(cast("list[Any]", value)):
            items.append(_wrap(item, declaration, _Where(source, i), made))
        return items
    result = Result(value, source=source, declaration=declaration)  # pyright: ignore[reportUnknownArgumentType]
    copies.append((declaration, result))
    for name, child in declaration.children.items():
        if name == "*":
            for key, item in result.items():
                result[key] = _wrap(item, child, _Where(source, key), made)
        elif name in result:
            result[name] = _wrap(result[name], child, _Where(source, name), made)
    return result


def _check(value: Any, declaration: Returns, where: str | _Where) -> None:
    """Raise ``AssertionError`` where ``value`` does not match its declaration."""
    if value is None:
        return
    if isinstance(value, (list, tuple)):
        for i, item in enumerate(value):  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
            _check(item, declaration, _Where(where, i))
        return
    if not isinstance(value, dict):
        raise AssertionError(f"{where} is a {type(value).__name__}, not a dict")  # noqa: TRY004 (every check failure is an AssertionError)
    keys = {str(k) for k in value}  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
    if not declaration.dynamic:
        missing = sorted(set(declaration.keys) - keys)
        extra = sorted(keys - set(declaration.declared))
        if missing or extra:
            raise AssertionError(f"{where} does not match its declared keys: missing {missing}, undeclared {extra}")
    for name, child in declaration.children.items():
        if name == "*":
            for key, item in value.items():  # pyright: ignore[reportUnknownVariableType]
                _check(item, child, _Where(where, cast(object, key)))
        elif name in value:
            _check(value[name], child, _Where(where, name))


def returns(*keys: str, optional: tuple[str, ...] = (), nested: Mapping[str, Sequence[str]] | None = None,
            dynamic: bool = False) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """
    Declare the keys of the dict a function returns.

    :param keys: The keys always present (a key ending with ``?`` is optional).
    :param optional: Keys present only sometimes.
    :param nested: For keys whose value is a dict, or a list of dicts: a path (``"area"``,
        ``"poses"``, ``"bones.*"`` for every value of a dynamic dict) to that dict's keys.
    :param dynamic: Other keys are named by the data (channel names, bone names): they are not
        checked, and ``get`` gives no hint for them.
    """
    declaration = _shape(keys, optional, nested or {}, dynamic)

    def decorate(function: Callable[P, R]) -> Callable[P, R]:
        module = function.__module__.removeprefix("agent.")
        source = f"{module}.{function.__qualname__}"

        @functools.wraps(function)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            value = function(*args, **kwargs)
            if os.environ.get("AGENT_CHECK_RESULTS") == "1":
                _check(value, declaration, f"{source}()")
            wrapped: R = _wrap(value, declaration, source)
            return wrapped

        setattr(wrapper, "__agent_returns__", declaration)  # noqa: B010 (an attribute the type does not declare)
        return wrapper

    return decorate


def _describe_node(declaration: Returns, path: str, lines: list[str]) -> None:
    keys = list(declaration.keys)
    keys += [f"{k} (sometimes)" for k in declaration.optional]
    if declaration.dynamic:
        keys.append("... (more, named by the data)")
    lines.append(f"- {path}: {', '.join(keys)}" if path else f"- {', '.join(keys)}")
    for name, child in declaration.children.items():
        _describe_node(child, f"{path}.{name}" if path else name, lines)


def describe(value: object) -> str:
    """The "Returns" block ``agent.docs`` shows for a function declared with ``returns``; empty if not."""
    declaration = getattr(value, "__agent_returns__", None)
    if not isinstance(declaration, Returns):
        return ""
    lines = ["Returns a dict with the keys (a.b: the keys of the dict, or of each dict in the list, at a):"]
    _describe_node(declaration, "", lines)
    return "\n".join(lines)
