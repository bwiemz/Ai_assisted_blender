# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Write the agent toolkit's API reference as RST, in the layout of Blender's generated Python API
reference, so the MCP server's doc tools (``get_python_api_docs``, ``search_api_docs``) find it.

Usage::

    blender -b --factory-startup --python tools/agent/agent_api_rst.py -- <out_dir>

Writes ``agent.rst`` (the overview and ``agent.docs``), one ``agent.<submodule>.rst`` per
submodule in ``agent.SUBMODULES`` and per public submodule of those (``agent.hero.fit.rst``,
``agent.polish.router.rst``), and ``_agent.rst`` (the native core). The text is the
docstrings, unchanged: they are the reference.
"""

import inspect
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType
from typing import final, override

import _agent
import agent

_INDENT = "   "

#: Longest ``repr`` written for a constant; longer values are described by type and size.
_MAX_REPR = 120

#: Longest default value written in a signature; a longer one is named by its constant, or elided.
_MAX_DEFAULT = 60


@final
class _Shown:
    """A default value standing in for another in a signature, shown as ``text``."""

    def __init__(self, text: str) -> None:
        self.text = text

    @override
    def __repr__(self) -> str:
        return self.text


def _indent(text: str, depth: int = 1) -> str:
    prefix = _INDENT * depth
    return "\n".join(prefix + line if line.strip() else "" for line in text.splitlines())


def _doc(value: object) -> str:
    """The docstring, and for a function declared with ``agent._result.returns``, its keys."""
    doc = inspect.getdoc(value) or ""
    returns = agent._result.describe(value)  # pyright: ignore[reportPrivateUsage] (the toolkit's own generator)
    return f"{doc}\n\n{returns}" if returns else doc


def _default(value: Callable[..., object], default: object) -> object:
    """``default``, or for a long one the name of the module constant it is, else ``...``."""
    if default is inspect.Parameter.empty or len(repr(default)) <= _MAX_DEFAULT:
        return default
    module = sys.modules.get(getattr(value, "__module__", "") or "")
    for name, constant in vars(module).items() if module else ():
        if constant is default and not name.startswith("_"):
            return _Shown(name)
    return _Shown("...")


def _signature(value: Callable[..., object], *, drop_self: bool = False) -> str:
    """The signature with names and defaults only, as Blender's reference writes them."""
    try:
        sig = inspect.signature(value)
    except (TypeError, ValueError):
        return "(...)"
    parameters = [p.replace(annotation=inspect.Parameter.empty, default=_default(value, p.default))
                  for p in sig.parameters.values()]
    if drop_self and parameters and parameters[0].name in {"self", "cls"}:
        parameters = parameters[1:]
    return str(sig.replace(parameters=parameters, return_annotation=inspect.Signature.empty))


def _entry(directive: str, title: str, doc: str, depth: int = 0) -> str:
    head = _indent(f".. {directive}:: {title}", depth) if depth else f".. {directive}:: {title}"
    body = _indent(doc, depth + 1) if doc else ""
    return f"{head}\n\n{body}\n" if body else f"{head}\n"


def _describe(value: object) -> str:
    text = repr(value)
    if len(text) <= _MAX_REPR:
        return f"Value: ``{text}``"
    if isinstance(value, dict):
        keys = [str(k) for k in value]
        return f"A dict of {len(keys)} entries: {', '.join(f'``{k}``' for k in keys)}."
    if isinstance(value, (tuple, list, frozenset, set)):
        return f"A {type(value).__name__} of {len(value)} items."
    return f"A {type(value).__name__}."


def _class_entry(name: str, cls: type) -> str:
    parts = [_entry("class", f"{name}{_signature(cls)}", _doc(cls))]
    for member_name, member in vars(cls).items():
        if member_name.startswith("_"):
            continue
        if isinstance(member, property):
            parts.append(_entry("attribute", member_name, _doc(member), depth=1))
        elif isinstance(member, (staticmethod, classmethod)):
            function = member.__func__
            kind = "staticmethod" if isinstance(member, staticmethod) else "classmethod"
            parts.append(_entry(kind, f"{member_name}{_signature(function, drop_self=True)}", _doc(function), 1))
        elif inspect.isfunction(member):
            parts.append(_entry("method", f"{member_name}{_signature(member, drop_self=True)}", _doc(member), 1))
    return "\n".join(parts)


def _public_names(module: ModuleType) -> list[str]:
    names: Sequence[str] | None = getattr(module, "__all__", None)
    if names is None:
        names = [n for n in vars(module) if not n.startswith("_")]
    return list(names)


def submodules(module: ModuleType) -> list[ModuleType]:
    """``module``'s public submodules, those its ``__all__`` names (``agent.hero``'s ``fit``)."""
    found: list[ModuleType] = []
    for name in _public_names(module):
        value = getattr(module, name, None)
        if isinstance(value, ModuleType) and value.__name__.startswith(f"{module.__name__}."):
            found.append(value)
    return found


def module_rst(module: ModuleType, title: str) -> str:
    """One module's page: its docstring, then its functions, classes and constants in ``__all__`` order."""
    parts = [f"{title}\n{'=' * len(title)}\n", f".. module:: {module.__name__}\n", _doc(module) + "\n"]
    for name in _public_names(module):
        value = getattr(module, name, None)
        if isinstance(value, ModuleType) or value is None:
            continue
        defined_here = getattr(value, "__module__", module.__name__).startswith(module.__name__)
        if not defined_here and (inspect.isfunction(value) or inspect.isclass(value)):
            continue  # Imported from elsewhere: documented where it is defined.
        if inspect.isclass(value):
            parts.append(_class_entry(name, value))
        elif inspect.isfunction(value):
            parts.append(_entry("function", f"{name}{_signature(value)}", _doc(value)))
        elif not callable(value):
            parts.append(_entry("data", name, _describe(value)))
    return "\n".join(parts)


def native_rst() -> str:
    """The native core's page. Its functions' docstrings are already RST ``.. function::`` entries."""
    title = "Native core (_agent)"
    parts = [f"{title}\n{'=' * len(title)}\n", ".. module:: _agent\n", _doc(_agent) + "\n"]
    for name, value in vars(_agent).items():
        if name.startswith("_") or not callable(value):
            continue
        doc = value.__doc__ or ""
        parts.append(doc.rstrip() + "\n" if doc.startswith(".. function::") else _entry("function", f"{name}(...)", doc))
    return "\n".join(parts)


def write(out_dir: Path) -> list[Path]:
    """Write every page into ``out_dir`` and return the paths written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    overview = "\n".join([
        "agent\n=====\n",
        ".. module:: agent\n",
        _doc(agent) + "\n",
        _entry("function", f"docs{_signature(agent.docs)}", _doc(agent.docs)),
        _entry("data", "core_version", "Version string of the native core (``_agent.__version__``)."),
    ])
    pages = {"agent": overview, "_agent": native_rst()}
    todo: list[ModuleType] = [getattr(agent, name) for name in agent.SUBMODULES]
    while todo:  # each submodule, then the public submodules of a package among them
        module = todo.pop(0)
        pages[module.__name__] = module_rst(module, f"agent submodule ({module.__name__})")
        todo += submodules(module)
    written: list[Path] = []
    for stem, text in pages.items():
        path = out_dir / f"{stem}.rst"
        path.write_text(text, encoding="utf-8")
        written.append(path)
    return written


def main(argv: Sequence[str]) -> int:
    if len(argv) != 1:
        print("usage: blender -b --python agent_api_rst.py -- <out_dir>", file=sys.stderr)
        return 2
    for path in write(Path(argv[0])):
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []))
