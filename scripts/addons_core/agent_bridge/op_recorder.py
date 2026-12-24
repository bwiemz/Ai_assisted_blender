# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Record the operators code calls through ``bpy.ops``: the result, the reports and the time of
each call, including calls made inside ``agent`` functions and inside other operators.

Blender hands an operator's reports to Python as lines ``"<Type>: <message>"`` written to
``sys.stdout`` (and raises ``RuntimeError`` for an ERROR report). Each call therefore swaps
``sys.stdout`` for a tee that reads those lines and passes everything on, so output captured
around the call is unchanged.
"""

__all__ = (
    "OpCall",
    "OpReport",
    "recording",
    "summarize",
)

import contextlib
import io
import re
import sys
import time
from collections.abc import Callable, Generator, Iterable
from typing import IO, Any, TypedDict, cast, final, override


class OpReport(TypedDict):
    type: str
    message: str


class OpCall(TypedDict):
    op: str
    result: list[str] | str
    reports: list[OpReport]
    seconds: float


# `BKE_report_type_str` names, and the report types they stand for.
_REPORT_TYPES = {
    "Debug": "DEBUG",
    "Info": "INFO",
    "Operator": "OPERATOR",
    "Property": "PROPERTY",
    "Warning": "WARNING",
    "Error": "ERROR",
    "Invalid Input Error": "ERROR_INVALID_INPUT",
    "Invalid Context Error": "ERROR_INVALID_CONTEXT",
    "Out Of Memory Error": "ERROR_OUT_OF_MEMORY",
}
_REPORT_LINE = re.compile(
    r"^(Debug|Info|Operator|Property|Warning|Error|Invalid Input Error|Invalid Context Error|"
    r"Out Of Memory Error): (.*)$")

#: The most notable calls a response lists.
OPERATORS_LISTED = 50

# The tees of the calls running now, innermost last: only the innermost reads reports, so a
# nested call's reports are not counted again for the call around it.
_active: list["_ReportTee"] = []


@final
class _ReportTee(io.TextIOBase):
    """Pass writes on to ``target`` and collect the report lines among them."""

    def __init__(self, target: IO[str]) -> None:
        super().__init__()
        self.target: IO[str] = target
        self.reports: list[OpReport] = []
        self._pending = ""

    @override
    def write(self, s: str) -> int:
        _ = self.target.write(s)
        if _active and _active[-1] is self:
            lines = (self._pending + s).split("\n")
            self._pending = lines.pop()
            for line in lines:
                self._read(line)
        return len(s)

    @override
    def flush(self) -> None:
        self.target.flush()

    def finish(self) -> list[OpReport]:
        if self._pending:
            self._read(self._pending)
            self._pending = ""
        for report in self.reports:
            report["message"] = report["message"].rstrip()
        return self.reports

    def _read(self, line: str) -> None:
        match = _REPORT_LINE.match(line)
        if match is not None:
            self.reports.append({"type": _REPORT_TYPES[match[1]], "message": match[2]})
        elif self.reports:
            # Reports are written after the operator ran, so text after the first one belongs
            # to a report whose message has several lines (a Python traceback).
            self.reports[-1]["message"] += "\n" + line


@final
class _RecordedOperator:
    """Stands in for a ``bpy.ops`` function; calls it and records the call."""

    __slots__ = ("_calls", "_name", "_op")

    def __init__(self, op: Callable[..., Any], name: str, calls: list[OpCall]) -> None:
        self._op = op
        self._name = name
        self._calls = calls

    def __call__(self, *args: object, **kwargs: object) -> Any:
        outer = sys.stdout
        tee = _ReportTee(outer)
        sys.stdout = tee
        _active.append(tee)
        start = time.perf_counter()
        result: object = None
        error: BaseException | None = None
        try:
            result = self._op(*args, **kwargs)
        except BaseException as ex:
            error = ex
            raise
        finally:
            seconds = time.perf_counter() - start
            _ = _active.pop()
            sys.stdout = outer
            reports = tee.finish()
            if error is not None and not any(r["type"].startswith("ERROR") for r in reports):
                # A failed poll, a wrong argument: bpy.ops raises without a report.
                reports.append({"type": "ERROR", "message": str(error).strip()})
            outcome: list[str] | str = "ERROR" if error is not None else _result_names(result)
            self._calls.append({"op": self._name, "result": outcome, "reports": reports,
                                "seconds": round(seconds, 6)})
        return result

    def __getattr__(self, name: str) -> Any:
        # poll(), get_rna_type(), idname(), bl_options: those of the operator itself.
        return getattr(self._op, name)

    @override
    def __repr__(self) -> str:
        return repr(self._op)


def _result_names(result: object) -> list[str]:
    """``{'FINISHED'}`` as ``["FINISHED"]``."""
    if isinstance(result, (set, frozenset)):
        return sorted(str(item) for item in cast("Iterable[object]", result))
    return [str(result)]


@contextlib.contextmanager
def recording() -> Generator[list[OpCall], None, None]:
    """
    Record every call made through ``bpy.ops`` while active, in the order made.

    Each item is ``{"op": "mesh.primitive_cube_add", "result": ["FINISHED"] or "ERROR",
    "reports": [{"type": "WARNING", "message": str}], "seconds": float}``.
    """
    import bpy

    ops: Any = bpy.ops  # Its module-level `_op_create_function` is not in the type stubs.
    original = ops._op_create_function
    calls: list[OpCall] = []

    def create(module: str, func: str) -> _RecordedOperator:
        return _RecordedOperator(original(module, func), "{:s}.{:s}".format(module, func), calls)

    ops._op_create_function = create
    try:
        yield calls
    finally:
        ops._op_create_function = original


def summarize(calls: list[OpCall], limit: int = OPERATORS_LISTED) -> tuple[dict[str, object], list[str]]:
    """
    The response fields for ``calls``: ``({"operators", "operators_total"}, warnings)``; no
    fields when no operator ran.

    ``operators`` lists the calls whose result is not exactly FINISHED or that made reports (at
    most ``limit``, in order). Each CANCELLED without a report adds a warning line.
    """
    if not calls:
        return {}, []
    notable = [c for c in calls if c["result"] != ["FINISHED"] or c["reports"]]
    silent: dict[str, int] = {}
    for call in calls:
        if call["result"] == ["CANCELLED"] and not call["reports"]:
            silent[call["op"]] = silent.get(call["op"], 0) + 1
    warnings = [
        "bpy.ops.{:s} returned CANCELLED without a reason{:s}: check the mode, the active object "
        "and the selection".format(op, " ({:d} calls)".format(count) if count > 1 else "")
        for op, count in silent.items()
    ]
    return {"operators": notable[:limit], "operators_total": len(calls)}, warnings
