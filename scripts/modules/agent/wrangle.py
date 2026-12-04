# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Wrangles, as in Houdini: a few lines run for every point (or face, edge, ...) of a geometry,
reading and writing its attributes, compiled to a Geometry Nodes group, so the result is an
ordinary modifier that updates live and exports like any other. The source is parsed, never run.

The language is VEX's attribute syntax in Python's statement syntax::

    @P.z += sin(@P.x * 3.0) * chf("amplitude", 0.1)
    if @P.x > 0:
        f@mask = 1
    else:
        f@mask = smoothstep(-1, 0, @P.x) * 0.25
    v@rest = @P

- Attributes: ``@P`` (position: the only built-in that can be written), ``@N`` (normal),
  ``@ptnum`` / ``@elemnum`` (index in the domain), ``@Frame``, ``@Time`` (seconds); any other
  name as ``f@`` (float), ``v@`` (vector), ``i@`` (integer) or ``b@`` (boolean), or bare ``@``:
  a float, or a vector for ``Cd``, ``v``, ``up``, ``rest``, ``force``, ``accel``. A write is seen by
  the lines after it; reads before it see the geometry's value (all writes land together).
- Locals (``a = ...``), ``+= -= *= /=``, components (``v.x``, ``v[2]``, and assigning to them),
  ``if`` / ``elif`` / ``else`` and ``a if c else b``, ``and or not``, comparisons, ``+ - * / % **``.
- Functions: see ``WRANGLE_FUNCTIONS``; ``chf("name", default)`` makes a slider on the modifier.
- Arithmetic is in floats; a float stored to an integer attribute is truncated. ``//`` and ``#``
  start comments (so there is no ``//`` division: use ``floor(a / b)``).
"""

from __future__ import annotations

import ast
import difflib
import math
import operator
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, NoReturn

import bpy

from ._numbers import finite, shown
from ._numbers import number as number_arg
from .schema import build_node_tree

__all__ = (
    "DOMAINS",
    "WRANGLE_FUNCTIONS",
    "WrangleError",
    "add_wrangle",
    "compile_wrangle",
    "set_parameter",
)

#: Attribute domains a wrangle can run over.
DOMAINS: tuple[str, ...] = ("POINT", "EDGE", "FACE", "CORNER", "CURVE", "INSTANCE", "LAYER")

#: The functions a wrangle can call, with their arguments. ``x`` may be a float or a vector
#: (applied to each component) unless it says otherwise.
WRANGLE_FUNCTIONS: dict[str, str] = {
    "sin": "sin(x): sine of radians", "cos": "cos(x)", "tan": "tan(x)",
    "abs": "abs(x)", "floor": "floor(x)", "ceil": "ceil(x)", "frac": "frac(x): x - floor(x)",
    "sqrt": "sqrt(x): 0 below 0", "exp": "exp(x)", "log": "log(x, base=e): 0 at or below 0",
    "pow": "pow(a, b): 0 for a negative a and a fractional b",
    "min": "min(a, b)", "max": "max(a, b)", "clamp": "clamp(x, low, high)",
    "lerp": "lerp(a, b, t): a + (b - a) * t, t a float, not clamped",
    "fit": "fit(x, old_min, old_max, new_min, new_max): clamped to the new range",
    "smoothstep": "smoothstep(low, high, x): 0 below low, 1 above high, smooth between",
    "length": "length(v)", "normalize": "normalize(v)", "dot": "dot(a, b)", "cross": "cross(a, b)",
    "distance": "distance(a, b)",
    "noise": "noise(p, scale=1.0): Perlin noise at vector p, 0..1 (about 0.5 on average)",
    "rand": "rand(seed): a random 0..1 for each value of seed (an integer: use @ptnum for one per element)",
    "vector": "vector(x, y, z) or vector(x): (x, x, x)",
    "chf": "chf(\"name\", default=0.0): a float slider on the modifier",
}

_PREFIX = {"f": "float", "v": "vector", "i": "int", "b": "bool"}
_BUILTIN: dict[str, tuple[str, str, str]] = {  # name: kind, node, output
    "P": ("vector", "GeometryNodeInputPosition", "Position"),
    "N": ("vector", "GeometryNodeInputNormal", "Normal"),
    "ptnum": ("int", "GeometryNodeInputIndex", "Index"),
    "elemnum": ("int", "GeometryNodeInputIndex", "Index"),
    "Frame": ("float", "GeometryNodeInputSceneTime", "Frame"),
    "Time": ("float", "GeometryNodeInputSceneTime", "Seconds"),
}
_VECTOR_NAMES = frozenset(("Cd", "v", "up", "rest", "force", "accel"))
_STORE_TYPE = {"float": "FLOAT", "vector": "FLOAT_VECTOR", "int": "INT", "bool": "BOOLEAN"}
_SOCKET_TYPE = {"float": "FLOAT", "vector": "VECTOR", "int": "INT", "bool": "BOOLEAN"}
_MARK = "_at_"  # @P becomes _at_n_P, f@x _at_f_x
_ATTRIBUTE = re.compile(r"(?<![\w.])([A-Za-z0-9]?)@([A-Za-z_]\w*)")
_MAX_SOURCE = 100_000
_MAX_NODES = 4_000
_AXES = "xyz"

Const = float | tuple[float, float, float]


class WrangleError(ValueError):
    """A wrangle that cannot compile; ``line`` and ``column`` (from 1) point into its source."""

    line: int
    column: int

    def __init__(self, message: str, line: int, column: int, text: str = "") -> None:
        self.line, self.column = line, column
        where = f"line {line}, column {column}: {message}"
        if text.strip():
            where += f"\n    {text.rstrip()}\n    {' ' * (column - 1)}^"
        super().__init__(where)


@dataclass(frozen=True)
class _Value:
    """A value: a node output (``ref``, "node.socket") or a constant."""

    kind: str  # "float", "vector", "int", "bool"
    ref: str | None = None
    const: Const | None = None


def _suggest(name: str, candidates: Sequence[str]) -> str:
    close = difflib.get_close_matches(name, list(candidates), n=1)
    return f" (did you mean {close[0]!r}?)" if close else ""


# --------------------------------------------------------------------------------------------
# Source: comments, @ sugar, columns


class _Source:
    """The source rewritten for Python's parser, with a map back to the original columns."""

    lines: list[str]
    indent: int
    spans: list[list[tuple[int, int, int, int]]]
    code: str

    def __init__(self, source: str) -> None:
        self.lines = source.split("\n")
        leading = [line[:len(line) - len(line.lstrip())] for line in self.lines if line.strip()]
        common = leading[0] if leading else ""
        for prefix in leading[1:]:
            while not prefix.startswith(common):
                common = common[:-1]
        self.indent = len(common)  # a block indented as a whole (say, from a triple-quoted string)
        self.spans = []  # per line: new start, new end, old start, old end
        rewritten: list[str] = []
        for number, line in enumerate(self.lines, 1):
            code = _strip_comment(line[self.indent:] if line.strip() else "")
            pieces: list[str] = []
            spans: list[tuple[int, int, int, int]] = []
            last = length = 0
            for match in _ATTRIBUTE.finditer(code):
                prefix, name = match.group(1), match.group(2)
                if prefix and prefix not in _PREFIX:
                    raise WrangleError(f"unknown attribute type {prefix!r} in {match.group(0)!r}; types: f (float), "
                                       f"v (vector), i (integer), b (boolean)", number,
                                       match.start() + self.indent + 1, line)
                text = f"{_MARK}{prefix or 'n'}_{name}"
                pieces.append(code[last:match.start()])
                length += match.start() - last
                spans.append((length, length + len(text), match.start(), match.end()))
                pieces.append(text)
                length += len(text)
                last = match.end()
            pieces.append(code[last:])
            self.spans.append(spans)
            out = "".join(pieces)
            stray = out.find("@")
            if stray >= 0:
                raise WrangleError("'@' must start an attribute name, like @P or f@mask", number,
                                   self.column(number, stray) + 1, line)
            rewritten.append(out)
        self.code = "\n".join(rewritten)

    def column(self, line: int, column: int) -> int:
        """The original 0-based column of a column of the rewritten ``line`` (from 1)."""
        shift = 0
        for new_start, new_end, old_start, old_end in self.spans[line - 1] if 0 < line <= len(self.spans) else ():
            if column < new_start:
                break
            if column < new_end:
                return old_start + self.indent
            shift = new_end - old_end
        return column - shift + self.indent

    def text(self, line: int) -> str:
        return self.lines[line - 1] if 0 < line <= len(self.lines) else ""


def _strip_comment(line: str) -> str:
    quote = ""
    for i, char in enumerate(line):
        if quote:
            if char == quote:
                quote = ""
        elif char in "\"'":
            quote = char
        elif char == "#" or line.startswith("//", i):
            return line[:i]
    return line


# --------------------------------------------------------------------------------------------
# Constant folding (Blender's own rules: safe division, roots and logarithms)


def _divide(a: float, b: float) -> float:
    return a / b if b != 0.0 else 0.0


def _power(a: float, b: float) -> float:
    if a < 0.0 and b != math.floor(b):
        return 0.0
    if a == 0.0 and b < 0.0:
        raise OverflowError("0 to a negative power")  # infinite: the node computes it, not the fold
    return a ** b


def _log(a: float, b: float) -> float:
    return math.log(a) / math.log(b) if a > 0.0 and b > 0.0 and b != 1.0 else 0.0


def _sqrt(a: float) -> float:
    return math.sqrt(a) if a > 0.0 else 0.0


def _fract(a: float) -> float:
    return a - math.floor(a)


def _modulo(a: float, b: float) -> float:
    return math.fmod(a, b) if b != 0.0 else 0.0


def _minimum(a: float, b: float) -> float:
    return min(a, b)


def _maximum(a: float, b: float) -> float:
    return max(a, b)


_MATH: dict[str, Callable[..., float]] = {
    "ADD": operator.add, "SUBTRACT": operator.sub, "MULTIPLY": operator.mul, "DIVIDE": _divide,
    "POWER": _power, "LOGARITHM": _log, "SQRT": _sqrt, "ABSOLUTE": math.fabs, "EXPONENT": math.exp,
    "MINIMUM": _minimum, "MAXIMUM": _maximum, "FLOOR": math.floor, "CEIL": math.ceil, "FRACT": _fract,
    "MODULO": _modulo, "SINE": math.sin, "COSINE": math.cos, "TANGENT": math.tan,
}
_VECTOR_MATH = {"ADD": "ADD", "SUBTRACT": "SUBTRACT", "MULTIPLY": "MULTIPLY", "DIVIDE": "DIVIDE",
                "MINIMUM": "MINIMUM", "MAXIMUM": "MAXIMUM", "ABSOLUTE": "ABSOLUTE", "FLOOR": "FLOOR",
                "CEIL": "CEIL", "FRACT": "FRACTION", "MODULO": "MODULO", "POWER": "POWER", "SINE": "SINE",
                "COSINE": "COSINE", "TANGENT": "TANGENT"}
_UNARY = {"sin": "SINE", "cos": "COSINE", "tan": "TANGENT", "abs": "ABSOLUTE", "floor": "FLOOR",
          "ceil": "CEIL", "frac": "FRACT", "sqrt": "SQRT", "exp": "EXPONENT"}
_COMPARE: dict[type[ast.cmpop], str] = {ast.Lt: "LESS_THAN", ast.Gt: "GREATER_THAN", ast.LtE: "LESS_EQUAL", ast.GtE: "GREATER_EQUAL",
            ast.Eq: "EQUAL", ast.NotEq: "NOT_EQUAL"}
_COMPARE_FOLD: dict[str, Callable[[float, float], bool]] = {
    "LESS_THAN": operator.lt, "GREATER_THAN": operator.gt, "LESS_EQUAL": operator.le, "GREATER_EQUAL": operator.ge,
    "EQUAL": operator.eq, "NOT_EQUAL": operator.ne}
_BINARY: dict[type[ast.operator], str] = {ast.Add: "ADD", ast.Sub: "SUBTRACT", ast.Mult: "MULTIPLY", ast.Div: "DIVIDE", ast.Mod: "MODULO",
           ast.Pow: "POWER"}
_UNSUPPORTED_STATEMENTS = {
    "For": "loops are not supported: a wrangle already runs once for each element",
    "While": "loops are not supported: a wrangle already runs once for each element",
    "FunctionDef": "functions cannot be defined in a wrangle", "Return": "a wrangle has nothing to return",
    "Import": "a wrangle cannot import", "ImportFrom": "a wrangle cannot import",
}


# --------------------------------------------------------------------------------------------
# Compiler


class _Compiler:
    source: _Source
    domain: str

    def __init__(self, source: _Source, domain: str) -> None:
        self.source = source
        self.domain = domain
        self.nodes: dict[str, dict[str, Any]] = {}
        self.links: list[list[str]] = []
        self.inputs: dict[str, str] = {}  # node type: key, for the built-in input nodes
        self.reads: dict[str, _Value] = {}  # attribute: its value on the geometry
        self.kinds: dict[str, str] = {}  # attribute: its kind
        self.written: dict[str, _Value] = {}  # attribute: its value as the program has set it
        self.order: list[str] = []  # attributes in the order first written
        self.env: dict[str, _Value] = {}
        self.partial: dict[str, int] = {}  # locals set on one branch of an if: that if's line
        self.params: dict[str, float] = {}  # chf name: default
        self.separated: dict[str, str] = {}  # vector ref: its Separate XYZ node

    # Errors and nodes

    def fail(self, node: ast.AST, message: str) -> NoReturn:
        line = getattr(node, "lineno", 1)
        column = self.source.column(line, getattr(node, "col_offset", 0))
        raise WrangleError(message, line, column + 1, self.source.text(line))

    def node(self, at: ast.AST, node_type: str, props: dict[str, Any] | None = None,
             inputs: dict[str, _Value | Const | str] | None = None) -> str:
        if len(self.nodes) >= _MAX_NODES:
            self.fail(at, f"the wrangle needs more than {_MAX_NODES} nodes: split it")
        key = f"n{len(self.nodes)}"
        self.nodes[key] = {"type": node_type, "props": dict(props or {}), "inputs": {}}
        for identifier, value in (inputs or {}).items():
            self.feed(key, identifier, value)
        return key

    def feed(self, key: str, identifier: str, value: _Value | Const | str) -> None:
        if isinstance(value, _Value):
            if value.ref is not None:
                self.links.append([value.ref, f"{key}.{identifier}"])
                return
            assert value.const is not None
            constant: Any = value.const
            if value.kind == "bool":
                constant = bool(constant)
            elif value.kind == "int" and isinstance(constant, float):
                constant = int(constant)
            self.nodes[key]["inputs"][identifier] = constant
        else:
            self.nodes[key]["inputs"][identifier] = value

    def input_node(self, at: ast.AST, node_type: str) -> str:
        if node_type not in self.inputs:
            self.inputs[node_type] = self.node(at, node_type)
        return self.inputs[node_type]

    # Kinds

    def as_float(self, at: ast.AST, value: _Value) -> _Value:
        if value.kind == "vector":
            self.fail(at, "expected a number, got a vector: take a component (v.x) or length(v)")
        return value if value.kind == "float" else _Value("float", value.ref, value.const)

    def as_int(self, at: ast.AST, value: _Value) -> _Value:
        number = self.as_float(at, value)
        if number.const is not None:
            assert isinstance(number.const, float)
            if not finite(number.const):
                self.fail(at, f"{number.const} is not a finite number")
            return _Value("int", const=float(math.trunc(number.const)))
        return _Value("int", number.ref)

    def as_vector(self, at: ast.AST, value: _Value) -> _Value:
        if value.kind == "vector":
            return value
        number = self.as_float(at, value)
        if number.const is not None:
            assert isinstance(number.const, float)
            return _Value("vector", const=(number.const, number.const, number.const))
        key = self.node(at, "ShaderNodeCombineXYZ", inputs={"X": number, "Y": number, "Z": number})
        return _Value("vector", f"{key}.Vector")

    def as_bool(self, at: ast.AST, value: _Value) -> _Value:
        if value.kind == "bool":
            return value
        number = self.as_float(at, value)
        if number.const is not None:
            return _Value("bool", const=float(number.const != 0.0))
        key = self.node(at, "FunctionNodeCompare", {"data_type": "FLOAT", "operation": "NOT_EQUAL"},
                        {"A": number, "B": 0.0, "Epsilon": 0.0})
        return _Value("bool", f"{key}.Result")

    def coerce(self, at: ast.AST, value: _Value, kind: str) -> _Value:
        if kind == "vector":
            return self.as_vector(at, value)
        if kind == "bool":
            return self.as_bool(at, value)
        if kind == "int":
            return self.as_int(at, value)
        return self.as_float(at, value)

    # Arithmetic

    def math(self, at: ast.AST, operation: str, *args: _Value) -> _Value:
        numbers = [self.as_float(at, a) for a in args]
        if all(n.const is not None for n in numbers):
            try:
                folded = float(_MATH[operation](*(float(n.const) for n in numbers)))  # pyright: ignore[reportArgumentType]
            except (OverflowError, ValueError, ZeroDivisionError):
                folded = math.nan
            if finite(folded):
                return _Value("float", const=folded)
            # Otherwise the node computes it: a constant input must be finite.
        identifiers = ("Value", "Value_001", "Value_002")
        key = self.node(at, "ShaderNodeMath", {"operation": operation}, dict(zip(identifiers, numbers, strict=False)))
        return _Value("float", f"{key}.Value")

    def vector_math(self, at: ast.AST, operation: str, *args: _Value, scale: _Value | None = None) -> _Value:
        vectors = [self.as_vector(at, a) for a in args]
        number = self.as_float(at, scale) if scale is not None else None
        result = "float" if operation in ("DOT_PRODUCT", "LENGTH", "DISTANCE") else "vector"
        if all(v.const is not None for v in vectors) and (number is None or number.const is not None):
            folded = _fold_vector(operation, [v.const for v in vectors],  # pyright: ignore[reportArgumentType]
                                  None if number is None else float(number.const))  # pyright: ignore[reportArgumentType]
            if folded is not None and all(finite(x) for x in (folded if isinstance(folded, tuple) else (folded,))):
                return _Value(result, const=folded)
        inputs: dict[str, _Value | Const | str] = dict(zip(("Vector", "Vector_001", "Vector_002"), vectors,
                                                           strict=False))
        if number is not None:
            inputs["Scale"] = number
        key = self.node(at, "ShaderNodeVectorMath", {"operation": operation}, inputs)
        return _Value(result, f"{key}.{'Value' if result == 'float' else 'Vector'}")

    def component(self, at: ast.AST, value: _Value, index: int) -> _Value:
        if value.kind != "vector":
            self.fail(at, f"a {value.kind} has no .{_AXES[index]}: only vectors have components")
        if value.const is not None:
            assert isinstance(value.const, tuple)
            return _Value("float", const=value.const[index])
        assert value.ref is not None
        if value.ref not in self.separated:
            self.separated[value.ref] = self.node(at, "ShaderNodeSeparateXYZ", inputs={"Vector": value})
        return _Value("float", f"{self.separated[value.ref]}.{'XYZ'[index]}")

    def vector_of(self, at: ast.AST, parts: Sequence[_Value]) -> _Value:
        numbers = [self.as_float(at, p) for p in parts]
        if all(n.const is not None for n in numbers):
            x, y, z = (float(n.const) for n in numbers)  # pyright: ignore[reportArgumentType]
            return _Value("vector", const=(x, y, z))
        key = self.node(at, "ShaderNodeCombineXYZ", inputs=dict(zip("XYZ", numbers, strict=True)))
        return _Value("vector", f"{key}.Vector")

    def componentwise(self, at: ast.AST, function: Callable[..., _Value], args: Sequence[_Value]) -> _Value:
        """``function`` of floats applied to each component of vector arguments (floats as they are)."""
        if not any(a.kind == "vector" for a in args):
            return function(*args)
        return self.vector_of(at, [function(*(self.component(at, a, i) if a.kind == "vector" else a
                                              for a in args)) for i in range(3)])

    def binary(self, at: ast.AST, operation: str, a: _Value, b: _Value) -> _Value:
        if a.kind != "vector" and b.kind != "vector":
            return self.math(at, operation, a, b)
        if operation == "MULTIPLY" and (a.kind != "vector" or b.kind != "vector"):
            vector, number = (a, b) if a.kind == "vector" else (b, a)
            return self.vector_math(at, "SCALE", vector, scale=number)
        if operation == "DIVIDE" and b.kind != "vector":
            return self.vector_math(at, "SCALE", a, scale=self.math(at, "DIVIDE", _Value("float", const=1.0), b))
        return self.vector_math(at, _VECTOR_MATH[operation], a, b)

    def select(self, at: ast.AST, condition: _Value, when_true: _Value, when_false: _Value) -> _Value:
        if when_true == when_false:
            return when_true
        kinds = {when_true.kind, when_false.kind}
        kind = ("vector" if "vector" in kinds else kinds.pop() if len(kinds) == 1 else "float")
        if condition.const is not None:
            return self.coerce(at, when_true if condition.const else when_false, kind)
        key = self.node(at, "GeometryNodeSwitch", {"input_type": _SOCKET_TYPE[kind]},
                        {"Switch": condition, "True": self.coerce(at, when_true, kind),
                         "False": self.coerce(at, when_false, kind)})
        return _Value(kind, f"{key}.Output")

    # Attributes

    def attribute(self, at: ast.AST, identifier: str) -> tuple[str, str]:
        """An attribute's name and kind from its rewritten identifier, checking the kind."""
        prefix, name = identifier[len(_MARK)], identifier[len(_MARK) + 2:]
        if name in _BUILTIN:
            kind = _BUILTIN[name][0]
            if prefix != "n" and _PREFIX[prefix] != kind:
                self.fail(at, f"@{name} is a {kind}, not a {_PREFIX[prefix]}")
        elif prefix != "n":
            kind = _PREFIX[prefix]
        else:
            kind = self.kinds.get(name, "vector" if name in _VECTOR_NAMES else "float")
        known = self.kinds.get(name)
        if known is not None and known != kind:
            self.fail(at, f"attribute {name!r} is used as a {known} and as a {kind}")
        self.kinds[name] = kind
        return name, kind

    def original(self, at: ast.AST, name: str, kind: str) -> _Value:
        """An attribute's value on the incoming geometry."""
        if name not in self.reads:
            if name in _BUILTIN:
                _, node_type, output = _BUILTIN[name]
                self.reads[name] = _Value(kind, f"{self.input_node(at, node_type)}.{output}")
            else:
                key = self.node(at, "GeometryNodeInputNamedAttribute", {"data_type": _STORE_TYPE[kind]},
                                {"Name": name})
                self.reads[name] = _Value(kind, f"{key}.Attribute")
        return self.reads[name]

    def read(self, at: ast.AST, identifier: str) -> _Value:
        name, kind = self.attribute(at, identifier)
        return self.written.get(name) or self.original(at, name, kind)

    def write(self, at: ast.AST, identifier: str, value: _Value) -> None:
        name, kind = self.attribute(at, identifier)
        if name in _BUILTIN and name != "P":
            self.fail(at, f"@{name} is read-only; only @P of the built-in attributes can be written")
        if name == "P" and self.domain != "POINT":
            self.fail(at, f"@P can only be written by a POINT wrangle, not a {self.domain} one")
        if value.kind == "vector" and kind != "vector":
            self.fail(at, f"attribute {name!r} is a {kind}, but the value is a vector: take a component (v.x) "
                          f"or length(v), or write it as v@{name}")
        self.written[name] = self.coerce(at, value, kind)
        if name not in self.order:
            self.order.append(name)

    # Statements

    def block(self, statements: Sequence[ast.stmt]) -> None:
        for statement in statements:
            self.statement(statement)

    def statement(self, statement: ast.stmt) -> None:
        if isinstance(statement, ast.Assign):
            value = self.expr(statement.value)
            for target in statement.targets:
                self.assign(target, value)
        elif isinstance(statement, ast.AugAssign):
            operation = _BINARY.get(type(statement.op))
            if operation is None:
                self.fail(statement, f"{type(statement.op).__name__} assignment is not supported")
            current = self.expr(statement.target)
            self.assign(statement.target, self.binary(statement, operation, current, self.expr(statement.value)))
        elif isinstance(statement, ast.If):
            self.branch(statement)
        elif isinstance(statement, ast.Pass):
            pass
        elif isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant) \
                and isinstance(statement.value.value, str):
            pass  # a note
        elif isinstance(statement, ast.Expr):
            self.fail(statement, "this line computes a value and drops it: assign it to something")
        else:
            kind = type(statement).__name__
            self.fail(statement, _UNSUPPORTED_STATEMENTS.get(kind, f"{kind} statements are not supported"))

    def assign(self, target: ast.expr, value: _Value) -> None:
        if isinstance(target, ast.Name):
            if target.id.startswith(_MARK):
                self.write(target, target.id, value)
            else:
                self.env[target.id] = value
                _ = self.partial.pop(target.id, None)
        elif isinstance(target, ast.Attribute | ast.Subscript):
            index = self.axis(target)
            whole = self.expr(target.value)
            parts = [self.component(target, whole, i) for i in range(3)]
            parts[index] = self.as_float(target, value)
            self.assign(target.value, self.vector_of(target, parts))
        else:
            self.fail(target, "assign to one name, attribute or component at a time")

    def axis(self, node: ast.Attribute | ast.Subscript) -> int:
        if isinstance(node, ast.Attribute):
            if node.attr not in _AXES:
                self.fail(node, f"vectors have components .x, .y and .z, not .{node.attr}")
            return _AXES.index(node.attr)
        index = node.slice
        if not (isinstance(index, ast.Constant) and type(index.value) is int and 0 <= index.value <= 2):
            self.fail(node, "a component index is 0, 1 or 2")
        return int(index.value)

    def branch(self, statement: ast.If) -> None:
        condition = self.as_bool(statement.test, self.expr(statement.test))
        if condition.const is not None:
            self.block(statement.body if condition.const else statement.orelse)
            return
        before = (dict(self.env), dict(self.written), dict(self.partial), list(self.order))
        self.block(statement.body)
        then = (self.env, self.written, self.partial)
        self.env, self.written, self.partial = dict(before[0]), dict(before[1]), dict(before[2])
        self.block(statement.orelse)
        otherwise = (self.env, self.written, self.partial)
        env: dict[str, _Value] = {}
        partial = {**then[2], **otherwise[2]}
        for name in {**then[0], **otherwise[0]}:
            a, b = then[0].get(name), otherwise[0].get(name)
            if a is None or b is None:
                partial[name] = statement.lineno
            else:
                env[name] = self.select(statement, condition, a, b)
                _ = partial.pop(name, None)
        written: dict[str, _Value] = {}
        for name in {**then[1], **otherwise[1]}:
            original = self.original(statement, name, self.kinds[name])
            written[name] = self.select(statement, condition, then[1].get(name, original),
                                        otherwise[1].get(name, original))
        self.env, self.written, self.partial = env, written, partial
        self.order = before[3] + [n for n in written if n not in before[3]]

    # Expressions

    def expr(self, node: ast.expr) -> _Value:
        if isinstance(node, ast.Constant):
            value = node.value
            if isinstance(value, bool):
                return _Value("bool", const=float(value))
            if isinstance(value, int | float) and not finite(value):
                self.fail(node, f"{shown(value)} is not a finite number")
            if isinstance(value, int):
                return _Value("int", const=float(value))
            if isinstance(value, float):
                return _Value("float", const=value)
            self.fail(node, "text is only allowed as the name in chf(\"name\")")
        if isinstance(node, ast.Name):
            return self.name(node)
        if isinstance(node, ast.Attribute | ast.Subscript):
            return self.component(node, self.expr(node.value), self.axis(node))
        if isinstance(node, ast.UnaryOp):
            operand = self.expr(node.operand)
            if isinstance(node.op, ast.USub):
                if operand.kind == "vector":
                    return self.vector_math(node, "SCALE", operand, scale=_Value("float", const=-1.0))
                return self.math(node, "MULTIPLY", operand, _Value("float", const=-1.0))
            if isinstance(node.op, ast.UAdd):
                return operand
            if isinstance(node.op, ast.Not):
                return self.boolean(node, "NOT", [self.as_bool(node, operand)])
            self.fail(node, "bitwise operators are not supported")
        if isinstance(node, ast.BinOp):
            operation = _BINARY.get(type(node.op))
            if operation is None:
                self.fail(node, f"the {type(node.op).__name__} operator is not supported")
            return self.binary(node, operation, self.expr(node.left), self.expr(node.right))
        if isinstance(node, ast.BoolOp):
            values = [self.as_bool(node, self.expr(v)) for v in node.values]
            return self.boolean(node, "AND" if isinstance(node.op, ast.And) else "OR", values)
        if isinstance(node, ast.Compare):
            terms = [self.expr(node.left)] + [self.expr(c) for c in node.comparators]
            results = [self.compare(node, _COMPARE.get(type(op), ""), a, b)
                       for op, a, b in zip(node.ops, terms, terms[1:], strict=False)]
            return self.boolean(node, "AND", results) if len(results) > 1 else results[0]
        if isinstance(node, ast.IfExp):
            condition = self.as_bool(node.test, self.expr(node.test))
            return self.select(node, condition, self.expr(node.body), self.expr(node.orelse))
        if isinstance(node, ast.Call):
            return self.call(node)
        self.fail(node, f"{type(node).__name__} expressions are not supported")

    def name(self, node: ast.Name) -> _Value:
        if node.id.startswith(_MARK):
            return self.read(node, node.id)
        if node.id in self.env:
            return self.env[node.id]
        if node.id in self.partial:
            self.fail(node, f"{node.id!r} is set on only one branch of the if at line {self.partial[node.id]}: "
                            f"set it before the if, or on every branch")
        if node.id in WRANGLE_FUNCTIONS:
            self.fail(node, f"{node.id} is a function: call it, {WRANGLE_FUNCTIONS[node.id].split(':')[0]}")
        self.fail(node, f"unknown name {node.id!r}{_suggest(node.id, list(self.env))}")

    def boolean(self, at: ast.AST, operation: str, values: Sequence[_Value]) -> _Value:
        result = values[0]
        if operation == "NOT":
            if result.const is not None:
                return _Value("bool", const=float(not result.const))
            key = self.node(at, "FunctionNodeBooleanMath", {"operation": "NOT"}, {"Boolean": result})
            return _Value("bool", f"{key}.Boolean")
        for other in values[1:]:
            if result.const is not None and other.const is not None:
                folded = (bool(result.const) and bool(other.const)) if operation == "AND" else \
                    (bool(result.const) or bool(other.const))
                result = _Value("bool", const=float(folded))
                continue
            key = self.node(at, "FunctionNodeBooleanMath", {"operation": operation},
                            {"Boolean": result, "Boolean_001": other})
            result = _Value("bool", f"{key}.Boolean")
        return result

    def compare(self, at: ast.AST, operation: str, a: _Value, b: _Value) -> _Value:
        if not operation:
            self.fail(at, "only < > <= >= == != comparisons are supported")
        if a.kind == "vector" or b.kind == "vector":
            self.fail(at, "vectors cannot be compared: compare components (v.x) or lengths")
        a, b = self.as_float(at, a), self.as_float(at, b)
        if a.const is not None and b.const is not None:
            return _Value("bool", const=float(_COMPARE_FOLD[operation](float(a.const), float(b.const))))  # pyright: ignore[reportArgumentType]
        inputs: dict[str, _Value | Const | str] = {"A": a, "B": b}
        if operation in ("EQUAL", "NOT_EQUAL"):
            inputs["Epsilon"] = 0.0  # exact, as in VEX (the node's default allows 0.001)
        key = self.node(at, "FunctionNodeCompare", {"data_type": "FLOAT", "operation": operation}, inputs)
        return _Value("bool", f"{key}.Result")

    def call(self, node: ast.Call) -> _Value:
        if not isinstance(node.func, ast.Name):
            self.fail(node, "only the wrangle functions can be called")
        name = node.func.id
        if name not in WRANGLE_FUNCTIONS:
            self.fail(node, f"unknown function {name!r}{_suggest(name, list(WRANGLE_FUNCTIONS))}")
        if node.keywords:
            self.fail(node, f"{name} takes its arguments in order, without names: {WRANGLE_FUNCTIONS[name]}")
        if name == "chf":
            return self.slider(node)
        args = [self.expr(a) for a in node.args]
        low, high = _ARITY[name]
        if not low <= len(args) <= high:
            count = str(low) if low == high else f"{low} to {high}"
            self.fail(node, f"{name} takes {count} arguments, not {len(args)}: {WRANGLE_FUNCTIONS[name]}")
        return self.function(node, name, args)

    def function(self, at: ast.AST, name: str, args: list[_Value]) -> _Value:
        if name in _UNARY:
            operation = _UNARY[name]
            if args[0].kind == "vector" and operation in _VECTOR_MATH:
                return self.vector_math(at, _VECTOR_MATH[operation], args[0])
            def unary(x: _Value) -> _Value:
                return self.math(at, operation, x)

            return self.componentwise(at, unary, args)
        if name == "log":
            def log(x: _Value, base: _Value) -> _Value:
                return self.math(at, "LOGARITHM", x, base)

            return self.componentwise(at, log, [args[0], args[1] if len(args) > 1 else _Value("float", const=math.e)])
        if name in ("pow", "min", "max"):
            operation = {"pow": "POWER", "min": "MINIMUM", "max": "MAXIMUM"}[name]
            if any(a.kind == "vector" for a in args):
                return self.vector_math(at, _VECTOR_MATH[operation], *args)
            return self.math(at, operation, *args)
        if name == "clamp":
            if any(a.kind == "vector" for a in args):
                return self.vector_math(at, "MAXIMUM", self.vector_math(at, "MINIMUM", args[0], args[2]), args[1])
            if all(a.const is not None for a in args):
                x, low, high = (float(a.const) for a in args)  # pyright: ignore[reportArgumentType]
                return _Value("float", const=min(max(x, low), high))
            key = self.node(at, "ShaderNodeClamp", {"clamp_type": "MINMAX"},
                            {"Value": self.as_float(at, args[0]), "Min": self.as_float(at, args[1]),
                             "Max": self.as_float(at, args[2])})
            return _Value("float", f"{key}.Result")
        if name == "lerp":
            return self.lerp(at, *args)
        if name == "fit":
            def fit(*values: _Value) -> _Value:
                return self.map_range(at, "LINEAR", *values)

            return self.componentwise(at, fit, args)
        if name == "smoothstep":
            def smooth(low: _Value, high: _Value, x: _Value) -> _Value:
                return self.map_range(at, "SMOOTHSTEP", x, low, high, _Value("float", const=0.0),
                                      _Value("float", const=1.0))

            return self.componentwise(at, smooth, args)
        if name in ("length", "normalize", "dot", "cross", "distance"):
            operation = {"length": "LENGTH", "normalize": "NORMALIZE", "dot": "DOT_PRODUCT",
                         "cross": "CROSS_PRODUCT", "distance": "DISTANCE"}[name]
            return self.vector_math(at, operation, *args)
        if name == "noise":
            scale = self.as_float(at, args[1]) if len(args) > 1 else _Value("float", const=1.0)
            key = self.node(at, "ShaderNodeTexNoise", {"noise_dimensions": "3D"},
                            {"Vector": self.as_vector(at, args[0]), "Scale": scale})
            return _Value("float", f"{key}.Fac")
        if name == "rand":
            key = self.node(at, "FunctionNodeRandomValue", {"data_type": "FLOAT"},
                            {"Min": 0.0, "Max": 1.0, "ID": self.as_int(at, args[0]), "Seed": 0})
            return _Value("float", f"{key}.Value")
        assert name == "vector"
        if len(args) == 2:
            self.fail(at, "vector takes 1 or 3 arguments: vector(x, y, z) or vector(x)")
        return self.vector_of(at, args * 3 if len(args) == 1 else args)

    def lerp(self, at: ast.AST, a: _Value, b: _Value, t: _Value) -> _Value:
        factor = self.as_float(at, t)
        if a.kind == "vector" or b.kind == "vector":
            difference = self.vector_math(at, "SUBTRACT", b, a)
            return self.vector_math(at, "ADD", a, self.vector_math(at, "SCALE", difference, scale=factor))
        return self.math(at, "ADD", a, self.math(at, "MULTIPLY", self.math(at, "SUBTRACT", b, a), factor))

    def map_range(self, at: ast.AST, interpolation: str, *args: _Value) -> _Value:
        x, from_low, from_high, to_low, to_high = (self.as_float(at, a) for a in args)
        if all(v.const is not None for v in (x, from_low, from_high, to_low, to_high)):
            value, a, b, c, d = (float(v.const) for v in (x, from_low, from_high, to_low, to_high))  # pyright: ignore[reportArgumentType]
            factor = (value - a) / (b - a) if b != a else 0.0
            factor = min(max(factor, 0.0), 1.0)
            if interpolation == "SMOOTHSTEP":
                factor = factor * factor * (3.0 - 2.0 * factor)
            return _Value("float", const=c + factor * (d - c))
        key = self.node(at, "ShaderNodeMapRange", {"data_type": "FLOAT", "interpolation_type": interpolation,
                                                    "clamp": True},
                        {"Value": x, "From Min": from_low, "From Max": from_high, "To Min": to_low,
                         "To Max": to_high})
        return _Value("float", f"{key}.Result")

    def slider(self, node: ast.Call) -> _Value:
        args = node.args
        if not 1 <= len(args) <= 2 or not isinstance(args[0], ast.Constant) or not isinstance(args[0].value, str):
            self.fail(node, "chf takes a name in quotes and a default number: chf(\"amplitude\", 0.1)")
        name = args[0].value.strip()
        if not name or len(name) > 64:
            self.fail(node, "a chf name is 1 to 64 characters")
        default = self.expr(args[1]) if len(args) > 1 else _Value("float", const=0.0)
        if default.const is None or default.kind == "vector":
            self.fail(node, "chf's default is a number written out, like 0.5")
        assert isinstance(default.const, float)
        if name in self.params and self.params[name] != default.const:
            self.fail(node, f"chf({name!r}) has two defaults: {self.params[name]} and {default.const}")
        self.params[name] = default.const
        return _Value("float", f"in.{_PARAMETER}{name}")

    # The group

    def spec(self) -> dict[str, Any]:
        """The node-tree spec: the program's values, captured together, then stored."""
        nodes, links = self.nodes, self.links
        nodes["in"] = {"type": "NodeGroupInput"}
        nodes["out"] = {"type": "NodeGroupOutput"}
        geometry = f"in.{_GEOMETRY}"
        if self.order:
            capture = {"type": "GeometryNodeCaptureAttribute", "props": {"domain": self.domain},
                       "items": {"capture_items": [[_SOCKET_TYPE[self.kinds[n]], f"@{n}"] for n in self.order]},
                       "inputs": {}}
            nodes["capture"] = capture
            for name in self.order:
                self.feed("capture", f"@{name}", self.written[name])
            links.append([geometry, "capture.Geometry"])
            geometry = "capture.Geometry"
            for index, name in enumerate(n for n in self.order if n != "P"):
                key = f"store{index}"
                nodes[key] = {"type": "GeometryNodeStoreNamedAttribute",
                              "props": {"data_type": _STORE_TYPE[self.kinds[name]], "domain": self.domain},
                              "inputs": {"Name": name}}
                links.extend(([geometry, f"{key}.Geometry"], [f"capture.@{name}", f"{key}.Value"]))
                geometry = f"{key}.Geometry"
            if "P" in self.order:
                nodes["position"] = {"type": "GeometryNodeSetPosition"}
                links.extend(([geometry, "position.Geometry"], ["capture.@P", "position.Position"]))
                geometry = "position.Geometry"
        links.append([geometry, f"out.{_GEOMETRY}"])
        _layout(nodes, links)
        return {"nodes": nodes, "links": links}


_PARAMETER = "\x00parameter:"  # placeholders for group sockets, replaced by their identifiers
_GEOMETRY = "\x00geometry"
_ARITY: dict[str, tuple[int, int]] = {
    **dict.fromkeys(_UNARY, (1, 1)), "log": (1, 2), "pow": (2, 2), "min": (2, 2), "max": (2, 2),
    "clamp": (3, 3), "lerp": (3, 3), "fit": (5, 5), "smoothstep": (3, 3), "length": (1, 1),
    "normalize": (1, 1), "dot": (2, 2), "cross": (2, 2), "distance": (2, 2), "noise": (1, 2), "rand": (1, 1),
    "vector": (1, 3), "chf": (1, 2),
}


def _fold_vector(operation: str, vectors: list[tuple[float, float, float]], scale: float | None) -> Const | None:
    a = vectors[0]
    b = vectors[1] if len(vectors) > 1 else (0.0, 0.0, 0.0)
    pairs = list(zip(a, b, strict=True))
    try:
        if operation in ("ADD", "SUBTRACT", "MULTIPLY", "DIVIDE", "MINIMUM", "MAXIMUM", "POWER", "MODULO"):
            return tuple(_MATH[operation](x, y) for x, y in pairs)  # pyright: ignore[reportReturnType]
        if operation in ("ABSOLUTE", "FLOOR", "CEIL", "SINE", "COSINE", "TANGENT"):
            return tuple(_MATH[operation](x) for x in a)  # pyright: ignore[reportReturnType]
        if operation == "FRACTION":
            return tuple(x - math.floor(x) for x in a)  # pyright: ignore[reportReturnType]
        if operation == "SCALE":
            assert scale is not None
            return tuple(x * scale for x in a)  # pyright: ignore[reportReturnType]
        if operation == "DOT_PRODUCT":
            return sum(x * y for x, y in pairs)
        if operation == "LENGTH":
            return math.sqrt(sum(x * x for x in a))
        if operation == "DISTANCE":
            return math.sqrt(sum((x - y) ** 2 for x, y in pairs))
        if operation == "NORMALIZE":
            length = math.sqrt(sum(x * x for x in a))
            return tuple(x / length for x in a) if length else (0.0, 0.0, 0.0)  # pyright: ignore[reportReturnType]
        if operation == "CROSS_PRODUCT":
            return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
    except (OverflowError, ValueError, ZeroDivisionError):
        return None
    return None


def _layout(nodes: dict[str, dict[str, Any]], links: list[list[str]]) -> None:
    """Columns by the longest path from the inputs, rows in order within each column."""
    depth = dict.fromkeys(nodes, 0)
    edges = [(a.partition(".")[0], b.partition(".")[0]) for a, b in links]
    for _ in range(len(nodes)):
        changed = False
        for source, target in edges:
            if depth[target] < depth[source] + 1:
                depth[target] = depth[source] + 1
                changed = True
        if not changed:
            break
    depth["out"] = max(depth.values()) + 1
    rows: dict[int, int] = {}
    for key, spec in nodes.items():
        column = depth[key]
        row = rows.get(column, 0)
        rows[column] = row + 1
        spec["location"] = [column * 200.0, -row * 170.0]


# --------------------------------------------------------------------------------------------
# API


def compile_wrangle(source: str, *, name: str = "Wrangle", domain: str = "POINT") -> bpy.types.NodeTree:
    """
    Compile a wrangle (see the module's notes for the language) to a Geometry Nodes group: a
    Geometry input, one float input per ``chf`` (its slider), a Geometry output. Every value the
    wrangle writes is captured in one Capture Attribute on the incoming geometry, then stored:
    Store Named Attribute per attribute (``domain``), Set Position for ``@P``. The group records
    ``agent_wrangle``: ``source``, ``domain``, ``writes`` and ``parameters`` (chf name: the
    modifier input's identifier).

    :param domain: One of ``DOMAINS``: what the wrangle runs over.
    :raises WrangleError: (a ``ValueError``) pointing at the line and column of what cannot
        compile: a syntax error, an unknown function, name or attribute type, a read-only
        attribute, a kind mismatch.
    :raises ValueError: For an unknown domain or a source over 100,000 characters.
    """
    if domain not in DOMAINS:
        raise ValueError(f"unknown domain {domain!r}{_suggest(domain, DOMAINS)}; domains: {', '.join(DOMAINS)}")
    if len(source) > _MAX_SOURCE:
        raise ValueError(f"a wrangle is at most {_MAX_SOURCE} characters, not {len(source)}")
    text = _Source(source)
    try:
        module = ast.parse(text.code, mode="exec")
    except SyntaxError as ex:
        line = ex.lineno or 1
        column = text.column(line, max((ex.offset or 1) - 1, 0)) + 1
        hint = "; blocks are indented, Python style (if x > 0: then an indented line)" if "{" in source else ""
        raise WrangleError(f"{ex.msg}{hint}", line, column, text.text(line)) from None
    except (RecursionError, MemoryError):
        raise WrangleError("the wrangle is nested too deeply", 1, 1) from None
    compiler = _Compiler(text, domain)
    try:
        compiler.block(module.body)
    except RecursionError:
        raise WrangleError("an expression is nested too deeply", 1, 1) from None
    spec = compiler.spec()

    tree = bpy.data.node_groups.new(name, "GeometryNodeTree")
    assert isinstance(tree, bpy.types.GeometryNodeTree)
    try:
        interface = tree.interface
        assert interface is not None
        # socket_type takes any socket idname; the stub lists only 'DEFAULT'.
        geometry_in = interface.new_socket("Geometry", in_out='INPUT',
                                           socket_type='NodeSocketGeometry')  # pyright: ignore[reportArgumentType]
        parameters: dict[str, str] = {}
        for parameter, default in compiler.params.items():
            socket = interface.new_socket(parameter, in_out='INPUT',
                                          socket_type='NodeSocketFloat')  # pyright: ignore[reportArgumentType]
            socket.default_value = default  # pyright: ignore[reportAttributeAccessIssue]
            parameters[parameter] = socket.identifier
        geometry_out = interface.new_socket("Geometry", in_out='OUTPUT',
                                            socket_type='NodeSocketGeometry')  # pyright: ignore[reportArgumentType]

        def resolve(reference: str) -> str:
            key, _, socket = reference.partition(".")
            if socket == _GEOMETRY:
                socket = geometry_in.identifier if key == "in" else geometry_out.identifier
            elif socket.startswith(_PARAMETER):
                socket = parameters[socket[len(_PARAMETER):]]
            return f"{key}.{socket}"

        spec["links"] = [[resolve(a), resolve(b)] for a, b in spec["links"]]
        _ = build_node_tree(tree, spec)
        tree.is_modifier = True
        tree["agent_wrangle"] = {"source": source, "domain": domain, "writes": list(compiler.order),
                                 "parameters": parameters}
    except BaseException:
        bpy.data.node_groups.remove(tree)
        raise
    return tree


def add_wrangle(
    obj: bpy.types.Object,
    source: str,
    *,
    name: str = "Wrangle",
    domain: str = "POINT",
) -> bpy.types.NodesModifier:
    """
    Compile a wrangle (``compile_wrangle``) and add it to ``obj`` as a Geometry Nodes modifier,
    last in the stack. Its ``chf`` sliders are the modifier's inputs: set one with
    ``set_parameter``.

    :raises TypeError: If ``obj`` cannot take a Geometry Nodes modifier.
    :raises WrangleError: If the source does not compile (nothing is added).
    """
    if obj.type not in ("MESH", "CURVES", "POINTCLOUD", "GREASEPENCIL", "VOLUME", "CURVE", "FONT"):
        raise TypeError(f"{obj.name!r} is a {obj.type} object, which cannot take a Geometry Nodes modifier")
    tree = compile_wrangle(source, name=name, domain=domain)
    try:
        modifier = obj.modifiers.new(name, 'NODES')
    except RuntimeError as ex:
        bpy.data.node_groups.remove(tree)
        raise TypeError(f"{obj.name!r} cannot take a Geometry Nodes modifier: {ex}") from ex
    assert isinstance(modifier, bpy.types.NodesModifier)
    modifier.node_group = tree
    return modifier


def set_parameter(modifier: bpy.types.NodesModifier, name: str, value: float) -> None:
    """
    Set a wrangle modifier's ``chf("name")`` slider.

    :raises ValueError: If the modifier runs no wrangle or the wrangle has no such slider.
    """
    group = modifier.node_group
    record = group.get("agent_wrangle") if group is not None else None
    if record is None:
        raise ValueError(f"modifier {modifier.name!r} does not run a wrangle")
    parameters = dict(record["parameters"])
    if name not in parameters:
        raise ValueError(f"the wrangle has no slider {name!r}{_suggest(name, list(parameters))}; "
                         f"sliders: {sorted(parameters)}")
    properties = modifier.properties
    assert properties is not None
    inputs = getattr(properties, "inputs")  # noqa: B009 (missing from the stub)
    getattr(inputs, parameters[name]).value = number_arg(value, "value")
