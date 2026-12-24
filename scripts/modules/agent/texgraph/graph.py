# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Texture graph evaluation: a JSON-able graph of image operations, evaluated to tiling maps.

A graph is a mapping::

    {
        "size": 512,                       # pixels per side (8 to 8192); optional
        "seed": 0,                         # varies every random op at once; optional
        "params": {"brick_count": {"default": 8, "min": 1, "max": 32, "doc": "bricks per row"}},
        "nodes": {
            "bricks": {"op": "bricks", "x_count": "$brick_count"},
            "height": {"op": "bevel", "input": "bricks", "width": 0.01},
        },
        "outputs": {"height": "height"},   # output name to node id
    }

A node names its ``op`` (see ``OPS`` and ``describe_ops``), sets the op's fields (a field left
out takes the op's default; ``"$name"`` reads a parameter) and names the node feeding each of
the op's inputs. Images are float32 arrays, H x W (grey) or H x W x C (colour), bottom row
first as Blender stores images; every op wraps at the edges, so every output tiles. Lengths are
in tiles (0.01 is a hundredth of the texture's side), so a graph looks the same at any size;
angles are in degrees.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from .._numbers import finite
from .._result import returns
from ..schema import suggest

__all__ = ("OPS", "Context", "Input", "Op", "describe_ops", "evaluate", "op")

Image = npt.NDArray[np.float32]

MIN_SIZE = 8
MAX_SIZE = 8192
INPUT_KINDS = ("any", "gray", "color", "normal", "pattern")
CATEGORIES = ("generator", "pattern", "filter", "material")
_NODE_KEYS = frozenset(("op", "doc", "label"))


@dataclass(frozen=True)
class Context:
    """What an op knows about the evaluation: the image size, the graph's seed, the domain's
    offset (in tiles; generators sample their pattern there, which rolls the result) and the
    external images ``evaluate`` was given."""

    size: int
    seed: int = 0
    offset: tuple[float, float] = (0.0, 0.0)
    inputs: Mapping[str, Image] = field(default_factory=dict[str, Image])

    @property
    def shift(self) -> tuple[int, int]:
        """The offset in whole pixels (x, y)."""
        return (round(self.offset[0] * self.size) % self.size, round(self.offset[1] * self.size) % self.size)

    def pixels(self) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        """Each pixel's column and row in the offset domain, wrapped (2D arrays)."""
        sx, sy = self.shift
        index = np.arange(self.size, dtype=np.int64)
        return np.meshgrid((index + sx) % self.size, (index + sy) % self.size)

    def uv(self, offset: Sequence[float] = (0.0, 0.0)) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Each pixel centre's position in the offset domain, in tiles in [0, 1) (2D arrays);
        ``offset`` (tiles) shifts it further."""
        x, y = self.pixels()
        u = ((x + 0.5) / self.size + float(offset[0])) % 1.0
        v = ((y + 0.5) / self.size + float(offset[1])) % 1.0
        return u, v

    def native_offset(self, offset: Sequence[float] = (0.0, 0.0)) -> tuple[float, float]:
        """The domain offset for a native kernel: the whole-pixel shift plus ``offset``."""
        sx, sy = self.shift
        return (sx / self.size + float(offset[0]), sy / self.size + float(offset[1]))

    def node_seed(self, seed: int) -> int:
        """A node's ``seed`` field combined with the graph's seed."""
        return (self.seed * 1000003 + seed) & 0x7FFFFFFF


@dataclass(frozen=True)
class Input:
    """An op's input: its name, what it expects and whether it may be left unconnected.

    ``kind`` is ``gray``, ``color`` (an RGB image; grey is spread to RGB), ``normal`` (an encoded
    normal map), ``pattern`` (a stamp, evaluated without the domain offset: it is copied about,
    not placed) or ``any``.
    """

    name: str
    kind: str = "any"
    required: bool = True


OpFunction = Callable[[Context, Mapping[str, Image], Mapping[str, Any]], Image]


@dataclass(frozen=True)
class Op:
    """A registered op: ``fn(context, inputs, fields) -> image``; ``fields`` holds every field,
    defaults filled in and parameters resolved."""

    name: str
    fn: OpFunction
    category: str
    inputs: tuple[Input, ...]
    fields: Mapping[str, Any]
    choices: Mapping[str, tuple[str, ...]]
    doc: str

    @property
    def summary(self) -> str:
        return self.doc.split("\n\n", 1)[0].replace("\n", " ")


#: Every op by name.
OPS: dict[str, Op] = {}


def op(name: str, *, category: str, inputs: Sequence[Input] = (), fields: Mapping[str, Any] | None = None,
       choices: Mapping[str, Sequence[str]] | None = None) -> Callable[[OpFunction], OpFunction]:
    """Register the decorated function as op ``name``; its docstring is the op's help."""
    if category not in CATEGORIES:
        raise ValueError(f"category must be one of {', '.join(CATEGORIES)}")

    def register(fn: OpFunction) -> OpFunction:
        if name in OPS:
            raise ValueError(f"op {name!r} is registered twice")
        for item in inputs:
            if item.kind not in INPUT_KINDS:
                raise ValueError(f"op {name!r}: input kind {item.kind!r} is not one of {', '.join(INPUT_KINDS)}")
        OPS[name] = Op(name, fn, category, tuple(inputs), dict(fields or {}),
                       {k: tuple(v) for k, v in (choices or {}).items()}, inspect.cleandoc(fn.__doc__ or ""))
        return fn

    return register


def describe_ops() -> str:
    """Every op, by category: its inputs, its fields with their defaults, and its help."""
    lines = [("Images are float32, bottom row first; lengths in tiles, angles in degrees. "
              "Inputs name other nodes; fields take values or \"$param\".")]
    for category in CATEGORIES:
        lines += ["", f"{category.upper()}S"]
        for item in sorted((o for o in OPS.values() if o.category == category), key=lambda o: o.name):
            ins = ", ".join(f"{i.name}: {i.kind}" + ("" if i.required else "?") for i in item.inputs)
            fields = ", ".join(f"{k}={v!r}" + (f" {{{'|'.join(item.choices[k])}}}" if k in item.choices else "")
                               for k, v in item.fields.items())
            lines.append(f"  {item.name}({ins}) {fields}".rstrip())
            lines.append(f"      {item.summary}")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------
# Checking


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and finite(value)


def _params(graph: Mapping[str, Any], overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    declared = graph.get("params", {})
    if not isinstance(declared, Mapping):
        raise TypeError("graph['params'] must be a mapping of name to {'default', 'min', 'max', 'doc'}")
    values: dict[str, Any] = {}
    specs: dict[str, Mapping[str, Any]] = {}
    for name, spec in declared.items():
        if not isinstance(spec, Mapping) or "default" not in spec:
            raise ValueError(f"param {name!r} needs a 'default'")
        specs[str(name)] = spec
        values[str(name)] = spec["default"]
    for name, value in (overrides or {}).items():
        if name not in values:
            raise ValueError(f"unknown param {name!r}{suggest(name, values)}; params: {', '.join(values) or 'none'}")
        values[name] = value
    for name, value in values.items():
        low, high = specs[name].get("min"), specs[name].get("max")
        if (low is not None or high is not None) and not _number(value):
            raise ValueError(f"param {name!r} must be a finite number, not {value!r}")
        if (low is not None and value < low) or (high is not None and value > high):
            raise ValueError(f"param {name!r} = {value} is outside {low} to {high}")
    return values


def _field(node_id: str, item: Op, key: str, value: Any, params: Mapping[str, Any]) -> Any:
    where = f"node {node_id!r} ({item.name}) field {key!r}"
    if isinstance(value, str) and value.startswith("$"):
        name = value[1:]
        if name not in params:
            raise ValueError(f"{where}: unknown param {name!r}{suggest(name, params)}")
        value = params[name]
    default = item.fields[key]
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise TypeError(f"{where} must be true or false, not {value!r}")
    elif isinstance(default, int):
        if not _number(value) or float(value) != int(value):
            raise TypeError(f"{where} must be a whole number, not {value!r}")
        value = int(value)
    elif isinstance(default, float):
        if not _number(value):
            raise TypeError(f"{where} must be a finite number, not {value!r}")
        value = float(value)
    elif isinstance(default, str):
        if not isinstance(value, str):
            raise TypeError(f"{where} must be text, not {value!r}")
        options = item.choices.get(key)
        if options and value not in options:
            raise ValueError(f"{where}: {value!r} is not one of {', '.join(options)}{suggest(value, options)}")
    elif isinstance(default, (list, tuple)):
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise TypeError(f"{where} must be a list, not {value!r}")
        value = list(value)
    return value


@dataclass
class _Plan:
    nodes: dict[str, tuple[Op, dict[str, str], dict[str, Any]]]
    outputs: dict[str, str]


def _plan(graph: Mapping[str, Any], params: Mapping[str, Any]) -> _Plan:
    nodes = graph.get("nodes")
    outputs = graph.get("outputs")
    if not isinstance(nodes, Mapping) or not nodes:
        raise ValueError("graph['nodes'] must be a non-empty mapping of node id to node")
    if not isinstance(outputs, Mapping) or not outputs:
        raise ValueError("graph['outputs'] must be a non-empty mapping of output name to node id")
    planned: dict[str, tuple[Op, dict[str, str], dict[str, Any]]] = {}
    for node_id, node in nodes.items():
        if not isinstance(node, Mapping) or "op" not in node:
            raise ValueError(f"node {node_id!r} must be a mapping with an 'op'")
        name = str(node["op"])
        if name not in OPS:
            raise ValueError(f"node {node_id!r}: unknown op {name!r}{suggest(str(name), OPS)}")
        item = OPS[name]
        input_names = {i.name for i in item.inputs}
        links: dict[str, str] = {}
        fields = dict(item.fields)
        for key, value in node.items():
            if key in _NODE_KEYS:
                continue
            if key in input_names:
                if not isinstance(value, str) or value not in nodes:
                    raise ValueError(f"node {node_id!r} input {key!r}: unknown node {value!r}"
                                     f"{suggest(str(value), nodes)}")
                links[key] = value
            elif key in item.fields:
                fields[key] = _field(str(node_id), item, key, value, params)
            else:
                known = (*input_names, *item.fields)
                raise ValueError(f"node {node_id!r} ({name}): unknown key {key!r}{suggest(key, known)}; "
                                 f"inputs: {', '.join(sorted(input_names)) or 'none'}; "
                                 f"fields: {', '.join(item.fields) or 'none'}")
        for item_input in item.inputs:
            if item_input.required and item_input.name not in links:
                raise ValueError(f"node {node_id!r} ({name}) needs its {item_input.name!r} input")
        planned[str(node_id)] = (item, links, fields)
    named: dict[str, str] = {}
    for output, node_id in outputs.items():
        if node_id not in planned:
            raise ValueError(f"output {output!r}: unknown node {node_id!r}{suggest(str(node_id), planned)}")
        named[str(output)] = str(node_id)
    return _Plan(planned, named)


# --------------------------------------------------------------------------------------------
# Evaluation


def _coerce(image: Image, kind: str, size: int, where: str) -> Image:
    if kind == "color" and image.ndim == 2:
        return np.repeat(image[:, :, None], 3, axis=2)
    if kind == "gray" and image.ndim == 3:
        rgb = image[:, :, :3] if image.shape[2] >= 3 else np.repeat(image[:, :, :1], 3, axis=2)
        return (rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)).astype(np.float32)
    if kind == "normal" and (image.ndim != 3 or image.shape[2] < 3):
        raise ValueError(f"{where} expects a normal map (RGB), got a grey image")
    if image.shape[:2] != (size, size):
        raise ValueError(f"{where}: image is {image.shape[1]} x {image.shape[0]}, not {size} x {size}")
    return image


@returns(dynamic=True)
def evaluate(graph: Mapping[str, Any], *, size: int | None = None, params: Mapping[str, Any] | None = None,
             inputs: Mapping[str, npt.ArrayLike] | None = None,
             offset: Sequence[float] = (0.0, 0.0)) -> dict[str, Image]:
    """
    Evaluate a graph's outputs (only the nodes they need, each once).

    :param size: Pixels per side; default the graph's ``size``, else 512.
    :param params: Values for the graph's parameters (the rest keep their defaults).
    :param inputs: Images for ``input`` nodes, by name (size x size, bottom row first).
    :param offset: Shift of the whole domain in tiles: (0.5, 0.5) gives every output rolled by
        half its size. Used to check that a graph tiles.
    :return: Output name to image (float32, H x W or H x W x C).
    :raises ValueError: For an unknown op, field, node, param or output, a missing input, a
        field of the wrong type, a param out of its range, a cycle, a size out of range, or an
        op producing non-finite values (naming the node).
    """
    if not isinstance(cast(object, graph), Mapping):  # graphs arrive as parsed JSON, so check
        raise TypeError("graph must be a mapping")
    side = size if size is not None else graph.get("size", 512)
    if not isinstance(side, int) or isinstance(side, bool) or not MIN_SIZE <= side <= MAX_SIZE:
        raise ValueError(f"size must be a whole number from {MIN_SIZE} to {MAX_SIZE}, not {side!r}")
    seed = graph.get("seed", 0)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError(f"graph['seed'] must be a whole number, not {seed!r}")
    if len(offset) != 2 or not all(_number(o) for o in offset):
        raise ValueError(f"offset must be 2 finite numbers, not {offset!r}")
    external: dict[str, Image] = {}
    for name, value in (inputs or {}).items():
        array = np.ascontiguousarray(value, dtype=np.float32)
        if array.shape[:2] != (side, side) or array.ndim not in (2, 3):
            raise ValueError(f"input {name!r} must be {side} x {side} (x channels), not shape {array.shape}")
        if not np.isfinite(array).all():
            raise ValueError(f"input {name!r} has non-finite values")
        external[name] = array
    plan = _plan(graph, _params(graph, params))
    contexts = {
        True: Context(side, seed, (float(offset[0]), float(offset[1])), external),
        False: Context(side, seed, (0.0, 0.0), external),
    }
    # Every node, not only those the outputs reach: a cycle anywhere is a broken graph.
    _check_acyclic(plan)
    done: dict[tuple[str, bool], Image] = {}
    # How many consumers will still ask for each result: one is dropped from ``done`` once the
    # last has run, so a long graph at a large size holds only the images still needed.
    wanted = _consumers(plan)

    def run(node_id: str, shifted: bool) -> Image:
        key = (node_id, shifted)
        if key in done:
            return done[key]
        item, links, fields = plan.nodes[node_id]
        ins: dict[str, Image] = {}
        sources: list[tuple[str, bool]] = []
        for spec in item.inputs:
            if spec.name in links:
                source_key = (links[spec.name], shifted and spec.kind != "pattern")
                source = run(*source_key)
                sources.append(source_key)
                ins[spec.name] = _coerce(source, spec.kind, side, f"node {node_id!r} input {spec.name!r}")
        out = np.ascontiguousarray(item.fn(contexts[shifted], ins, fields), dtype=np.float32)
        for source_key in sources:
            wanted[source_key] -= 1
            if wanted[source_key] == 0:
                _ = done.pop(source_key, None)
        if out.shape[:2] != (side, side):
            raise ValueError(f"node {node_id!r} ({item.name}) made a {out.shape} image, not {side} x {side}")
        if not np.isfinite(out).all():
            raise ValueError(f"node {node_id!r} ({item.name}) made non-finite values")
        done[key] = out
        return out

    return {output: run(node_id, True) for output, node_id in plan.outputs.items()}


def _consumers(plan: _Plan) -> dict[tuple[str, bool], int]:
    """
    For each (node, shifted) result ``evaluate`` will make, how many times it is asked for: once
    per input linked to it, and once more for each output (which keeps outputs to the end).
    """
    count: dict[tuple[str, bool], int] = {}
    seen: set[tuple[str, bool]] = set()

    def visit(key: tuple[str, bool]) -> None:
        if key in seen:
            return
        seen.add(key)
        item, links, _ = plan.nodes[key[0]]
        for spec in item.inputs:
            if spec.name in links:
                source = (links[spec.name], key[1] and spec.kind != "pattern")
                count[source] = count.get(source, 0) + 1
                visit(source)

    for node_id in plan.outputs.values():
        key = (node_id, True)
        count[key] = count.get(key, 0) + 1
        visit(key)
    return count


def _check_acyclic(plan: _Plan) -> None:
    path: list[str] = []
    on_path: set[str] = set()
    finished: set[str] = set()

    def visit(node_id: str) -> None:
        if node_id in finished:
            return
        if node_id in on_path:
            cycle = [*path[path.index(node_id):], node_id]
            raise ValueError(f"the graph has a cycle: {' -> '.join(cycle)}")
        path.append(node_id)
        on_path.add(node_id)
        for source in plan.nodes[node_id][1].values():
            visit(source)
        path.pop()
        on_path.discard(node_id)
        finished.add(node_id)

    for node_id in plan.nodes:
        visit(node_id)
