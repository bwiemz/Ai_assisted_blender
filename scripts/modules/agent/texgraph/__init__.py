# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Tiling texture graphs, in the manner of Substance Designer: a JSON-able graph of image
operations (noise, cells, bricks, tile samplers, flood fills, blurs, warps, levels, blends,
height to normal and AO, ...) evaluated to tiling PBR maps, written as PNGs, turned into a
Blender material, or exported as a package with a MaterialX material and each engine's texture
set.

Typical use::

    from agent import texgraph
    print(texgraph.describe_ops())                        # what each op takes
    graph = texgraph.load_example("stone_tiles")
    maps = texgraph.evaluate(graph, size=1024, params={"stone_count": 8})
    material = texgraph.to_material(maps, "Stone")
    texgraph.export_package(graph, "//textures/stone", presets={"mossy": {"moss": 0.7}})
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .._result import returns
from . import ops as _ops  # registers the op library
from .graph import OPS, Context, Input, Op, describe_ops, evaluate, op
from .package import (
    ENGINES,
    SLIDERS,
    export_package,
    to_material,
    validate_materialx,
    write_outputs,
)

__all__ = (
    "ENGINES",
    "EXAMPLES",
    "OPS",
    "SLIDERS",
    "Context",
    "Input",
    "Op",
    "describe_ops",
    "evaluate",
    "export_package",
    "load_example",
    "op",
    "to_material",
    "validate_materialx",
    "write_outputs",
)

del _ops

_EXAMPLES = Path(__file__).parent / "examples"

#: The example graphs shipped with the package (names for ``load_example``).
EXAMPLES: tuple[str, ...] = tuple(sorted(p.stem for p in _EXAMPLES.glob("*.json")))


@returns("nodes", "outputs", optional=("size", "seed", "params", "name", "doc"),
          nested={"nodes": ("*",), "outputs": ("*",), "params": ("*",)})
def load_example(name: str) -> dict[str, Any]:
    """One of the ``EXAMPLES`` graphs, as a dict to evaluate or edit."""
    if name not in EXAMPLES:
        from ..schema import suggest

        raise ValueError(f"unknown example {name!r}{suggest(name, EXAMPLES)}; examples: {', '.join(EXAMPLES)}")
    graph: dict[str, Any] = json.loads((_EXAMPLES / f"{name}.json").read_text())
    return graph
