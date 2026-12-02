# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
agent: BlenderAgent's toolkit for building and checking game assets headlessly.

Submodules (imported on first use, e.g. ``agent.health.report(obj)``):

- ``health``      mesh health report (topology, poles, self-intersections, UVs)
- ``snapshot``    multi-view diagnostic images (clay, wire, normals, attributes)
- ``schema``      live node/RNA schema reflection and a validated node-tree builder
- ``checkpoint``  in-memory checkpoints and rollback transactions
- ``sculpt``      headless sculpt strokes and sculpt layers
- ``retopo``      guided quad remesh, anime head template, template fitting
- ``normals``     stylized custom normals, outline normals in colours/UVs
- ``face_sdf``    face shadow SDF threshold maps
- ``rig``         rig builder, face shapes, RBF correctives, secondary chains, spring bones
- ``skin``        voxel skinning, weight checks, deformation diagnostics
- ``texture``     mesh maps, layer stacks, multi-channel bakes, channel packing
- ``uv``          islands, texel density, straightening, packing, trim sheets

Conventions: world-space metres unless a docstring says "object space"; images are row-major
with the bottom row first; UVs are Blender UVs (v = 0 at the bottom).

Call ``agent.docs()`` for this overview, ``agent.docs("sculpt")`` for a module's functions and
``agent.docs("sculpt.stroke")`` for one function.
"""

from __future__ import annotations

import importlib
import inspect
from types import ModuleType
from typing import TYPE_CHECKING

from _agent import __version__ as core_version

if TYPE_CHECKING:
    # Submodules load lazily through ``__getattr__`` below; this tells type checkers they exist.
    # Add each submodule here when it is created.
    from . import checkpoint as checkpoint
    from . import face_sdf as face_sdf
    from . import health as health
    from . import normals as normals
    from . import retopo as retopo
    from . import rig as rig
    from . import schema as schema
    from . import sculpt as sculpt
    from . import skin as skin
    from . import snapshot as snapshot
    from . import texture as texture
    from . import uv as uv

__all__ = (
    "core_version",
    "docs",
)

SUBMODULES: tuple[str, ...] = (
    "health",
    "snapshot",
    "schema",
    "checkpoint",
    "sculpt",
    "retopo",
    "normals",
    "face_sdf",
    "rig",
    "skin",
    "texture",
    "uv",
)


def __getattr__(name: str) -> ModuleType:
    if name in SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module 'agent' has no attribute {name!r}")


def _public_members(module: ModuleType) -> list[tuple[str, object]]:
    names = getattr(module, "__all__", None)
    if names is None:
        names = [n for n in vars(module) if not n.startswith("_")]
    members: list[tuple[str, object]] = []
    for name in names:
        value = getattr(module, name, None)
        defined_here = getattr(value, "__module__", module.__name__).startswith(module.__name__)
        if (inspect.isfunction(value) or inspect.isclass(value)) and defined_here:
            members.append((name, value))
    return members


def _signature(value: object) -> str:
    try:
        return str(inspect.signature(value))  # pyright: ignore[reportArgumentType]
    except (TypeError, ValueError):
        return "(...)"


def docs(topic: str | None = None) -> str:
    """
    Return reference text for the agent toolkit.

    :param topic: None for the overview, a submodule name ("sculpt") for its public functions
        with one-line summaries, or "module.function" for one function's full docstring.
    """
    if topic is None:
        lines = [f"agent (core {core_version})", "", inspect.cleandoc(__doc__ or "")]
        return "\n".join(lines)

    module_name, _, member = topic.partition(".")
    if module_name not in SUBMODULES:
        raise ValueError(f"unknown topic {topic!r}; submodules: {', '.join(SUBMODULES)}")
    try:
        module = importlib.import_module(f".{module_name}", __name__)
    except ImportError as ex:
        return f"agent.{module_name} is not available in this build: {ex}"

    if member:
        value = getattr(module, member, None)
        if value is None:
            raise ValueError(f"agent.{module_name} has no {member!r}")
        return f"agent.{topic}{_signature(value)}\n\n{inspect.getdoc(value) or ''}"

    lines = [f"agent.{module_name}: {inspect.getdoc(module) or ''}", ""]
    for name, value in _public_members(module):
        summary = (inspect.getdoc(value) or "").split("\n", 1)[0]
        lines.append(f"- {name}{_signature(value)}: {summary}")
    return "\n".join(lines)
