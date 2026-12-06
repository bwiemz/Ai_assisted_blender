# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The hero's base meshes, as data this package owns: ``data/hero_base.blend``, made once by
``tools/agent/hero/build_base.py`` from two CC0 sources (``data/LICENSES.md``).

- ``HeroBase.Body``: MPFB2 2.0.18's default human (its bundled base mesh), its helper geometry
  removed and its head cut away below the jaw on one quad ring, so its neck is one open loop. Its
  20 shape keys are MPFB2's build targets, each end a key of its own (slider 0 to 1):
  ``build_<name>`` and ``build_<name>_low`` for the macros muscle, weight, height and
  proportions, and the measured chest, waist, hips, shoulders, legs and arms.
- ``HeroBase.Head``: Blender Studio's Human Base Meshes v1.4.1 ``Head - Stylized``, its neck cap
  removed, so its neck is one open loop.

Each object holds ``agent_provenance``: ``{"source", "version", "licence", "url"}``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import bpy

from .._numbers import shown

__all__ = ("DATA", "KINDS", "OBJECTS", "load")

#: The bundled file.
DATA = Path(__file__).with_name("data") / "hero_base.blend"
#: Each kind :func:`load` takes, and its object's name in :data:`DATA`.
OBJECTS: dict[str, str] = {"BODY": "HeroBase.Body", "HEAD": "HeroBase.Head"}
#: The kinds :func:`load` takes.
KINDS: tuple[str, ...] = tuple(OBJECTS)
_LFS_POINTER = b"version https://git-lfs"


def load(which: str) -> bpy.types.Object:
    """
    Append a base mesh from :data:`DATA` into the scene's collection: a new object and mesh each
    time, named the Blender way (``HeroBase.Body``, then ``HeroBase.Body.001``).

    :param which: ``"BODY"`` or ``"HEAD"``.
    :return: The object.
    :raises TypeError: For a ``which`` that is not a string.
    :raises ValueError: For an unknown ``which``, or a bundled file that is missing or a Git LFS
        pointer not yet fetched.
    """
    if not isinstance(cast(object, which), str):
        raise TypeError(f"which must be one of {', '.join(KINDS)}, not {shown(which)}")
    if which not in OBJECTS:
        raise ValueError(f"which must be one of {', '.join(KINDS)}, not {which!r}")
    if not DATA.is_file():
        raise ValueError(f"the hero base data {str(DATA)!r} is missing")
    with DATA.open("rb") as handle:
        if handle.read(len(_LFS_POINTER)) == _LFS_POINTER:
            raise ValueError(f"{str(DATA)!r} is a Git LFS pointer: fetch it with `git lfs pull`")
    scene = bpy.context.scene
    if scene is None:
        raise ValueError("no scene to load the hero base into")
    libraries: Any = bpy.data.libraries  # The type stubs give `load` no context-manager type.
    with libraries.load(str(DATA), link=False) as (_source, target):
        target.objects = [OBJECTS[which]]
    obj = cast("bpy.types.Object | None", cast(object, target.objects[0]))  # Names in, objects out.
    if obj is None:
        raise ValueError(f"{str(DATA)!r} holds no object {OBJECTS[which]!r}")
    obj.use_fake_user = False
    if obj.data is not None:
        obj.data.use_fake_user = False
    scene.collection.objects.link(obj)
    return obj
