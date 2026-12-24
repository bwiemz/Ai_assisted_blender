# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The critic worker's model backends, by name (``names``, ``backend``).

A backend is a module beside this file with:

- ``ALWAYS_ADVISORY``: True when its scores only ever advise; otherwise they advise until the
  label store's ``calibration`` table has a row for the model (the worker checks);
- ``WORST``: ``"min"`` or ``"max"``, the end of its scores that is worse;
- ``PASSES``: the panels it reads (the worker sends it the request's images; it picks these);
- ``load() -> None`` and ``unload() -> None``;
- ``score(images, context) -> dict[str, float]``: a value per view (``reward3d`` and ``taste``:
  one value for the asset, under their ``KEY``), from the images (each
  ``{"path", "view", "pass"}``) and the request's ``context`` (``text``: the asset's description
  or None; ``bible``: the style bible's name). It raises ValueError for a request it cannot
  score (no panel it reads, an image it cannot read, no text where it needs one), naming why.

Backends import torch and read their weights in ``load``, never at import, so the worker and
its tests start without them; the weights are local files in ``HF_HOME`` (``fetch.py``).
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from typing import Any, Protocol, cast

__all__ = ("BACKENDS", "Backend", "backend", "names")

#: Model names and their modules beside this file.
BACKENDS: dict[str, str] = {"aesthetic": "aesthetic", "dino": "dino", "fake": "fake", "reward3d": "reward3d",
                            "siglip": "siglip", "taste": "taste"}


class Backend(Protocol):
    """What the worker uses of a backend module (module notes)."""

    ALWAYS_ADVISORY: bool
    WORST: str
    PASSES: tuple[str, ...]

    def load(self) -> None:
        """Read the weights (onto the GPU, when there is one)."""

    def unload(self) -> None:
        """Drop the weights."""

    def score(self, images: Sequence[Mapping[str, str]], context: Mapping[str, Any]) -> dict[str, float]:
        """A value per view."""
        ...


def names() -> list[str]:
    """The model names the worker knows, sorted."""
    return sorted(BACKENDS)


def backend(name: str) -> Backend:
    """
    The backend module for a model name.

    :raises TypeError: For a ``name`` that is not a string.
    :raises ValueError: For an unknown name, listing the known ones.
    """
    if not isinstance(cast(object, name), str):
        raise TypeError(f"a model name must be a string, not {type(name).__name__}")
    if name not in BACKENDS:
        raise ValueError(f"unknown model {name!r}; known: {', '.join(names())}")
    return cast(Backend, cast(object, importlib.import_module(f".{BACKENDS[name]}", __name__)))
