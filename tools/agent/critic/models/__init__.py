# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The critic worker's model backends, by name (``names``, ``backend``).

A backend is a module beside this file with:

- ``ADVISORY``: True while its scores only advise (every learned model, until calibrated);
- ``WORST``: ``"min"`` or ``"max"``, the end of its scores that is worse;
- ``load() -> None`` and ``unload() -> None``;
- ``score(images, text) -> dict[str, float]``: a value per view, from the images (each
  ``{"path", "view", "pass"}``) and the asset's description (None when it has none). It raises
  ValueError for an image it cannot read, naming the image.

Backends import torch and read their weights in ``load``, never at import, so the worker and
its tests start without them; the weights are local files in ``HF_HOME`` (``fetch.py``).
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from typing import Protocol, cast

__all__ = ("BACKENDS", "Backend", "backend", "names")

#: Model names and their modules beside this file.
BACKENDS: dict[str, str] = {"fake": "fake"}


class Backend(Protocol):
    """What the worker uses of a backend module (module notes)."""

    ADVISORY: bool
    WORST: str

    def load(self) -> None:
        """Read the weights (onto the GPU, when there is one)."""

    def unload(self) -> None:
        """Drop the weights."""

    def score(self, images: Sequence[Mapping[str, str]], text: str | None) -> dict[str, float]:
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
