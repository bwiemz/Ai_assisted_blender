# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The style bible's store (not a backend): DINOv2 embeddings of gold-standard renders in
``labels_dir()/bible/<name>.npz``, each with its pass, view and source file, and the model
revision that made them (a bible from another revision is refused: add its renders again).
``bible.py`` adds renders; ``dino`` measures panels against them.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import fetch  # beside the worker
import numpy as np
import numpy.typing as npt
from agent_labels import (
    labels_dir,  # beside the worker once installed, else scripts/modules
)

__all__ = ("DEFAULT", "Bible", "load", "path", "pinned", "save")

#: The bible ``dino`` reads when a request names none.
DEFAULT = "default"
_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")


def path(name: str) -> Path:
    """
    The file of the bible ``name``.

    :raises TypeError: For a ``name`` that is not a string.
    :raises ValueError: For a name that is not 1 to 64 letters, digits, ``_`` or ``-``.
    """
    if not isinstance(cast(object, name), str):
        raise TypeError(f"a bible's name must be a string, not {type(name).__name__}")
    if not _NAME.fullmatch(name):
        raise ValueError(f"a bible's name must be 1 to 64 letters, digits, '_' or '-', not {name!r}")
    return labels_dir() / "bible" / f"{name}.npz"


def pinned(model_id: str) -> str:
    """``model_id``'s revision as ``licences.json`` pins it, or ``""`` when it has no entry."""
    entry = fetch.find(fetch.read_licences(fetch.LICENCES), model_id)
    return str(entry["revision"]) if entry is not None else ""


@dataclass(frozen=True)
class Bible:
    """A loaded bible (module notes)."""

    name: str
    embeddings: npt.NDArray[np.float32]
    passes: npt.NDArray[np.str_]
    views: npt.NDArray[np.str_]
    sources: npt.NDArray[np.str_]

    def distance(self, vector: npt.NDArray[np.float32], pass_: str, view: str, nearest: int) -> float:
        """
        1 less the mean cosine similarity of the unit ``vector`` to its ``nearest`` closest gold
        embeddings of ``pass_`` and ``view``.

        :raises ValueError: When the bible has no render of that pass and view.
        """
        gold = self.embeddings[(self.passes == pass_) & (self.views == view)]
        if not len(gold):
            raise ValueError(f"the style bible {self.name!r} has no {pass_} render from the {view} view; add one")
        similarity = np.sort(gold @ vector)[-min(nearest, len(gold)):]
        return float(1.0 - np.mean(similarity))


def load(name: str, revision: str) -> Bible:
    """
    The bible ``name``, made by the model at ``revision``.

    :raises ValueError: For a bad name, a missing bible, or one made by another revision.
    """
    where = path(name)
    if not where.is_file():
        raise ValueError(f"there is no style bible {name!r} ({where}): build one with bible.py add {name} <sheets>")
    with np.load(where, allow_pickle=False) as held:
        made_by = str(held["revision"])
        found = Bible(name, held["embeddings"].astype(np.float32), held["passes"], held["views"], held["sources"])
    if made_by != revision:
        raise ValueError(f"the style bible {name!r} was embedded by DINOv2 revision {made_by}, not the pinned "
                         f"{revision}: add its renders again")
    return found


def save(bible: Bible, revision: str) -> Path:
    """Write ``bible`` (made by the model at ``revision``) in one step; returns its file."""
    where = path(bible.name)
    where.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    scratch = where.with_suffix(".tmp")
    with scratch.open("wb") as stream:
        np.savez(stream, revision=np.array(revision), embeddings=bible.embeddings, passes=bible.passes,
                 views=bible.views, sources=bible.sources)
    os.replace(scratch, where)
    return where
