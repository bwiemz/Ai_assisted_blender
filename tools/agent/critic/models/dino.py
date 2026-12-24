# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
``dino``: DINOv2-base (``facebook/dinov2-base``, Apache-2.0) embeddings of the CLAY and
SILHOUETTE panels, against a style bible (``models.gold``; ``bible.py`` adds to one). A panel's style distance is 1 less the
mean cosine similarity of its CLS embedding to the ``NEAREST`` closest gold embeddings of the
same pass and view; a view's value is the mean over its panels. Higher is worse.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np
import numpy.typing as npt

__all__ = ("ALWAYS_ADVISORY", "MODEL", "NEAREST", "PASSES", "WORST", "embed", "load", "open_model", "score",
           "unload")

MODEL = "facebook/dinov2-base"
ALWAYS_ADVISORY = False
WORST = "max"
PASSES: tuple[str, ...] = ("CLAY", "SILHOUETTE")
#: Gold embeddings a panel is compared with.
NEAREST = 5
_MEAN = (0.485, 0.456, 0.406)  # the model's preprocessor_config.json
_STD = (0.229, 0.224, 0.225)
_BATCH = 16
_held: dict[str, Any] = {}


def open_model() -> dict[str, Any]:
    """
    The pinned weights on the GPU (or the CPU), as ``{"model", "device"}``: for another backend
    (``taste``) to hold its own copy and pass to :func:`embed` as ``held``.
    """
    from transformers import AutoModel

    from ._common import device, snapshot

    model = cast(Any, AutoModel.from_pretrained(str(snapshot(MODEL)), local_files_only=True))
    found = device()
    return {"device": found, "model": model.eval().to(found)}


def load() -> None:
    """Read the pinned weights onto the GPU (or the CPU)."""
    _held.update(open_model())


def unload() -> None:
    """Drop the weights."""
    _held.clear()


def embed(paths: Sequence[str], held: Mapping[str, Any] | None = None) -> npt.NDArray[np.float32]:
    """
    Unit CLS embeddings of the panels at ``paths``, a row each.

    :param held: The weights :func:`open_model` gave, else those :func:`load` read.
    :raises RuntimeError: When the model is not loaded.
    :raises ValueError: For an image that cannot be read.
    """
    import torch
    from PIL import Image

    from ._common import normalized, rgb, square

    using = _held if held is None else held
    model = using.get("model")
    if model is None:
        raise RuntimeError("dino is not loaded")
    rows: list[npt.NDArray[np.float32]] = []
    for start in range(0, len(paths), _BATCH):
        batch = np.stack([normalized(square(rgb(path), 256, 224, Image.Resampling.BICUBIC), _MEAN, _STD)
                          for path in paths[start:start + _BATCH]])
        with torch.inference_mode():
            found = model(pixel_values=torch.from_numpy(batch).to(using["device"])).pooler_output
        rows.append(found.float().cpu().numpy())
    vectors = np.concatenate(rows) if rows else np.zeros((0, 768), np.float32)
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)


def score(images: Sequence[Mapping[str, str]], context: Mapping[str, Any]) -> dict[str, float]:
    """
    Style distance per view against the bible ``context["bible"]`` (module notes).

    :raises ValueError: Without CLAY or SILHOUETTE panels, without that bible, or when it has no
        gold renders of a panel's pass and view.
    """
    from . import gold as _gold
    from ._common import select

    chosen = select(images, PASSES, "dino")
    gold = _gold.load(str(context.get("bible") or _gold.DEFAULT), _gold.pinned(MODEL))
    vectors = embed([image["path"] for image in chosen])
    values: dict[str, list[float]] = {}
    for image, vector in zip(chosen, vectors, strict=True):
        values.setdefault(image["view"], []).append(gold.distance(vector, image["pass"], image["view"], NEAREST))
    return {view: float(np.mean(found)) for view, found in values.items()}
