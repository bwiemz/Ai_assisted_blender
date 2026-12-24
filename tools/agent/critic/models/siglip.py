# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
``siglip``: SigLIP 2 (``google/siglip2-base-patch16-224``, Apache-2.0; the Hugging Face weights,
not Google's CC-BY JAX checkpoints): how well each lookdev render matches the asset's
description. A panel's value is the cosine similarity of its image embedding and the text's;
a view's value is the mean over its panels. Lower is worse. It reads ``LOOKDEV`` renders when the
request has any, else Blender's ``TOON`` panels, and needs ``text`` (lowercased, as the model was
trained).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np
import numpy.typing as npt

__all__ = ("ALWAYS_ADVISORY", "MODEL", "PASSES", "WORST", "embed_images", "load", "open_model", "score", "unload")

MODEL = "google/siglip2-base-patch16-224"
ALWAYS_ADVISORY = False
WORST = "min"
PASSES: tuple[str, ...] = ("LOOKDEV", "TOON")
_MEAN = (0.5, 0.5, 0.5)  # the model's preprocessor_config.json: 224 x 224, bilinear
_STD = (0.5, 0.5, 0.5)
_TEXT_TOKENS = 64  # SigLIP's text length, padded
_held: dict[str, Any] = {}


def open_model() -> dict[str, Any]:
    """
    The pinned weights and tokenizer, as ``{"model", "device", "tokenizer"}``: for another
    backend (``taste``) to hold its own copy and pass to :func:`embed_images` as ``held``.
    """
    from transformers import AutoModel, AutoTokenizer

    from ._common import device, snapshot

    folder = str(snapshot(MODEL))
    model = cast(Any, AutoModel.from_pretrained(folder, local_files_only=True))
    found = device()
    return {"device": found, "model": model.eval().to(found),
            "tokenizer": AutoTokenizer.from_pretrained(folder, local_files_only=True)}


def load() -> None:
    """Read the pinned weights and tokenizer."""
    _held.update(open_model())


def unload() -> None:
    """Drop the weights."""
    _held.clear()


def _features(found: Any) -> Any:
    """A features call's tensor (newer transformers return an output object holding it)."""
    return getattr(found, "pooler_output", found)


def embed_images(paths: Sequence[str], held: Mapping[str, Any] | None = None) -> npt.NDArray[np.float32]:
    """
    Unit image embeddings of the renders at ``paths``, a row each.

    :param held: The weights :func:`open_model` gave, else those :func:`load` read.
    :raises RuntimeError: When the model is not loaded.
    :raises ValueError: For an image that cannot be read.
    """
    import torch
    from PIL import Image

    from ._common import normalized, rgb

    using = _held if held is None else held
    model = using.get("model")
    if model is None:
        raise RuntimeError("siglip is not loaded")
    if not paths:
        return np.zeros((0, 768), np.float32)
    pixels = np.stack([normalized(rgb(path).resize((224, 224), Image.Resampling.BILINEAR), _MEAN, _STD)
                       for path in paths])
    with torch.inference_mode():
        seen = _features(model.get_image_features(pixel_values=torch.from_numpy(pixels).to(using["device"])))
    return torch.nn.functional.normalize(seen.float(), dim=-1).cpu().numpy().astype(np.float32)


def score(images: Sequence[Mapping[str, str]], context: Mapping[str, Any]) -> dict[str, float]:
    """
    Image-text similarity per view (module notes).

    :raises RuntimeError: When the model is not loaded.
    :raises ValueError: Without ``text`` or lookdev panels, or for an image it cannot read.
    """
    import torch

    from ._common import select

    model, tokenizer = _held.get("model"), _held.get("tokenizer")
    if model is None or tokenizer is None:
        raise RuntimeError("siglip is not loaded")
    text = context.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("siglip needs the asset's description: send text")
    chosen = select(images, PASSES, "siglip", first=True)
    seen = embed_images([image["path"] for image in chosen])
    # SigLIP 2 was trained on lowercased text: "A Red Cube" must read as "a red cube".
    tokens = tokenizer([text.lower()], padding="max_length", max_length=_TEXT_TOKENS, truncation=True,
                       return_tensors="pt")
    with torch.inference_mode():
        said = _features(model.get_text_features(input_ids=tokens["input_ids"].to(_held["device"])))
    said = torch.nn.functional.normalize(said.float(), dim=-1).cpu().numpy()
    similarity = (seen @ said.T)[:, 0]
    values: dict[str, list[float]] = {}
    for image, value in zip(chosen, similarity, strict=True):
        values.setdefault(image["view"], []).append(float(value))
    return {view: float(np.mean(found)) for view, found in values.items()}
