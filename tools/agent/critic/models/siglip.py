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

__all__ = ("ALWAYS_ADVISORY", "MODEL", "PASSES", "WORST", "load", "score", "unload")

MODEL = "google/siglip2-base-patch16-224"
ALWAYS_ADVISORY = False
WORST = "min"
PASSES: tuple[str, ...] = ("LOOKDEV", "TOON")
_MEAN = (0.5, 0.5, 0.5)  # the model's preprocessor_config.json: 224 x 224, bilinear
_STD = (0.5, 0.5, 0.5)
_TEXT_TOKENS = 64  # SigLIP's text length, padded
_held: dict[str, Any] = {}


def load() -> None:
    """Read the pinned weights and tokenizer."""
    from transformers import AutoModel, AutoTokenizer

    from ._common import device, snapshot

    folder = str(snapshot(MODEL))
    model = cast(Any, AutoModel.from_pretrained(folder, local_files_only=True))
    _held["device"] = device()
    _held["model"] = model.eval().to(_held["device"])
    _held["tokenizer"] = AutoTokenizer.from_pretrained(folder, local_files_only=True)


def unload() -> None:
    """Drop the weights."""
    _held.clear()


def _features(found: Any) -> Any:
    """A features call's tensor (newer transformers return an output object holding it)."""
    return getattr(found, "pooler_output", found)


def score(images: Sequence[Mapping[str, str]], context: Mapping[str, Any]) -> dict[str, float]:
    """
    Image-text similarity per view (module notes).

    :raises RuntimeError: When the model is not loaded.
    :raises ValueError: Without ``text`` or lookdev panels, or for an image it cannot read.
    """
    import torch
    from PIL import Image

    from ._common import normalized, rgb, select

    model, tokenizer = _held.get("model"), _held.get("tokenizer")
    if model is None or tokenizer is None:
        raise RuntimeError("siglip is not loaded")
    text = context.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("siglip needs the asset's description: send text")
    chosen = select(images, PASSES, "siglip", first=True)
    pixels = np.stack([normalized(rgb(image["path"]).resize((224, 224), Image.Resampling.BILINEAR), _MEAN, _STD)
                       for image in chosen])
    # SigLIP 2 was trained on lowercased text: "A Red Cube" must read as "a red cube".
    tokens = tokenizer([text.lower()], padding="max_length", max_length=_TEXT_TOKENS, truncation=True,
                       return_tensors="pt")
    with torch.inference_mode():
        seen = _features(model.get_image_features(pixel_values=torch.from_numpy(pixels).to(_held["device"])))
        said = _features(model.get_text_features(input_ids=tokens["input_ids"].to(_held["device"])))
    seen = torch.nn.functional.normalize(seen.float(), dim=-1)
    said = torch.nn.functional.normalize(said.float(), dim=-1)
    similarity = (seen @ said.T)[:, 0].cpu().numpy()
    values: dict[str, list[float]] = {}
    for image, value in zip(chosen, similarity, strict=True):
        values.setdefault(image["view"], []).append(float(value))
    return {view: float(np.mean(found)) for view, found in values.items()}
