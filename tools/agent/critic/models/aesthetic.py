# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
``aesthetic``: ImageReward v1.0 (``THUDM/ImageReward``, Apache-2.0), Brandon's choice for the
aesthetics slot (2026-12-05; PickScore_v1's weights carry no licence). A panel's value is the
normalised reward of the asset's description for its lookdev render (``models._blip``); a view's
value is the mean over its panels. Lower is worse. It reads ``LOOKDEV`` renders when the request
has any, else Blender's ``TOON`` panels, and needs ``text``. The tokenizer is
``bert-base-uncased``'s (Apache-2.0).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

__all__ = ("ALWAYS_ADVISORY", "MODEL", "PASSES", "TOKENIZER", "WORST", "load", "score", "unload")

MODEL = "THUDM/ImageReward"
TOKENIZER = "bert-base-uncased"
ALWAYS_ADVISORY = False
WORST = "min"
PASSES: tuple[str, ...] = ("LOOKDEV", "TOON")
_held: dict[str, Any] = {}


def load() -> None:
    """Read the pinned weights and tokenizer."""
    from transformers import AutoTokenizer

    from ._blip import load_reward
    from ._common import device, snapshot

    model = load_reward(snapshot(MODEL) / "ImageReward.pt")
    _held["device"] = device()
    _held["model"] = model.to(_held["device"])
    _held["tokenizer"] = AutoTokenizer.from_pretrained(str(snapshot(TOKENIZER)), local_files_only=True)


def unload() -> None:
    """Drop the weights."""
    _held.clear()


def score(images: Sequence[Mapping[str, str]], context: Mapping[str, Any]) -> dict[str, float]:
    """
    ImageReward per view (module notes).

    :raises RuntimeError: When the model is not loaded.
    :raises ValueError: Without ``text`` or lookdev panels, or for an image it cannot read.
    """
    import torch
    from PIL import Image

    from ._blip import CLIP_MEAN, CLIP_STD, PROMPT_TOKENS
    from ._common import normalized, rgb, select, square

    model, tokenizer = _held.get("model"), _held.get("tokenizer")
    if model is None or tokenizer is None:
        raise RuntimeError("aesthetic is not loaded")
    text = context.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("aesthetic needs the asset's description: send text")
    chosen = select(images, PASSES, "aesthetic", first=True)
    pixels = np.stack([normalized(square(rgb(image["path"]), 224, 224, Image.Resampling.BICUBIC), CLIP_MEAN, CLIP_STD)
                       for image in chosen])
    tokens = tokenizer([text] * len(chosen), padding="max_length", truncation=True, max_length=PROMPT_TOKENS,
                       return_tensors="pt")
    where = _held["device"]
    with torch.inference_mode():
        rewards = model(tokens["input_ids"].to(where), tokens["attention_mask"].to(where),
                        torch.from_numpy(pixels).to(where)).cpu().numpy()
    values: dict[str, list[float]] = {}
    for image, value in zip(chosen, rewards, strict=True):
        values.setdefault(image["view"], []).append(float(value))
    return {view: float(np.mean(found)) for view, found in values.items()}
