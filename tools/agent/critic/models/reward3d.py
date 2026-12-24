# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
``reward3d``: Reward3D's multi-view scorer (``yejunliang23/Reward3D``, ``Reward3D_Scorer.pt``),
one score for how well four turntable views together show the asset's description. Higher is
better. It is an internal offline gate: always advisory.

A port of the scorer's inference path in DreamReward (``Reward3D/Reward3D.py``, class
``Reward3D_``; https://github.com/liuff19/DreamReward, MIT, Copyright (c) 2024 Fangfu-0830),
itself adapted from ImageReward: each view's BLIP [CLS] feature (``models._blip``) goes through
the reward MLP up to its 128-wide layer, the four are concatenated front, right, back, left
(azimuths 0, 90, 180 and 270 at 10 degrees up, ``VIEWS``), and three linear layers give the
reward, normalised with ImageReward's mean and std. Each view's prompt is the description with
DreamReward's view suffix (``SUFFIXES``), padded to 100 tokens; images are resized and cropped to
224 px and normalised with CLIP's statistics. It reads Blender's TOON panels, and needs ``text``.
The tokenizer is ``bert-base-uncased``'s (Apache-2.0).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

__all__ = ("ALWAYS_ADVISORY", "KEY", "MODEL", "PASSES", "SUFFIXES", "TOKENIZER", "VIEWS", "WORST", "load", "score",
           "unload")

MODEL = "yejunliang23/Reward3D"
TOKENIZER = "bert-base-uncased"
ALWAYS_ADVISORY = True
WORST = "min"
PASSES: tuple[str, ...] = ("TOON",)
#: The views it reads, in the order the scorer concatenates them.
VIEWS: tuple[str, ...] = ("az0el10", "az90el10", "az180el10", "az270el10")
#: Each view's prompt suffix, as DreamReward's view-dependent prompts word them.
SUFFIXES: dict[str, str] = {"az0el10": "front view", "az90el10": "side view", "az180el10": "back view",
                            "az270el10": "side view"}
#: The one key of its result: the score is the asset's, not a view's.
KEY = "turntable"
_PROMPT_TOKENS = 100  # DreamReward's guidance pads Reward3D's prompts to 100 tokens
_held: dict[str, Any] = {}


def load() -> None:
    """Read the pinned weights and tokenizer."""
    from torch import nn
    from transformers import AutoTokenizer

    from ._blip import load_reward
    from ._common import device, snapshot

    scorer = nn.Sequential()  # fc1, fc2, fc3 with no activation between them; its dropouts are off in eval
    scorer.add_module("fc1", nn.Linear(512, 256))
    scorer.add_module("fc2", nn.Linear(256, 64))
    scorer.add_module("fc3", nn.Linear(64, 1))
    model = load_reward(snapshot(MODEL) / "Reward3D_Scorer.pt", extra=scorer, extra_prefix="Scorer.")
    _held["device"] = device()
    _held["model"] = model.to(_held["device"])
    _held["scorer"] = scorer.eval().to(_held["device"])
    _held["tokenizer"] = AutoTokenizer.from_pretrained(str(snapshot(TOKENIZER)), local_files_only=True)


def unload() -> None:
    """Drop the weights."""
    _held.clear()


def score(images: Sequence[Mapping[str, str]], context: Mapping[str, Any]) -> dict[str, float]:
    """
    The asset's Reward3D score, under ``KEY`` (module notes).

    :raises RuntimeError: When the model is not loaded.
    :raises ValueError: Without ``text``, without a TOON panel of each of ``VIEWS``, or for an
        image it cannot read.
    """
    import torch
    from PIL import Image

    from ._blip import CLIP_MEAN, CLIP_STD, REWARD_MEAN, REWARD_STD
    from ._common import normalized, rgb, select, square

    model, scorer, tokenizer = _held.get("model"), _held.get("scorer"), _held.get("tokenizer")
    if model is None or scorer is None or tokenizer is None:
        raise RuntimeError("reward3d is not loaded")
    text = context.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("reward3d needs the asset's description: send text")
    by_view: dict[str, str] = {}
    for image in select(images, PASSES, "reward3d"):
        _ = by_view.setdefault(image["view"], image["path"])
    missing = [view for view in VIEWS if view not in by_view]
    if missing:
        raise ValueError(f"reward3d reads TOON panels of {', '.join(VIEWS)}; missing {', '.join(missing)}")
    pixels = np.stack([normalized(square(rgb(by_view[view]), 224, 224, Image.Resampling.BICUBIC), CLIP_MEAN, CLIP_STD)
                       for view in VIEWS])
    tokens = tokenizer([f"{text}, {SUFFIXES[view]}" for view in VIEWS], padding="max_length", truncation=True,
                       max_length=_PROMPT_TOKENS, return_tensors="pt")
    where = _held["device"]
    with torch.inference_mode():
        features = model.features(tokens["input_ids"].to(where), tokens["attention_mask"].to(where),
                                  torch.from_numpy(pixels).to(where))
        views = model.mlp[:3](features)  # the reward MLP up to its 128-wide layer, a row per view
        reward = scorer(views.reshape(1, -1))[0, 0]
    return {KEY: float((reward.item() - REWARD_MEAN) / REWARD_STD)}
