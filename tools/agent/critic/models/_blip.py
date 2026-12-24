# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
BLIP's image-grounded text encoder and ImageReward's reward head, for ``aesthetic`` (and
Reward3D, which shares the backbone), built on transformers' ``BlipVisionModel`` and
``BlipTextModel`` with the checkpoint's keys renamed. Imported by backends in ``load`` only.

The architecture and constants follow ImageReward v1.0's inference path
(https://github.com/THUDM/ImageReward, Apache-2.0; read, not copied), itself built on BLIP
(https://github.com/salesforce/BLIP, BSD-3-Clause): a ViT-L/16 at 224 px (LayerNorm eps 1e-6), a
12-layer BERT with cross-attention to the image (vocabulary 30524, eps 1e-12), prompts padded to
35 tokens, the [CLS] feature through an MLP 768-1024-128-64-16-1, and the reward normalised with
ImageReward's mean and std. Images are resized (shortest side 224, bicubic), centre-cropped and
normalised with CLIP's statistics.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, cast, override

import torch
from torch import nn
from transformers import (
    BlipTextConfig,
    BlipTextModel,
    BlipVisionConfig,
    BlipVisionModel,
)

__all__ = ("CLIP_MEAN", "CLIP_STD", "PROMPT_TOKENS", "REWARD_MEAN", "REWARD_STD", "Reward", "load_reward",
           "vision_key")

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
PROMPT_TOKENS = 35
REWARD_MEAN = 0.16717362830052426
REWARD_STD = 1.0333394966054072
_VISION: dict[str, Any] = {"hidden_size": 1024, "intermediate_size": 4096, "num_hidden_layers": 24,
                           "num_attention_heads": 16, "image_size": 224, "patch_size": 16, "layer_norm_eps": 1e-6}
_TEXT: dict[str, Any] = {"vocab_size": 30524, "hidden_size": 768, "encoder_hidden_size": 1024,
                         "intermediate_size": 3072, "num_hidden_layers": 12, "num_attention_heads": 12,
                         "max_position_embeddings": 512, "layer_norm_eps": 1e-12}
_VISION_NAMES = (
    (re.compile(r"^cls_token$"), "embeddings.class_embedding"),
    (re.compile(r"^pos_embed$"), "embeddings.position_embedding"),
    (re.compile(r"^patch_embed\.proj\.(\w+)$"), r"embeddings.patch_embedding.\1"),
    (re.compile(r"^blocks\.(\d+)\.norm1\.(\w+)$"), r"encoder.layers.\1.layer_norm1.\2"),
    (re.compile(r"^blocks\.(\d+)\.norm2\.(\w+)$"), r"encoder.layers.\1.layer_norm2.\2"),
    (re.compile(r"^blocks\.(\d+)\.attn\.qkv\.(\w+)$"), r"encoder.layers.\1.self_attn.qkv.\2"),
    (re.compile(r"^blocks\.(\d+)\.attn\.proj\.(\w+)$"), r"encoder.layers.\1.self_attn.projection.\2"),
    (re.compile(r"^blocks\.(\d+)\.mlp\.(fc[12])\.(\w+)$"), r"encoder.layers.\1.mlp.\2.\3"),
    (re.compile(r"^norm\.(\w+)$"), r"post_layernorm.\1"),
)


def vision_key(key: str) -> str:
    """
    A BLIP ViT parameter's name in transformers' ``BlipVisionModel``.

    :raises ValueError: For a name the ViT does not have.
    """
    for pattern, name in _VISION_NAMES:
        if pattern.match(key):
            return pattern.sub(name, key)
    raise ValueError(f"not a BLIP ViT parameter: {key}")


def _head() -> nn.Sequential:
    """ImageReward's MLP, its dropouts as identities so the layer indices match the checkpoint."""
    return nn.Sequential(nn.Linear(768, 1024), nn.Identity(), nn.Linear(1024, 128), nn.Identity(),
                         nn.Linear(128, 64), nn.Identity(), nn.Linear(64, 16), nn.Linear(16, 1))


class Reward(nn.Module):
    """ImageReward: a prompt's reward for an image (the module notes' path), normalised."""

    def __init__(self) -> None:
        super().__init__()
        self.visual_encoder: BlipVisionModel = BlipVisionModel(BlipVisionConfig(**_VISION))
        self.text_encoder: BlipTextModel = BlipTextModel(BlipTextConfig(**_TEXT), add_pooling_layer=False)
        self.mlp: nn.Sequential = _head()

    def features(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, pixels: torch.Tensor) -> torch.Tensor:
        """The [CLS] feature of each prompt read against its image (a row each)."""
        image: torch.Tensor = self.visual_encoder(pixel_values=pixels).last_hidden_state
        found: Any = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask,
                                       encoder_hidden_states=image,
                                       encoder_attention_mask=torch.ones(image.shape[:-1], dtype=torch.long,
                                                                         device=image.device))
        return found.last_hidden_state[:, 0, :].float()

    @override
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, pixels: torch.Tensor) -> torch.Tensor:
        """The normalised reward of each (prompt, image) row."""
        return ((self.mlp(self.features(input_ids, attention_mask, pixels)) - REWARD_MEAN) / REWARD_STD)[:, 0]


def load_reward(checkpoint: Path, extra: nn.Module | None = None, extra_prefix: str = "") -> Reward:
    """
    ``Reward`` with ``checkpoint``'s weights (``torch.load`` with ``weights_only``: tensors only).
    Every parameter is filled and every checkpoint tensor used, except BLIP's unused projections
    and position-id buffer; ``extra`` takes the tensors under ``extra_prefix`` (Reward3D's scorer).

    :raises ValueError: When a tensor is missing or left over, naming the first few.
    """
    state: dict[str, torch.Tensor] = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = Reward()
    vision: dict[str, torch.Tensor] = {}
    text: dict[str, torch.Tensor] = {}
    mlp: dict[str, torch.Tensor] = {}
    rest: dict[str, torch.Tensor] = {}
    left: list[str] = []
    for key, value in state.items():
        if key.startswith("blip.visual_encoder."):
            vision[vision_key(key.removeprefix("blip.visual_encoder."))] = value
        elif key.startswith("blip.text_encoder."):
            if key != "blip.text_encoder.embeddings.position_ids":
                text[key.removeprefix("blip.text_encoder.")] = value
        elif key.startswith("mlp.layers."):
            mlp[key.removeprefix("mlp.layers.")] = value
        elif extra_prefix and key.startswith(extra_prefix):
            rest[key.removeprefix(extra_prefix)] = value
        elif not key.startswith(("blip.text_proj.", "blip.vision_proj.")):
            left.append(key)
    if left:
        raise ValueError(f"{checkpoint.name} has tensors this model does not use: {', '.join(left[:5])}")
    for part, held in ((model.visual_encoder, vision), (model.text_encoder, text), (model.mlp, mlp),
                       *(((extra, rest),) if extra is not None else ())):
        missing, unexpected = cast(tuple[list[str], list[str]], part.load_state_dict(held, strict=False))
        if missing or unexpected:
            raise ValueError(f"{checkpoint.name} does not fit: missing {missing[:5]}, unexpected {unexpected[:5]}")
    return model.eval()
