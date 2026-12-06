# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
What the learned backends share: their weights' local folders (only for models whose licence is
confirmed and pinned in ``licences.json``), the panels they read, and decoding those panels.
Imported by backends inside ``load`` and ``score``, so torch and Pillow load with the first model.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import fetch  # beside the worker
import numpy as np
import numpy.typing as npt
from PIL import Image

__all__ = ("BACKGROUND", "LOOKDEV_PASSES", "device", "normalized", "rgb", "select", "snapshot", "square")

#: Grey the panels' transparent background is laid on, the same for every model and the bible.
BACKGROUND = (128, 128, 128)
#: Lookdev renders (``LOOKDEV``: given ones, such as Unreal's) before Blender's ``TOON`` panels.
LOOKDEV_PASSES = ("LOOKDEV", "TOON")


def snapshot(model_id: str) -> Path:
    """
    The local folder holding ``model_id``'s pinned files.

    :raises ValueError: When ``licences.json`` lacks the model, its licence is not confirmed or
        its revision is not pinned, or a file is missing (run ``fetch.py``).
    """
    entry = fetch.find(fetch.read_licences(fetch.LICENCES), model_id)
    if entry is None:
        raise ValueError(f"licences.json has no model {model_id!r}")
    why = fetch.refusal(entry)
    if why is not None:
        raise ValueError(f"the critic may not load {model_id}: {why}")
    folder = (fetch.models_dir() / "hub" / f"models--{str(entry['repo']).replace('/', '--')}" / "snapshots"
              / str(entry["revision"]))
    missing = [name for name in entry["files"] if not (folder / name).is_file()]
    if missing:
        raise ValueError(f"{model_id}'s weights are not fetched ({', '.join(missing)} missing in {folder}): run "
                         f"fetch.py {model_id}")
    return folder


def device() -> Any:
    """The torch device: the first CUDA GPU, else the CPU."""
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def select(images: Sequence[Mapping[str, str]], passes: Sequence[str], name: str, *,
           first: bool = False) -> list[Mapping[str, str]]:
    """
    The images a model reads: those of any of ``passes``, or with ``first`` only those of the
    first of ``passes`` that any image has (``LOOKDEV`` renders before ``TOON`` panels).

    :raises ValueError: When none has any of them, naming the model and the passes.
    """
    for wanted in [passes] if not first else [[name_] for name_ in passes]:
        found = [image for image in images if image["pass"] in wanted]
        if found:
            return found
    raise ValueError(f"{name} reads {' or '.join(passes)} panels; none were sent")


def rgb(path: str) -> Image.Image:
    """
    A panel as RGB, its transparent background laid on ``BACKGROUND``.

    :raises ValueError: When the file cannot be read as an image, naming it.
    """
    try:
        with Image.open(path) as opened:
            image = opened.convert("RGBA")
    except (OSError, SyntaxError) as error:  # Pillow raises SyntaxError for some broken PNGs
        raise ValueError(f"cannot read the image {path}: {error}") from None
    ground = Image.new("RGBA", image.size, (*BACKGROUND, 255))
    return Image.alpha_composite(ground, image).convert("RGB")


def square(image: Image.Image, shortest: int, crop: int, resample: Image.Resampling) -> Image.Image:
    """Resize so the shortest side is ``shortest``, then crop the centre ``crop`` square."""
    width, height = image.size
    scale = shortest / min(width, height)
    resized = image.resize((max(crop, round(width * scale)), max(crop, round(height * scale))), resample)
    left, top = (resized.width - crop) // 2, (resized.height - crop) // 2
    return resized.crop((left, top, left + crop, top + crop))


def normalized(image: Image.Image, mean: Sequence[float], std: Sequence[float]) -> npt.NDArray[np.float32]:
    """``image`` as a CHW float32 array: rescaled to 0-1, less ``mean``, over ``std``."""
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    return ((pixels - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)).transpose(2, 0, 1)
