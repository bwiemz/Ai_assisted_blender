# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
``taste``: the taste critic (Gate 4), the probe ``taste.py train`` fitted to the label store's
verdicts. An asset's value is the probe's P(Accept), from 0 to 1, under ``KEY`` (one value for
the asset, not per view). Lower is worse. Advisory until the ``calibration`` table has a row for
it.

An asset's features (:func:`panel_features`) are the mean DINOv2 CLS embedding of its CLAY panels
followed by the mean SigLIP 2 image embedding of its look: Blender's ``TOON`` panels, which every
recorded sheet holds and the critic is trained on, else ``LOOKDEV`` renders; a missing half is
zeros. The probe and the ranker are
read from the newest ``labels_dir()/taste/<date>.pt`` (:func:`latest`), whose encoder revisions
must be the pinned ones.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt

__all__ = ("ALWAYS_ADVISORY", "DIMS", "FORMAT", "KEY", "PASSES", "WORST", "Taste", "encoders", "latest", "load",
           "panel_features", "read", "revisions", "score", "unload")

ALWAYS_ADVISORY = False
WORST = "min"
PASSES: tuple[str, ...] = ("CLAY", "LOOKDEV", "TOON")
#: The asset's one value.
KEY = "asset"
#: Each encoder's embedding width: DINOv2-base's CLS, SigLIP 2 base's image embedding.
DIMS = {"dino": 768, "siglip": 768}
#: The saved file's layout version.
FORMAT = 1
_held: dict[str, Any] = {}


@dataclass(frozen=True)
class Taste:
    """A trained taste critic: the probe, the ranker (None when there were too few pairs) and their scores."""

    path: Path
    mean: npt.NDArray[np.float64]
    std: npt.NDArray[np.float64]
    weight: npt.NDArray[np.float64]
    bias: float
    ranker: dict[str, npt.NDArray[np.float64]] | None
    auc: float | None
    pair_accuracy: float | None
    revisions: dict[str, str]

    def _scaled(self, features: npt.ArrayLike) -> npt.NDArray[np.float64]:
        rows = np.atleast_2d(np.asarray(features, dtype=np.float64))
        if rows.shape[1] != self.mean.shape[0]:
            raise ValueError(f"features must have {self.mean.shape[0]} columns, not {rows.shape[1]}")
        return (rows - self.mean) / self.std

    def p_accept(self, features: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """The probe's P(Accept) for each row of ``features``."""
        return 1.0 / (1.0 + np.exp(-(self._scaled(features) @ self.weight + self.bias)))

    def rank(self, features: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """
        The ranker's Bradley-Terry strength for each row: the higher of two wins more often.

        :raises ValueError: When this critic has no ranker.
        """
        if self.ranker is None:
            raise ValueError(f"{self.path.name} has no ranker: it was trained with too few pairs")
        hidden = np.maximum(self._scaled(features) @ self.ranker["w1"].T + self.ranker["b1"], 0.0)
        return hidden @ self.ranker["w2"] + float(self.ranker["b2"][0])


def _array(held: Mapping[str, Any], key: str) -> npt.NDArray[np.float64]:
    return np.asarray(held[key].numpy(), dtype=np.float64)


def read(path: Path) -> Taste:
    """
    The taste critic saved at ``path``.

    :raises ValueError: For a file that is not a taste critic of this ``FORMAT``.
    """
    import torch

    try:
        held = cast(dict[str, Any], torch.load(path, map_location="cpu", weights_only=True))
    except (OSError, RuntimeError, EOFError) as error:
        raise ValueError(f"cannot read the taste critic {path}: {error}") from None
    if not isinstance(held, dict) or held.get("format") != FORMAT:  # pyright: ignore[reportUnnecessaryIsInstance] (any pickle)
        raise ValueError(f"{path} is not a taste critic of format {FORMAT}")
    ranker = held.get("ranker")
    return Taste(path=path, mean=_array(held, "mean"), std=_array(held, "std"), weight=_array(held, "weight"),
                 bias=float(held["bias"]),
                 ranker=None if ranker is None else {key: _array(ranker, key) for key in ("w1", "b1", "w2", "b2")},
                 auc=held.get("auc"), pair_accuracy=held.get("pair_accuracy"),
                 revisions=dict(cast(Mapping[str, str], held.get("revisions") or {})))


def latest() -> Path:
    """
    The newest trained taste critic: ``labels_dir()/taste/<date>.pt``.

    :raises ValueError: When none was trained.
    """
    from agent_labels import labels_dir

    found = sorted((labels_dir() / "taste").glob("*.pt"))
    if not found:
        raise ValueError("no taste critic is trained: run taste.py train (it needs labelled assets with panels)")
    return found[-1]


def revisions() -> dict[str, str]:
    """The pinned revisions of the encoders the features come from."""
    from . import dino, gold, siglip

    return {"dino": gold.pinned(dino.MODEL), "siglip": gold.pinned(siglip.MODEL)}


def encoders() -> dict[str, Any]:
    """Both encoders' weights, held apart from the ``dino`` and ``siglip`` models' own."""
    from . import dino, siglip

    return {"dino": dino.open_model(), "siglip": siglip.open_model()}


def panel_features(panels: Sequence[Mapping[str, str]], held: Mapping[str, Any]) -> npt.NDArray[np.float32]:
    """
    An asset's features from its panels (module notes), with the ``encoders()`` in ``held``.

    :raises ValueError: Without CLAY, LOOKDEV or TOON panels, or for an image it cannot read.
    """
    from . import dino, siglip

    clay = [panel["path"] for panel in panels if panel["pass"] == "CLAY"]
    looks = [panel["path"] for panel in panels if panel["pass"] == "TOON"] or \
        [panel["path"] for panel in panels if panel["pass"] == "LOOKDEV"]  # as trained: TOON first
    if not clay and not looks:
        raise ValueError("taste reads CLAY and TOON or LOOKDEV panels; none were sent")
    shape = np.zeros(DIMS["dino"], np.float32) if not clay else dino.embed(clay, held["dino"]).mean(axis=0)
    look = np.zeros(DIMS["siglip"], np.float32) if not looks else siglip.embed_images(looks, held["siglip"]).mean(axis=0)
    return np.concatenate([shape, look]).astype(np.float32)


def load() -> None:
    """Read the newest taste critic and both encoders' pinned weights."""
    critic = read(latest())
    pinned = revisions()
    if critic.revisions != pinned:
        raise ValueError(f"{critic.path.name} was trained on other encoder revisions ({critic.revisions}, now "
                         f"{pinned}): run taste.py train again")
    _held["encoders"] = encoders()
    _held["critic"] = critic


def unload() -> None:
    """Drop the weights."""
    _held.clear()


def score(images: Sequence[Mapping[str, str]], context: Mapping[str, Any]) -> dict[str, float]:
    """
    The probe's P(Accept) for the asset, under ``KEY`` (module notes).

    :raises RuntimeError: When the model is not loaded.
    :raises ValueError: Without CLAY, LOOKDEV or TOON panels, or for an image it cannot read.
    """
    _ = context  # the interface's: taste reads only the panels
    critic, held = _held.get("critic"), _held.get("encoders")
    if not isinstance(critic, Taste) or held is None:
        raise RuntimeError("taste is not loaded")
    return {KEY: float(critic.p_accept(panel_features(images, held))[0])}
