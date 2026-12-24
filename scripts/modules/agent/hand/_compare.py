# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""A picture to work from, laid over a view (``agent.hand.look``'s ``reference``), and where the two outlines part."""

from __future__ import annotations

__all__ = ("HOWS", "Reference", "gaps", "laid", "over", "reference_arg")

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from .. import image
from .._numbers import number, shown
from ..reference import _foreground  # pyright: ignore[reportPrivateUsage]
from ..schema import suggest
from ._picture import Picture, disc, lay_over, outline_of

Floats = npt.NDArray[np.float64]
Bools = npt.NDArray[np.bool_]

HOWS = ("OVER", "OUTLINE", "BESIDE")
FITS = ("FRAME", "SUBJECT")


@dataclass(frozen=True)
class Reference:
    """What to lay over a view, and how."""

    path: str
    how: str = "OVER"
    fit: str = "FRAME"
    opacity: float = 0.45
    #: The part of the picture to use: left, top, right, bottom, in its own pixels.
    crop: tuple[float, float, float, float] | None = None


def reference_arg(value: object) -> Reference | None:
    """``look``'s ``reference``: a path, or {"path", "how", "fit", "opacity", "crop"}."""
    if value is None:
        return None
    given: dict[str, Any] = {"path": value} if isinstance(value, (str, Path)) else dict(cast("Mapping[str, Any]", value)) \
        if isinstance(value, Mapping) else {}
    if "path" not in given:
        raise TypeError(f"reference must be a picture's path, or {{'path': ..., 'how': ...}}, not {shown(value)}")
    for key in given:
        if key not in {"path", "how", "fit", "opacity", "crop"}:
            raise ValueError(f"reference has no {key!r}{suggest(key, ('path', 'how', 'fit', 'opacity', 'crop'))}")
    how, fit = str(given.get("how", "OVER")).upper(), str(given.get("fit", "FRAME")).upper()
    if how not in HOWS:
        raise ValueError(f"reference: how must be one of {', '.join(HOWS)}, not {shown(given['how'])}")
    if fit not in FITS:
        raise ValueError(f"reference: fit must be FRAME (all of the picture fills the view) or SUBJECT (what it shows is brought "
                         f"over what is modelled), not {shown(given['fit'])}")
    crop = given.get("crop")
    if crop is not None:
        if not isinstance(crop, (list, tuple)) or len(crop) != 4:
            raise TypeError(f"reference: crop must be [left, top, right, bottom], not {shown(crop)}")
        crop = tuple(number(v, "reference: crop", low=0.0) for v in crop)
        if crop[2] - crop[0] < 2 or crop[3] - crop[1] < 2:
            raise ValueError("reference: crop is empty")
    path = str(given["path"])
    if not Path(path).is_file():
        raise ValueError(f"reference: there is no file {path!r}")
    return Reference(path, how, fit, number(given.get("opacity", 0.45), "reference: opacity", low=0.0, high=1.0), cast(Any, crop))


def _sampled(source: Picture, box: tuple[float, float, float, float], width: int, height: int) -> Picture:
    """A picture's box (in its pixels; what is beyond it see-through) as a picture of a size, evened out when shrunk."""
    left, top, right, bottom = box
    step = max((right - left) / width, (bottom - top) / height)
    fine = min(max(int(np.ceil(step)), 1), 6)
    x = left + (np.arange(width * fine) + 0.5) * (right - left) / (width * fine)
    y = top + (np.arange(height * fine) + 0.5) * (bottom - top) / (height * fine)
    tall, wide = source.shape[:2]
    c, r = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    out = source[np.clip(r, 0, tall - 1)[:, None], np.clip(c, 0, wide - 1)[None]].copy()
    out[(r < 0) | (r >= tall)] = 0.0
    out[:, (c < 0) | (c >= wide)] = 0.0
    if fine == 1:
        return out
    cover = out[..., 3:4]
    blocks = np.concatenate([out[..., :3] * cover, cover], axis=2).reshape(height, fine, width, fine, 4).mean(axis=(1, 3))
    blocks[..., :3] /= np.maximum(blocks[..., 3:4], 1e-6)
    return blocks.astype(np.float32)


def _box_of(mask: Bools) -> tuple[int, int, int, int] | None:
    rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    return None if not len(rows) else (int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1)


def laid(reference: Reference, shown_: Bools, width: int, height: int) -> tuple[Picture, Bools]:
    """The reference as it lies over a view of a size, and what it shows there. ``shown_``: what the view shows."""
    source = image.read(reference.path, origin="TOP")
    if reference.crop is not None:
        left, top, right, bottom = (int(v) for v in reference.crop)
        source = source[top:bottom, left:right]
        if not source.size:
            raise ValueError("reference: crop is outside the picture")
    tall, wide = source.shape[:2]
    mask = _foreground(source, "AUTO", 0.08)
    subject, model = _box_of(mask), _box_of(shown_)
    if reference.fit == "SUBJECT" and subject is not None and model is not None:
        # As tall, and standing at the same middle and foot.
        scale = (subject[3] - subject[1]) / (model[3] - model[1])
        left = 0.5 * (subject[0] + subject[2]) - 0.5 * (model[0] + model[2]) * scale
        top = subject[3] - model[3] * scale
    else:
        scale = max(wide / width, tall / height)
        left, top = 0.5 * (wide - width * scale), 0.5 * (tall - height * scale)
    box = (left, top, left + width * scale, top + height * scale)
    picture = _sampled(source, box, width, height)
    covered = np.zeros((*mask.shape, 4), dtype=np.float32)
    covered[..., 3] = mask
    return picture, _sampled(covered, box, width, height)[..., 3] > 0.5


def over(top: Picture, reference: Reference, picture: Picture, mask: Bools) -> Picture:
    """The view with the reference drawn as asked."""
    if reference.how == "BESIDE":
        flat = np.empty_like(picture)
        flat[..., :3] = picture[..., 3:4] * picture[..., :3] + (1.0 - picture[..., 3:4]) * 0.25
        flat[..., 3] = 1.0
        return np.concatenate([top, flat], axis=1)
    out = lay_over(top, picture, reference.opacity) if reference.how == "OVER" else top
    border = outline_of(mask)
    if len(border):
        disc(out, border, 2.0, (1.0, 0.25, 0.65), 0.9)
    return out


def gaps(model: Bools, wanted: Bools, most: int = 8) -> dict[str, Any] | None:
    """Where the outline shown (``at``) is furthest from the one wanted (``to``), and how well the two shapes agree."""
    if not model.any() or not wanted.any():
        return None
    have, want = outline_of(model) + 0.5, outline_of(wanted) + 0.5
    edge = np.array(model.shape[::-1])
    # Where the picture ends is no outline.
    want = want[((want > 2.0) & (want < edge - 2.0)).all(axis=1)]
    have = have[((have > 2.0) & (have < edge - 2.0)).all(axis=1)]
    if not len(want) or not len(have):
        return None
    want = want[:: max(1, len(want) // 1500)]
    distance, nearest = np.empty(len(want)), np.empty(len(want), dtype=np.int64)
    for part in np.array_split(np.arange(len(want)), max(1, len(want) * len(have) // 4_000_000)):
        away = np.linalg.norm(want[part][:, None] - have[None], axis=2)
        nearest[part] = away.argmin(axis=1)
        distance[part] = away[np.arange(len(part)), nearest[part]]
    found: list[dict[str, Any]] = []
    left = distance.copy()
    apart = 0.07 * max(model.shape)
    while len(found) < most:
        k = int(left.argmax())
        if left[k] < 3.0:
            break
        found.append({"at": [round(float(v)) for v in have[nearest[k]]], "to": [round(float(v)) for v in want[k]],
                      "px": round(float(distance[k]), 1)})
        left[np.linalg.norm(want - want[k], axis=1) < apart] = 0.0
    shared, either = int((model & wanted).sum()), int((model | wanted).sum())
    return {"overlap": round(shared / either, 3), "mean_px": round(float(distance.mean()), 1), "largest": found}
