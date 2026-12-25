# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Style guides as data, and checks of assets against them: the art direction a project writes
once and every asset is measured by.

A ``Guide`` holds a palette (sRGB colours), how close a drawn colour must be to one of them to
count (``palette_tolerance``, CIE76 ΔE in Lab, D65 white) and how much of what is drawn must
count (``palette_share``), and ``ClassRules`` per asset class ("hero", "npc", "prop", ...):
budgets and proportions as ranges. ``save`` and ``load`` keep a guide as JSON;
``palette_from_images`` proposes a palette from concept art; ``check`` measures objects against
a class's rules.

A range is ``(min, max)``, either end None for no bound; a rule left None is not checked.
"""

from __future__ import annotations

import json
import os
import stat
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from . import _weights
from ._numbers import number, shown, whole
from ._result import returns
from .image import ORIGINS
from .image import read as _image_read
from .mocap import characterize
from .reference import _fill_holes  # pyright: ignore[reportPrivateUsage] (the same hole filling as match's)
from .reference import match as _reference_match
from .schema import suggest
from .snapshot import SKIP_ATTRIBUTE, VIEWS, bounds, gbuffer
from .toon import gbuffer_attributes, outline_modifier, settings_of, shade
from .uv import texel_density

__all__ = (
    "CHECKS",
    "ClassRules",
    "Guide",
    "check",
    "compare",
    "load",
    "palette_from_images",
    "save",
)

RGB = tuple[float, float, float]
Range = tuple[float | None, float | None]

#: The checks ``check`` makes, in the order it reports them.
CHECKS: tuple[str, ...] = ("triangles", "texel_density", "palette", "value_shares", "outline_width", "heads_tall",
                           "eye_height_ratio")
#: Value bands of ``value_shares``: L*/100 below the first is dark, from the second up light.
_BANDS = (0.33, 0.66)
#: Most pixels ``palette_from_images`` and ``compare`` cluster (a seeded sample of more).
_MOST_SAMPLES = 20000
#: The most colours ``palette_from_images`` gives.
_MOST_COLOURS = 64
#: How far (largest channel difference, 0-1) a concept pixel may be from the corner colour and
#: still be background.
_KEY_TOLERANCE = 0.08
#: Line work, for ``compare``: pixels ``_LINE_BELOW`` L* or more under the figure's median that
#: touch the background or a pixel at least ``_LINE_STEP`` L* lighter.
_LINE_BELOW, _LINE_STEP = 25.0, 20.0
#: Palette ΔE at which ``compare``'s palette score reaches 0.
_PALETTE_SPAN = 50.0
#: Object types with geometry to count and draw.
_GEOMETRY = frozenset({'MESH', 'CURVE', 'SURFACE', 'META', 'FONT'})
#: Landmarks ``eye_height_ratio`` reads (``agent.retopo`` templates' ``agent_landmarks``).
_EYES = (("eye_top_L", "eye_bottom_L"), ("eye_top_R", "eye_bottom_R"))
_LANDMARKS_KEY = "agent_landmarks"
#: Pixels measured at a time, so memory stays flat at any view size.
_CHUNK = 1 << 16
#: Rows of a picture worked on at once.
_BAND = 256
#: A concept figure must be at least this many pixels tall, and scaled to the model's height no
#: more than this many times the model view's size wide.
_FEWEST_ROWS, _WIDEST = 8, 4
#: A keyed concept figure may cover at most this share of the picture (more: the background is
#: not one flat colour).
_MOST_KEYED = 0.9

# --- Colour ------------------------------------------------------------------------------------

#: Linear sRGB to CIE XYZ (D65), and the D65 white.
_TO_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                    [0.2126729, 0.7151522, 0.0721750],
                    [0.0193339, 0.1191920, 0.9503041]])
_WHITE = np.array([0.95047, 1.0, 1.08883])
_DELTA = 6.0 / 29.0


def _lab(srgb: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """CIE Lab (D65) of sRGB colours in 0-1, (..., 3)."""
    c = np.clip(np.asarray(srgb, dtype=np.float64), 0.0, 1.0)
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    t = (linear @ _TO_XYZ.T) / _WHITE
    f = np.where(t > _DELTA ** 3, np.cbrt(t), t / (3.0 * _DELTA ** 2) + 4.0 / 29.0)
    return np.stack((116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])),
                    axis=-1)


def _srgb(lab: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """sRGB in 0-1 (clipped to the gamut) of Lab colours, (..., 3)."""
    fy = (lab[..., 0] + 16.0) / 116.0
    f = np.stack((fy + lab[..., 1] / 500.0, fy, fy - lab[..., 2] / 200.0), axis=-1)
    t = np.where(f > _DELTA, f ** 3, 3.0 * _DELTA ** 2 * (f - 4.0 / 29.0))
    linear = np.clip((t * _WHITE) @ np.linalg.inv(_TO_XYZ).T, 0.0, 1.0)
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1.0 / 2.4) - 0.055)


def _chunks(pixels: npt.NDArray[np.float64]) -> Iterable[npt.NDArray[np.float64]]:
    """``pixels`` (N x 3) ``_CHUNK`` rows at a time."""
    for start in range(0, len(pixels), _CHUNK):
        yield pixels[start:start + _CHUNK]


# --- Guides ------------------------------------------------------------------------------------


def _range(value: object, name: str) -> Range:
    """A ``(min, max)`` range of numbers of at least 0, either end None."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 2:
        raise ValueError(f"{name} must be a (min, max) pair, either end None for no bound, not {shown(value)}")
    low, high = (None if end is None else number(end, f"{name} {label}", low=0.0)
                 for end, label in zip(value, ("min", "max"), strict=True))
    if low is not None and high is not None and low > high:
        raise ValueError(f"{name} min {low:g} is over its max {high:g}")
    return (low, high)


def _within(value: float, bounds: Range) -> bool:
    low, high = bounds
    return (low is None or value >= low) and (high is None or value <= high)


#: ClassRules fields that are ranges.
_RANGES = ("triangles", "texel_density", "outline_width", "heads_tall", "eye_height_ratio")


@dataclass(frozen=True)
class ClassRules:
    """
    One asset class's rules. Each range is ``(min, max)`` (either end None for no bound); a
    rule left None is not checked.

    - ``triangles``: the asset's triangles, outline shells left out.
    - ``texel_density``: texture pixels per metre (each mesh's median, ``uv.texel_density``).
    - ``outline_width``: each toon mesh's ``ToonSettings.outline_width``, in metres.
    - ``value_shares``: the shares of drawn pixels that are light, mid and dark (L*/100 from
      0.66 up, from 0.33, below), each within ``value_tolerance`` (default 0.1); they add up to 1.
    - ``heads_tall``: the asset's height in head heights.
    - ``eye_height_ratio``: eye height over face height (crown to chin), from landmarks.
    """

    triangles: Range | None = None
    texel_density: Range | None = None
    outline_width: Range | None = None
    value_shares: tuple[float, float, float] | None = None
    value_tolerance: float = 0.1
    heads_tall: Range | None = None
    eye_height_ratio: Range | None = None

    def __post_init__(self) -> None:
        for name in _RANGES:
            value = cast(object, getattr(self, name))
            if value is not None:
                object.__setattr__(self, name, _range(value, name))
        shares = cast(object, self.value_shares)
        if shares is not None:
            if isinstance(shares, (str, bytes)) or not isinstance(shares, Sequence) or len(shares) != 3:
                raise ValueError(f"value_shares must be 3 shares (light, mid, dark), not {shown(shares)}")
            parts = tuple(number(v, f"value_shares[{i}]", low=0.0, high=1.0) for i, v in enumerate(shares))
            if abs(sum(parts) - 1.0) > 0.01:
                raise ValueError(f"value_shares must add up to 1, not {sum(parts):g} ({shown(shares)})")
            object.__setattr__(self, "value_shares", parts)
        object.__setattr__(self, "value_tolerance", number(self.value_tolerance, "value_tolerance", low=0.0,
                                                           high=1.0))


@dataclass(frozen=True)
class Guide:
    """
    A style guide: ``palette`` (sRGB colours, 0-1), ``palette_tolerance`` (CIE76 ΔE a drawn
    colour may be from its nearest palette colour, default 12), ``palette_share`` (the share of
    drawn pixels that must be that close, default 0.85) and ``classes`` (asset class name to
    ``ClassRules``).
    """

    name: str
    palette: tuple[RGB, ...]
    palette_tolerance: float = 12.0
    palette_share: float = 0.85
    classes: Mapping[str, ClassRules] = field(default_factory=dict[str, ClassRules])

    def __post_init__(self) -> None:
        name = cast(object, self.name)
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"name must be a guide name, not {shown(name)}")
        palette = cast(object, self.palette)
        if isinstance(palette, (str, bytes)) or not isinstance(palette, Sequence) or not palette:
            raise ValueError(f"palette must be a list of sRGB colours (3 numbers, 0-1), not {shown(palette)}")
        colours: list[RGB] = []
        for i, colour in enumerate(palette):
            if isinstance(colour, (str, bytes)) or not isinstance(colour, Sequence) or len(colour) != 3:
                raise ValueError(f"palette[{i}] must be 3 numbers (sRGB, 0-1), not {shown(colour)}")
            r, g, b = (number(c, f"palette[{i}]", low=0.0, high=1.0) for c in colour)
            colours.append((r, g, b))
        object.__setattr__(self, "palette", tuple(colours))
        object.__setattr__(self, "palette_tolerance",
                           number(self.palette_tolerance, "palette_tolerance", low=0.0, above=True))
        object.__setattr__(self, "palette_share", number(self.palette_share, "palette_share", low=0.0, high=1.0))
        classes = cast(object, self.classes)
        if not isinstance(classes, Mapping):
            raise TypeError(f"classes must map class names to ClassRules, not {type(classes).__name__}")
        for key, rules in cast(Mapping[object, object], classes).items():
            if not isinstance(key, str) or not isinstance(rules, ClassRules):
                raise TypeError(f"classes must map class names to ClassRules, not {shown(key)}: "
                                f"{type(rules).__name__}")
        object.__setattr__(self, "classes", dict(cast(Mapping[str, ClassRules], classes)))


_GUIDE_KEYS = tuple(f.name for f in fields(Guide))
_RULE_KEYS = tuple(f.name for f in fields(ClassRules))


def _unknown(keys: Iterable[str], known: Sequence[str], where: str) -> None:
    extra = sorted(set(keys) - set(known))
    if extra:
        hints = "".join(suggest(key, known) for key in extra)
        raise ValueError(f"{where}: unknown key{'s' if len(extra) > 1 else ''} "
                         f"{', '.join(map(repr, extra))}{hints}; keys: {', '.join(known)}")


def _guide_from(data: object, where: str) -> Guide:
    if not isinstance(data, dict):
        raise ValueError(f"{where} must hold a JSON object (a style guide), not {type(data).__name__}")  # noqa: TRY004 (a guide file's content: ValueError, as for every bad value load reports)
    found = cast(dict[str, Any], data)
    _unknown(found, _GUIDE_KEYS, where)
    missing = [key for key in ("name", "palette") if key not in found]
    if missing:
        raise ValueError(f"{where}: missing {', '.join(missing)}")
    classes = found.get("classes", {})
    if not isinstance(classes, dict):
        raise ValueError(f"{where}: classes must be a JSON object of class rules, not {type(classes).__name__}")  # noqa: TRY004 (a guide file's content: ValueError, as for every bad value load reports)
    rules: dict[str, ClassRules] = {}
    for name, entry in cast(dict[str, object], classes).items():
        if not isinstance(entry, dict):
            raise ValueError(f"{where}: classes[{name!r}] must be a JSON object, not {type(entry).__name__}")  # noqa: TRY004 (a guide file's content: ValueError, as for every bad value load reports)
        _unknown(cast(dict[str, Any], entry), _RULE_KEYS, f"{where}: classes[{name!r}]")
        try:
            rules[name] = ClassRules(**cast(dict[str, Any], entry))
        except (TypeError, ValueError) as ex:  # a value the rules refuse, named with the file and class
            raise ValueError(f"{where}: classes[{name!r}]: {ex}") from ex
    arguments: dict[str, Any] = {**found, "classes": rules}
    try:
        return Guide(**arguments)
    except (TypeError, ValueError) as ex:
        raise ValueError(f"{where}: {ex}") from ex


def _file(path: object, name: str = "path") -> Path:
    if not isinstance(path, (str, os.PathLike)) or not str(path).strip():
        raise ValueError(f"{name} must name a file, not {shown(path)}")
    return Path(bpy.path.abspath(str(path))).expanduser()


def load(path: str) -> Guide:
    """
    Read a style guide that ``save`` wrote (or one written by hand in the same form).

    :raises ValueError: For a path that is not a file, a file that is not JSON, unknown keys
        (named, with the keys allowed), a missing ``name`` or ``palette``, or any value
        ``Guide`` or ``ClassRules`` rejects.
    """
    file = _file(path)
    if not file.is_file():
        raise ValueError(f"path {str(path)!r} is not a file")
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as ex:
        raise ValueError(f"path {str(path)!r} is not JSON: {ex}") from ex
    return _guide_from(data, f"style guide {file.name!r}")


def save(guide: Guide, path: str) -> None:
    """
    Write ``guide`` as JSON at ``path`` (a range as a two-item list, null for an open end),
    replacing any file there (keeping its permissions; a new file gets those ``open`` would give
    it) or, through a link, the file the link names.

    :raises TypeError: If ``guide`` is not a ``Guide``.
    :raises ValueError: If ``path`` is a folder or its folder does not exist.
    """
    if not isinstance(cast(object, guide), Guide):
        raise TypeError(f"guide must be a style.Guide, not {type(guide).__name__}")
    file = _file(path)
    if file.is_dir():
        raise ValueError(f"path {str(path)!r} is a folder; give the guide's file name")
    if file.is_symlink():
        file = file.resolve()  # replace the file the link names, not the link
    if not file.parent.is_dir():
        raise ValueError(f"path {str(path)!r}: no folder {str(file.parent)!r}")
    if file.is_file():
        mode = stat.S_IMODE(file.stat().st_mode)
    else:
        mask = os.umask(0)
        _ = os.umask(mask)
        mode = 0o666 & ~mask
    data = {"name": guide.name, "palette": [list(c) for c in guide.palette],
            "palette_tolerance": guide.palette_tolerance, "palette_share": guide.palette_share,
            "classes": {name: {key: list(value) if isinstance(value, tuple) else value
                               for key, value in ((f, getattr(rules, f)) for f in _RULE_KEYS)}
                        for name, rules in guide.classes.items()}}
    handle, temporary = tempfile.mkstemp(prefix=f".{file.name}.", dir=file.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            _ = out.write(json.dumps(data, indent=2) + "\n")
        os.chmod(temporary, mode)  # mkstemp's file is the owner's alone
        os.replace(temporary, file)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


# --- Palettes from images ----------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _Picture:
    """An image as it is stored, top row first: only the pixels asked for become 64-bit RGBA."""

    stored: npt.NDArray[Any]  # H x W x 1, 3 or 4
    #: What stands for 1.0 in it.
    whole: float

    @property
    def height(self) -> int:
        return len(self.stored)

    def __getitem__(self, where: Any) -> npt.NDArray[np.float64]:
        """Rows, or pixels (``numpy.ix_`` or two index arrays), as (..., 4) RGBA in 0-1."""
        values = self.stored[where].astype(np.float64)
        if self.whole != 1.0:
            values /= self.whole
        if values.shape[-1] == 4:
            return values
        out = np.ones((*values.shape[:-1], 4))
        out[..., :3] = values
        return out

    def opaque(self) -> npt.NDArray[np.bool_]:
        """Where its alpha is 0.5 or more."""
        if self.stored.shape[2] < 4:
            return np.ones(self.stored.shape[:2], dtype=np.bool_)
        return self.stored[..., 3] >= 0.5 * self.whole


def _picture(image: object, what: str, origin: str | None) -> _Picture:
    """An image: a file, or an array in 0-1, or 0-255 for uint8."""
    if isinstance(image, (str, os.PathLike)):
        return _Picture(_image_read(str(image), origin="TOP"), 1.0)
    if not isinstance(image, np.ndarray):
        raise TypeError(f"{what} must be an image file or a numpy array, not {type(image).__name__}")
    if origin not in ORIGINS:
        raise ValueError(f"origin must be 'TOP' or 'BOTTOM' for an array image ({what}), not {origin!r}")
    values = cast(npt.NDArray[Any], image)
    if values.dtype != np.uint8 and values.dtype != np.uint16 and values.dtype.kind != "f":
        raise TypeError(f"{what} must hold floats (0-1) or uint8/uint16, not {values.dtype}")
    if values.ndim == 2:
        values = values[:, :, None]
    elif values.ndim == 3 and values.shape[2] not in (3, 4):
        raise ValueError(f"{what} must be H x W, H x W x 3 or H x W x 4, not shape {values.shape}")
    if values.ndim != 3 or values.shape[0] < 1 or values.shape[1] < 1:
        raise ValueError(f"{what} must be H x W, H x W x 3 or H x W x 4, not shape {values.shape}")
    # The least and the largest are NaN when any value is.
    if values.dtype.kind == "f" and not (np.isfinite(values.min()) and np.isfinite(values.max())):
        raise ValueError(f"{what} holds NaN or infinite values; give colours in 0-1")
    return _Picture(values if origin == "TOP" else values[::-1],
                    {np.dtype(np.uint8): 255.0, np.dtype(np.uint16): 65535.0}.get(values.dtype, 1.0))


def _kmeans(points: npt.NDArray[np.float64], k: int, rng: np.random.Generator
            ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """k-means++ seeds, then Lloyd's iterations until no point changes cluster."""
    centres = [points[int(rng.integers(len(points)))]]
    nearest = ((points - centres[0]) ** 2).sum(axis=1)
    while len(centres) < k:
        pick = int(rng.choice(len(points), p=nearest / nearest.sum()))
        centres.append(points[pick])
        nearest = np.minimum(nearest, ((points - points[pick]) ** 2).sum(axis=1))
    middle = np.array(centres)
    labels = np.full(len(points), -1, dtype=np.int64)
    for _ in range(100):
        new = ((points[:, None, :] - middle[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
        if np.array_equal(new, labels):
            break
        labels = new
        for j in range(len(middle)):
            members = points[labels == j]
            if len(members):
                middle[j] = members.mean(axis=0)
    return middle, labels


def palette_from_images(images: Sequence[str | npt.NDArray[Any]], k: int = 8, *, origin: str | None = None,
                        seed: int = 0) -> list[RGB]:
    """
    The ``k`` colours that best sum up the opaque pixels (alpha at least 0.5) of ``images``:
    k-means++ in CIE Lab, sorted by the share of pixels each stands for, largest first. Fewer
    when the images have fewer distinct colours. Over 20 000 pixels, a sample seeded by
    ``seed`` is clustered.

    :param images: Image files (read as stored, no colour conversion), or arrays: H x W (grey),
        H x W x 3 or H x W x 4, floats in 0-1 or uint8 / uint16 values.
    :param origin: ``"TOP"`` or ``"BOTTOM"``, the first row of an array (the module's
        convention); needed when any image is an array.
    :return: sRGB colours, 0-1.
    :raises TypeError: If ``images`` is not a list, or holds something else than files and arrays.
    :raises ValueError: For an empty list, a ``k`` under 1 or over 64, a missing ``origin``, NaN or
        infinite values in an array, a file that is
        not an image, or no opaque pixel.
    """
    if isinstance(images, (str, bytes)) or not isinstance(cast(object, images), Sequence):
        raise TypeError(f"images must be a list of image files or arrays, not {type(images).__name__}")
    if not images:
        raise ValueError("images is empty")
    count = whole(k, "k", low=1, high=_MOST_COLOURS)
    rng = np.random.default_rng(whole(seed, "seed", low=0))
    # Which pixels a sample takes depends on how many there are in all; none is converted before that is known.
    pictures = [_picture(image, f"images[{i}]", origin) for i, image in enumerate(images)]
    masks = [picture.opaque() for picture in pictures]
    totals = [int(np.count_nonzero(mask)) for mask in masks]
    total = sum(totals)
    if not total:
        raise ValueError("images have no opaque pixel (alpha 0.5 or more)")
    chosen = np.sort(rng.choice(total, _MOST_SAMPLES, replace=False)) if total > _MOST_SAMPLES else np.arange(total)
    colours: list[npt.NDArray[np.float64]] = []
    first = 0
    for picture, mask, many in zip(pictures, masks, totals, strict=True):
        mine = chosen[np.searchsorted(chosen, first):np.searchsorted(chosen, first + many)] - first
        for start in range(0, picture.height, _BAND):
            rows, columns = np.nonzero(mask[start:start + _BAND])
            here = mine[np.searchsorted(mine, 0):np.searchsorted(mine, len(rows))]
            colours.append(picture[start + rows[here], columns[here]][:, :3])
            mine = mine[len(here):] - len(rows)
        first += many
    centres, _shares = _palette(np.concatenate(colours), count, rng)
    return [(float(c[0]), float(c[1]), float(c[2])) for c in _srgb(centres)]


def _palette(srgb: npt.NDArray[np.float64], k: int, rng: np.random.Generator
             ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Up to ``k`` Lab colours summing up the sRGB pixels (k-means++), largest share first, and
    their shares."""
    if len(srgb) > _MOST_SAMPLES:
        srgb = srgb[np.sort(rng.choice(len(srgb), _MOST_SAMPLES, replace=False))]
    points = _lab(srgb)
    count = min(k, len(np.unique(np.round(points, 3), axis=0)))
    centres, labels = _kmeans(points, count, rng)
    shares = np.bincount(labels, minlength=len(centres)) / len(points)
    kept = shares > 0.0  # a cluster Lloyd's iterations emptied stands for no pixel: not a colour
    centres, shares = centres[kept], shares[kept]
    order = np.argsort(-shares, kind="stable")
    return centres[order], shares[order]


# --- Checks ------------------------------------------------------------------------------------


def _objects(objects: object) -> list[bpy.types.Object]:
    if isinstance(objects, (str, bpy.types.Object)):
        items: list[object] = [objects]
    elif isinstance(objects, Iterable):
        items = list(objects)
    else:
        raise TypeError(f"objects must be objects or their names, not {type(objects).__name__}")
    if not items:
        raise ValueError("objects is empty: give the asset's objects")
    found: list[bpy.types.Object] = []
    for item in items:
        if isinstance(item, bpy.types.Object):
            obj = item
        elif isinstance(item, str):
            named = bpy.data.objects.get(item)
            if named is None:
                raise ValueError(f"objects: no object named {item!r}{suggest(item, bpy.data.objects.keys())}")
            obj = named
        else:
            raise TypeError(f"objects must hold objects or their names, not {type(item).__name__}")
        if obj.mode == 'EDIT':
            raise ValueError(f"objects: {obj.name!r} is in Edit mode, whose changes live in a separate copy; "
                             "switch to Object mode")
        if obj not in found:
            found.append(obj)
    return found


def _views(views: object) -> list[str]:
    if isinstance(views, (str, bytes)) or not isinstance(views, Sequence) or not views:
        raise ValueError(f"views must be a non-empty list of view names, not {shown(views)}")
    names: list[str] = []
    for view in views:
        if not isinstance(view, str) or view not in VIEWS:
            raise ValueError(f"views: unknown view {view!r}{suggest(str(view), VIEWS)}; "
                             f"views: {', '.join(VIEWS)}")
        if view in names:
            raise ValueError(f"views repeat {view!r}")
        names.append(view)
    return names


def _result(name: str, passed: bool | None, value: object, expected: object, detail: str) -> dict[str, Any]:
    return {"name": name, "passed": passed, "value": value, "expected": expected, "detail": detail}


def _expected(bounds: Range | None) -> list[float | None] | None:
    return None if bounds is None else list(bounds)


def _triangles(obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph) -> int | None:
    """The evaluated object's triangles, those touching ``snapshot.SKIP_ATTRIBUTE`` points (an
    outline shell) left out; None for an object without geometry."""
    if obj.type not in _GEOMETRY:
        return None
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    if mesh is None:
        return None
    try:
        mesh.calc_loop_triangles()
        corners = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", corners)
        skip = mesh.attributes.get(SKIP_ATTRIBUTE)
        if skip is None or skip.domain != 'POINT' or skip.data_type != 'BOOLEAN':
            return len(mesh.loop_triangles)
        skipped = np.zeros(len(mesh.vertices), dtype=np.bool_)
        skip.data.foreach_get("value", skipped)
        return int((~skipped[corners.reshape(-1, 3)].any(axis=1)).sum())
    finally:
        evaluated.to_mesh_clear()


def _side(image: bpy.types.Image) -> int:
    """The side of the square with an image's area, in pixels (0 without pixels): a ``w x h``
    image puts ``sqrt(w h)`` pixels along a metre of a surface it covers at its UVs' scale."""
    size = np.zeros(2, dtype=np.int32)
    image.size.foreach_get(size)
    return round(float(np.sqrt(float(size[0]) * float(size[1]))))


def _texture_size(obj: bpy.types.Object) -> int | None:
    """The toon base colour image's size, else the largest image the object's materials use."""
    settings = settings_of(obj)
    if settings is not None and isinstance(settings.base_color, str):
        image = bpy.data.images.get(settings.base_color)
        if image is not None and _side(image) > 0:
            return _side(image)
    sizes = [_side(node.image) for slot in obj.material_slots
             if slot.material is not None and slot.material.node_tree is not None
             for node in slot.material.node_tree.nodes
             if isinstance(node, bpy.types.ShaderNodeTexImage) and node.image is not None]
    sizes = [s for s in sizes if s > 0]
    return max(sizes) if sizes else None


def _check_texel(meshes: Sequence[bpy.types.Object], rule: Range | None) -> dict[str, Any]:
    medians: dict[str, float] = {}
    for obj in meshes:
        size = _texture_size(obj)
        if size is None or not cast(bpy.types.Mesh, obj.data).uv_layers:
            continue
        settings = settings_of(obj)
        median = texel_density(obj, size, settings.uv_map if settings is not None else None)["median"]
        if median is not None:
            medians[obj.name] = round(float(median), 2)
    if not medians:
        return _result("texel_density", None, None, _expected(rule), "no mesh has both a UV map and a texture")
    outside = [name for name, value in medians.items() if rule is not None and not _within(value, rule)]
    passed = None if rule is None else not outside
    detail = (f"median px/m per mesh at its texture's size; outside the range: {', '.join(outside)}" if outside
              else "median px/m per mesh at its texture's size")
    return _result("texel_density", passed, medians, _expected(rule), detail)


def _surface(drawn: Sequence[bpy.types.Object], views: Sequence[str], size: int) -> npt.NDArray[np.float64]:
    """sRGB (0-1) of every drawn pixel of the TOON views, shaded without outlines."""
    if not drawn:
        return np.empty((0, 3))
    colours: list[npt.NDArray[np.float64]] = []
    for view in views:
        buffer = gbuffer(drawn, view, size=size, attributes=gbuffer_attributes(drawn))
        shaded = shade(buffer, outlines=False)
        colours.append(shaded[buffer.object >= 0][:, :3].astype(np.float64) / 255.0)
    return np.concatenate(colours)


def _check_palette(pixels: npt.NDArray[np.float64], guide: Guide, views: Sequence[str]) -> dict[str, Any]:
    if not len(pixels):
        return _result("palette", None, None, guide.palette_share, "nothing is drawn")
    palette = _lab(np.array(guide.palette))
    limit = guide.palette_tolerance ** 2
    within = 0
    for chunk in _chunks(pixels):
        lab = _lab(chunk)
        within += int((((lab[:, None, :] - palette[None, :, :]) ** 2).sum(axis=2).min(axis=1) <= limit).sum())
    share = within / len(pixels)
    return _result("palette", share >= guide.palette_share, round(share, 4), guide.palette_share,
                   f"share of {len(pixels)} drawn pixels ({', '.join(views)}; TOON, outlines left out) within "
                   f"ΔE {guide.palette_tolerance:g} of the {len(guide.palette)}-colour palette")


def _value_shares(srgb: npt.NDArray[np.float64]) -> list[float]:
    """The light, mid and dark shares of sRGB pixels (L*/100 from 0.66, from 0.33, below)."""
    light = mid = 0
    for chunk in _chunks(srgb):
        lightness = _lab(chunk)[:, 0] / 100.0
        light += int((lightness >= _BANDS[1]).sum())
        mid += int(((lightness >= _BANDS[0]) & (lightness < _BANDS[1])).sum())
    count = len(srgb)
    return [light / count, mid / count, (count - light - mid) / count]


def _check_values(pixels: npt.NDArray[np.float64], rules: ClassRules) -> dict[str, Any]:
    expected = None if rules.value_shares is None else list(rules.value_shares)
    if not len(pixels):
        return _result("value_shares", None, None, expected, "nothing is drawn")
    shares = _value_shares(pixels)
    passed = None if rules.value_shares is None else all(
        abs(got - want) <= rules.value_tolerance for got, want in zip(shares, rules.value_shares, strict=True))
    return _result("value_shares", passed, [round(s, 4) for s in shares], expected,
                   f"light, mid and dark shares of drawn pixels (L*/100 from {_BANDS[1]}, from {_BANDS[0]}, below), "
                   f"each within {rules.value_tolerance:g}")


def _check_outlines(meshes: Sequence[bpy.types.Object], rule: Range | None) -> dict[str, Any]:
    widths = {obj.name: settings.outline_width for obj in meshes
              if (settings := settings_of(obj)) is not None}
    if not widths:
        return _result("outline_width", None, None, _expected(rule), "no mesh is set up for toon (agent.toon.setup)")
    outside = [name for name, value in widths.items() if rule is not None and not _within(value, rule)]
    passed = None if rule is None else not outside
    detail = f"metres per toon mesh; outside the range: {', '.join(outside)}" if outside else "metres per toon mesh"
    return _result("outline_width", passed, widths, _expected(rule), detail)


def _armature(objs: Sequence[bpy.types.Object]) -> bpy.types.Object | None:
    """An armature among the objects, else one a mesh is parented to or deformed by."""
    for obj in objs:
        if obj.type == 'ARMATURE':
            return obj
    for obj in objs:
        if obj.parent is not None and obj.parent.type == 'ARMATURE':
            return obj.parent
        for modifier in obj.modifiers:
            if isinstance(modifier, bpy.types.ArmatureModifier) and modifier.object is not None:
                return modifier.object
    return None


def _world(obj: bpy.types.Object, indices: npt.NDArray[np.int64] | None = None) -> npt.NDArray[np.float64]:
    """World positions of the mesh's vertices (all, or ``indices``)."""
    mesh = cast(bpy.types.Mesh, obj.data)
    local = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", local)
    points = local.reshape(-1, 3) if indices is None else local.reshape(-1, 3)[indices]
    matrix = np.array(obj.matrix_world, dtype=np.float64)
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def _shown(obj: bpy.types.Object, indices: npt.NDArray[np.int64]) -> tuple[npt.NDArray[np.float64], bool]:
    """
    World positions of the mesh's vertices ``indices`` as the object is shown (shape keys,
    armature and other deforming modifiers; its toon outline set aside), and True; as stored,
    and False, when a modifier changes its points (the shown mesh no longer has them one for one).
    """
    outline = outline_modifier(obj)
    paused = outline is not None and outline.show_viewport
    if outline is not None and paused:
        outline.show_viewport = False
    try:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            count = len(cast(bpy.types.Mesh, obj.data).vertices)
            if mesh is None or len(mesh.vertices) != count:
                return _world(obj, indices), False
            local = np.empty(count * 3, dtype=np.float64)
            mesh.vertices.foreach_get("co", local)
        finally:
            evaluated.to_mesh_clear()
        matrix = np.array(evaluated.matrix_world, dtype=np.float64)
    finally:
        if outline is not None and paused:
            outline.show_viewport = True
    return local.reshape(-1, 3)[indices] @ matrix[:3, :3].T + matrix[:3, 3], True


def _head_bottom(objs: Sequence[bpy.types.Object], meshes: Sequence[bpy.types.Object]) -> tuple[float | None, str]:
    """Where the head starts (world z): the ``face`` vertex group's lowest point (the chin), else
    the head bone's head (where most rigs put the neck joint, not the chin)."""
    lows: list[float] = []
    at_rest = False
    for obj in meshes:
        group = obj.vertex_groups.get("face")
        if group is None:
            continue
        mesh = cast(bpy.types.Mesh, obj.data)
        members = np.flatnonzero(_weights.of_group(mesh, group.index) >= 0.5)
        if len(members):
            points, posed = _shown(obj, members)
            lows.append(float(points[:, 2].min()))
            at_rest = at_rest or not posed
    if lows:
        return min(lows), ("head from the 'face' vertex group's lowest point (the chin)" +
                           (", at rest: a modifier changes the mesh's points" if at_rest else ""))
    armature = _armature(objs)
    note = ""
    if armature is not None:
        try:
            bone = characterize(armature).bone("head")
        except ValueError as ex:
            bone, note = None, f" ({armature.name!r} has no head bone: {ex})"
        if bone is not None and armature.pose is not None:
            head = np.array(armature.matrix_world @ armature.pose.bones[bone].head, dtype=np.float64)
            return float(head[2]), (f"head from the root of bone {bone!r} of {armature.name!r}, where most rigs put "
                                    "the neck joint rather than the chin (a 'face' vertex group measures from the "
                                    "chin)")
    return None, f"no 'face' vertex group and no head bone{note}"


def _check_heads(objs: Sequence[bpy.types.Object], meshes: Sequence[bpy.types.Object],
                 rule: Range | None) -> dict[str, Any]:
    if not meshes:
        return _result("heads_tall", None, None, _expected(rule), "no mesh to measure")
    low, high = bounds(meshes)
    bottom, detail = _head_bottom(objs, meshes)
    if bottom is None:
        return _result("heads_tall", None, None, _expected(rule), detail)
    head = high[2] - bottom
    if head <= 0.0:
        return _result("heads_tall", None, None, _expected(rule), f"{detail}: at or over the top of the meshes")
    value = (high[2] - low[2]) / head
    passed = None if rule is None else _within(value, rule)
    return _result("heads_tall", passed, round(value, 3), _expected(rule),
                   f"height {high[2] - low[2]:.3f} m over head height {head:.3f} m; {detail}")


def _check_eyes(meshes: Sequence[bpy.types.Object], rule: Range | None) -> dict[str, Any]:
    for obj in meshes:
        raw = obj.get(_LANDMARKS_KEY)
        if raw is None:
            continue
        try:
            marks = {str(k): int(v) for k, v in cast(Mapping[str, Any], raw).items()}
        except (AttributeError, TypeError, ValueError) as ex:
            raise ValueError(f"{obj.name!r}: {_LANDMARKS_KEY} must map landmark names to vertex indices, not "
                             f"{shown(raw)}") from ex
        sides = [pair for pair in _EYES if all(name in marks for name in pair)]
        count = len(cast(bpy.types.Mesh, obj.data).vertices)
        if not sides or "crown" not in marks or "chin" not in marks or \
                any(not 0 <= index < count for index in marks.values()):
            continue
        names = [name for pair in sides for name in pair] + ["crown", "chin"]
        points = dict(zip(names, _world(obj, np.array([marks[n] for n in names], dtype=np.int64)), strict=True))
        face = float(np.linalg.norm(points["crown"] - points["chin"]))
        if face <= 0.0:
            continue
        eyes = [float(np.linalg.norm(points[top] - points[bottom])) for top, bottom in sides]
        value = sum(eyes) / len(eyes) / face
        passed = None if rule is None else _within(value, rule)
        return _result("eye_height_ratio", passed, round(value, 4), _expected(rule),
                       f"eye height (top to bottom lid, mean of {len(eyes)}) over crown to chin, landmarks of "
                       f"{obj.name!r}")
    return _result("eye_height_ratio", None, None, _expected(rule), f"no mesh has eye, crown and chin landmarks "
                   f"({_LANDMARKS_KEY})")


@returns("passed", "checks", "unmeasured", nested={"checks": ("name", "passed", "value", "expected", "detail")})
def check(objects: Iterable[bpy.types.Object | str], guide: Guide, asset_class: str, *,
          views: Sequence[str] = ("front", "right"), size: int = 256) -> dict[str, Any]:
    """
    Measure an asset against ``guide``'s rules for ``asset_class``. Nothing in the scene changes.

    Each check reports ``passed`` (None when its rule is not set or there is nothing to measure),
    ``value``, ``expected`` (the rule) and ``detail``:

    - ``triangles``: the evaluated triangles, outline shells left out, against the range: as the
      viewport evaluates them (subdivision at its viewport levels, instances not made real), which
      can differ from what an export writes.
    - ``texel_density``: each mesh's median px/m (``uv.texel_density``, on the toon UV map when
      it names one) at the side of the square with its toon base colour image's area (a
      2048 x 1024 image counts as 1448), else its largest material image's; meshes without a UV
      map or image are left out.
    - ``palette``: the share of drawn pixels in ``views`` (the TOON view, ``toon.shade`` without
      outlines, ``size`` pixels square) within ``palette_tolerance`` of a palette colour; it
      passes at ``palette_share`` or more. Checked whatever the class.
    - ``value_shares``: the light, mid and dark shares of the same pixels.
    - ``outline_width``: each toon mesh's outline width.
    - ``heads_tall``: the meshes' height over the head's: from the top of the meshes down to
      the ``face`` vertex group's lowest point (the chin, as posed), else to the head bone's head (from
      ``characterize``, when there is an armature among the objects or parenting or deforming
      them), which most rigs put at the neck joint rather than the chin.
    - ``eye_height_ratio``: from the first mesh with ``agent_landmarks`` (eye tops and bottoms,
      crown and chin), at their stored (rest) positions: a pose or shape key that closes the eyes
      does not change it.

    :param objects: The asset's objects or their names (an armature among them is used for the
        head bone; objects without geometry draw nothing).
    :param views: ``snapshot.VIEWS`` names.
    :param size: Pixels of each view, 32 to 4096.
    :return: ``{"passed", "checks", "unmeasured"}``: ``passed`` is True only when every check
        whose rule is set (the palette's always is) was measured and passed; ``unmeasured`` names
        the checks whose rule is set but which had nothing to measure (no head bone or ``face``
        group, no landmarks, no UV map and texture, no toon mesh, nothing drawn), which fail the
        asset too: a guide's rule is not met by an asset it could not look at.
    :raises TypeError: If ``guide`` is not a ``Guide``, ``objects`` is not a list of objects or
        names, or ``size`` is not a whole number.
    :raises ValueError: For a class the guide does not have, no objects or an unknown name, an
        object in Edit mode, an unknown view, or a mesh whose ``agent_landmarks`` is not a table
        of vertex indices.
    """
    if not isinstance(cast(object, guide), Guide):
        raise TypeError(f"guide must be a style.Guide (style.load reads one), not {type(guide).__name__}")
    if not isinstance(cast(object, asset_class), str) or asset_class not in guide.classes:
        raise ValueError(f"asset_class {asset_class!r} is not in guide {guide.name!r}"
                         f"{suggest(str(asset_class), list(guide.classes))}; classes: "
                         f"{', '.join(guide.classes) or 'none'}")
    rules = guide.classes[asset_class]
    names = _views(views)
    pixels_size = whole(size, "size", low=32, high=4096)
    objs = _objects(objects)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    counts = {obj: _triangles(obj, depsgraph) for obj in objs}
    drawn = [obj for obj, count in counts.items() if count]
    meshes = [obj for obj in drawn if obj.type == 'MESH']
    total = sum(count or 0 for count in counts.values())
    pixels = _surface(drawn, names, pixels_size)
    results = [
        _result("triangles", None if rules.triangles is None else _within(total, rules.triangles), total,
                _expected(rules.triangles), f"evaluated triangles of {len(drawn)} objects, outline shells left out"),
        _check_texel(meshes, rules.texel_density),
        _check_palette(pixels, guide, names),
        _check_values(pixels, rules),
        _check_outlines(meshes, rules.outline_width),
        _check_heads(objs, meshes, rules.heads_tall),
        _check_eyes(meshes, rules.eye_height_ratio),
    ]
    assert tuple(r["name"] for r in results) == CHECKS
    unmeasured = [r["name"] for r in results if r["expected"] is not None and r["passed"] is None]
    return {"passed": not unmeasured and not any(r["passed"] is False for r in results), "checks": results,
            "unmeasured": unmeasured}


# --- Comparing with concept art ----------------------------------------------------------------


def _view(view: object) -> str:
    if not isinstance(view, str) or view not in VIEWS:
        raise ValueError(f"view must be one of {', '.join(VIEWS)}, not {view!r}{suggest(str(view), VIEWS)}")
    return view


def _cut(picture: _Picture) -> npt.NDArray[np.bool_]:
    """The figure: the opaque pixels on a mostly clear border, else the pixels that are not the
    corners' colour, with the background they enclose (white clothing on a white page)."""
    border = np.concatenate([picture[side][:, 3] for side in (0, -1, np.s_[:, 0], np.s_[:, -1])])
    if float(np.median(border)) < 0.5:
        figure = picture.opaque()
    else:
        corners = picture[[0, 0, -1, -1], [0, -1, 0, -1]][:, :3]
        key = np.median(corners, axis=0)
        figure = picture.opaque()
        for start in range(0, picture.height, _BAND):
            band = np.s_[start:start + _BAND]
            figure[band] &= np.abs(picture[band][..., :3] - key).max(axis=2) > _KEY_TOLERANCE
        if figure.any():
            figure = _fill_holes(figure)
            if figure.mean() > _MOST_KEYED:
                raise ValueError(f"concept: keying out the corners' colour leaves {figure.mean():.0%} of the picture as "
                                 "figure, so its background is not one flat colour; give the concept an alpha channel "
                                 "or a flat background")
    if not figure.any():
        raise ValueError("concept has no figure: every pixel is clear or the corners' colour")
    return figure


def _fit(picture: _Picture | npt.NDArray[np.float64], figure: npt.NDArray[np.bool_], rows: int, widest: int, what: str
         ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """The figure's bounding box of ``picture`` and ``figure``, scaled (nearest pixel, aspect kept)
    to ``rows`` rows: line work keeps its share of the figure as it is resampled. A figure under
    ``_FEWEST_ROWS`` pixels tall, or one that would come out more than ``widest`` pixels wide,
    is refused (ValueError naming ``what``)."""
    found_rows, found_columns = np.nonzero(figure)
    top, bottom = int(found_rows.min()), int(found_rows.max()) + 1
    left, right = int(found_columns.min()), int(found_columns.max()) + 1
    height, width = bottom - top, right - left
    columns = max(1, round(width * rows / height))
    if height < _FEWEST_ROWS or columns > widest:
        raise ValueError(f"{what}: the figure is {width} x {height} pixels, which is under {_FEWEST_ROWS} rows tall "
                         f"or, scaled to {rows} rows, {columns} wide (at most {widest}); compare needs a figure seen "
                         "the way the view sees it")
    pick_rows = top + np.minimum((np.arange(rows) + 0.5) * height / rows, height - 1).astype(np.int64)
    pick_columns = left + np.minimum((np.arange(columns) + 0.5) * width / columns, width - 1).astype(np.int64)
    return picture[np.ix_(pick_rows, pick_columns)], figure[np.ix_(pick_rows, pick_columns)]


def _line_share(picture: npt.NDArray[np.float64], figure: npt.NDArray[np.bool_]) -> float:
    """The share of figure pixels that are line work: ``_LINE_BELOW`` L* under the figure's median
    or darker, and touching the background or a figure pixel ``_LINE_STEP`` L* lighter (8
    neighbours)."""
    lightness = _lab(picture[..., :3])[..., 0]
    height, width = figure.shape
    padded_light = np.pad(lightness, 1, mode="edge")
    padded_figure = np.pad(figure, 1, constant_values=False)
    edge = np.zeros_like(figure)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == dc == 0:
                continue
            other = padded_figure[1 + dr:height + 1 + dr, 1 + dc:width + 1 + dc]
            other_light = padded_light[1 + dr:height + 1 + dr, 1 + dc:width + 1 + dc]
            edge |= ~other | (other_light >= lightness + _LINE_STEP)
    dark = lightness <= float(np.median(lightness[figure])) - _LINE_BELOW
    lines = figure & dark & edge
    return float(lines.sum()) / float(figure.sum())


def _palette_distance(a: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
                      b: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]) -> float:
    """The share-weighted mean ΔE from each palette's colours to the other's nearest, both ways."""
    (colours_a, shares_a), (colours_b, shares_b) = a, b
    distance = np.sqrt(((colours_a[:, None, :] - colours_b[None, :, :]) ** 2).sum(axis=2))
    return 0.5 * (float(shares_a @ distance.min(axis=1)) + float(shares_b @ distance.min(axis=0)))


def _rounded(colours: npt.NDArray[np.float64]) -> list[list[float]]:
    return [[round(float(v), 4) for v in colour] for colour in _srgb(colours)]


@returns("palette", "values", "proportions", "line_weight", "overall", "detail",
         nested={"detail": ("model_palette", "concept_palette", "palette_delta_e", "model_values", "concept_values",
                            "band_width_error", "iou", "mirrored", "model_line_share", "concept_line_share")})
def compare(objects: Iterable[bpy.types.Object | str], concept: str | npt.NDArray[Any], *, view: str = "front",
            origin: str | None = None, size: int = 512, light: Sequence[float] | None = None) -> dict[str, Any]:
    """
    How close the objects' TOON view (``toon.shade``, outlines drawn) comes to a concept
    drawing of the same view, by four scores from 0 (unlike) to 1 (alike), and ``overall``,
    their mean. Nothing in the scene changes.

    The concept's figure is cut by its alpha when its border is mostly clear, else by keying
    out its corners' colour (with the background the figure encloses counted as figure, so white
    clothing on a white page stays in); both figures are cropped to their bounds, and the
    concept's scaled to the model's height (nearest pixel), so line widths compare.

    - ``palette``: 1 - (the share-weighted mean ΔE from each figure's 8-colour palette, as
      ``palette_from_images`` finds it, to the other's nearest colour, both ways) / 50.
    - ``values``: 1 - half the summed difference of the light, mid and dark shares (``check``'s
      bands).
    - ``proportions``: 1 - ``reference.match``'s band width error over 16 bands (the silhouettes
      scaled to one height and centred).
    - ``line_weight``: 1 - |model's line share - concept's| / the larger, where the line share is
      the share of figure pixels at least 25 L* darker than the figure's median that touch the
      background or a pixel 20 L* lighter (1 when neither has lines).

    :param concept: An image file (read as stored), or an array (H x W, x 3 or x 4; floats in
        0-1, uint8 or uint16) in ``origin`` row order.
    :param view: The ``snapshot.VIEWS`` name the concept shows.
    :param size: Pixels of the model's view, 32 to 4096.
    :param light: Toward the light, as ``toon.shade`` takes it (default: the toon sun).
    :return: ``{"palette", "values", "proportions", "line_weight", "overall", "detail"}``; the
        detail holds both palettes (sRGB), ``palette_delta_e``, both value shares, the
        ``band_width_error``, ``iou`` and ``mirrored`` of ``reference.match``, and both line
        shares.
    :raises TypeError: If ``concept`` is not a file or an array, ``objects`` is not a list of
        objects or names, or ``size`` is not a whole number.
    :raises ValueError: For an unknown view, a missing ``origin`` for an array, a concept with
        no figure, one whose keyed figure is most of the picture (a background that is not flat),
        under 8 pixels tall or over 4 times ``size`` wide at the model's height, an object in Edit
        mode, or objects that draw nothing in ``view`` or a figure under 8 pixels tall there.
    """
    name = _view(view)
    pixels = whole(size, "size", low=32, high=4096)
    picture = _picture(concept, "concept", origin)
    figure = _cut(picture)
    objs = _objects(objects)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    drawn = [obj for obj in objs if _triangles(obj, depsgraph)]
    if not drawn:
        raise ValueError(f"objects draw nothing: {', '.join(obj.name for obj in objs)} have no triangles")
    buffer = gbuffer(drawn, name, size=pixels, attributes=gbuffer_attributes(drawn))
    model = (shade(buffer, light=light)[::-1].astype(np.float64) / 255.0)
    covered = np.ascontiguousarray((buffer.object >= 0)[::-1])
    model_rows = np.nonzero(covered)[0]
    if not len(model_rows):
        raise ValueError(f"objects draw nothing in the {name!r} view: {', '.join(obj.name for obj in drawn)} "
                         "cover no pixel (seen edge-on?)")
    rows = int(model_rows.max() - model_rows.min()) + 1
    model, covered = _fit(model, covered, rows, rows * pixels, "objects")
    picture, figure = _fit(picture, figure, covered.shape[0], _WIDEST * pixels, "concept")

    model_palette = _palette(model[covered][:, :3], 8, np.random.default_rng(0))
    concept_palette = _palette(picture[figure][:, :3], 8, np.random.default_rng(0))
    delta = _palette_distance(model_palette, concept_palette)
    model_values, concept_values = _value_shares(model[covered][:, :3]), _value_shares(picture[figure][:, :3])
    with tempfile.TemporaryDirectory(prefix="agent_style_") as folder:
        matched = _reference_match(drawn, {name: np.ascontiguousarray(figure)}, views=(name,), size=pixels, bands=16,
                                   origin="TOP", filepath=os.path.join(folder, "overlay.png"))
    shape = cast(dict[str, Any], matched["views"][name])
    model_lines, concept_lines = _line_share(model, covered), _line_share(picture, figure)
    most = max(model_lines, concept_lines)
    scores = {
        "palette": max(0.0, 1.0 - delta / _PALETTE_SPAN),
        "values": 1.0 - 0.5 * sum(abs(a - b) for a, b in zip(model_values, concept_values, strict=True)),
        "proportions": min(1.0, max(0.0, 1.0 - float(shape["band_width_error"]))),
        "line_weight": 1.0 if most == 0.0 else 1.0 - abs(model_lines - concept_lines) / most,
    }
    rounded = {key: round(value, 4) for key, value in scores.items()}
    return {**rounded, "overall": round(sum(scores.values()) / len(scores), 4), "detail": {
        "model_palette": _rounded(model_palette[0]), "concept_palette": _rounded(concept_palette[0]),
        "palette_delta_e": round(delta, 3), "model_values": [round(v, 4) for v in model_values],
        "concept_values": [round(v, 4) for v in concept_values], "band_width_error": shape["band_width_error"],
        "iou": shape["iou"], "mirrored": shape["mirrored"], "model_line_share": round(model_lines, 5),
        "concept_line_share": round(concept_lines, 5)}}
