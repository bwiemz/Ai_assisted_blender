# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Channel packing (ORM and the like), normal-map convention conversion, and engine texture sets
written from baked maps (``bake_channels`` output) to PNG files.
"""

from __future__ import annotations

import re
import tempfile
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import _agent
import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import finite, shown
from .._result import returns
from ..schema import suggest
from ._png import staged_writes, write_png, write_rows
from .bake import bake_channels
from .layers import CHANNELS, LayerStack

__all__ = ("PRESETS", "TEXTURE_SETS", "convert_normal", "export_texture_set", "pack")

Pixels = npt.NDArray[np.float32]
Stage = Callable[[Path], Path]

PRESETS: dict[str, dict[str, str]] = {
    "ORM": {"R": "ao", "G": "roughness", "B": "metallic"},
    "RMA": {"R": "roughness", "G": "metallic", "B": "ao"},
    "ANIME_LIGHTMAP": {"R": "specular_mask", "G": "shadow_threshold", "B": "metallic", "A": "ramp_id"},
}
"""Packing layouts: output component (R, G, B, A) to source name."""

TEXTURE_SETS: dict[str, tuple[str, ...]] = {
    "UE_STANDARD": ("BC", "N", "ORM"),
    "UE_ANIME": ("BC", "N", "ORM", "ILM", "SDF"),
}
"""Engine texture sets and the maps they write (``T_<name>_<map>.png``)."""

_UDIM = "<UDIM>"
_COMPONENTS = "RGBA"
_ROWS = 256  # how many rows of a file are taken from Blender at once


# ---------------------------------------------------------------------------------------------
# Reading


@dataclass(frozen=True, eq=False)
class _Components:
    """Some components of a picture as they are stored (bytes, or floats), bottom row first."""

    stored: npt.NDArray[Any]  # H x W x as many as were asked for
    #: Where in ``stored`` each of the picture's components (0 to 3) is.
    where: dict[int, int]

    @property
    def shape(self) -> tuple[int, int]:
        return self.stored.shape[0], self.stored.shape[1]

    def rows(self, first: int, last: int, component: int) -> Pixels:
        """Rows ``first`` to ``last`` of a component, 0 to 1."""
        values = self.stored[first:last, :, self.where[component]]
        if values.dtype == np.uint8:  # as Image.pixels has it: each byte times the float nearest 1 / 255
            return np.multiply(values, np.float32(1.0 / 255.0), dtype=np.float32)
        return values

    def resized(self, height: int, width: int, resample: str) -> _Components:
        if self.shape == (height, width):
            return self
        whole = np.stack([self.rows(0, self.shape[0], c) for c in self.where], axis=2)
        return _Components(_resize(whole, height, width, resample), {c: k for k, c in enumerate(self.where)})


@contextmanager
def _opened(path: Path) -> Generator[tuple[bpy.types.Image, int, int]]:
    """An image file, its values as they are stored (no colour transform), and its height and width."""
    if not path.is_file():
        raise ValueError(f"no image file at {str(path)!r}")
    try:
        image = bpy.data.images.load(str(path), check_existing=False)
    except RuntimeError as ex:
        raise ValueError(f"cannot read image {str(path)!r}: {ex}") from ex
    try:
        settings = image.colorspace_settings
        assert settings is not None
        settings.name = 'Non-Color'  # pyright: ignore[reportAttributeAccessIssue]
        size = np.zeros(2, dtype=np.int32)  # foreach_get wants the C int
        image.size.foreach_get(size)
        width, height = int(size[0]), int(size[1])
        if width < 1 or height < 1:
            raise ValueError(f"cannot read image {str(path)!r}")
        yield image, height, width
    finally:
        bpy.data.images.remove(image)


def _load(path: Path, components: Collection[int]) -> tuple[_Components, int]:
    """The ``components`` (0 to 3 for R, G, B, A) of an image file, and its bit depth (16 for float buffers, else 8)."""
    wanted = sorted(set(components))
    with _opened(path) as (image, height, width):
        out: npt.NDArray[Any] | None = None
        for start in range(0, height, _ROWS):  # only what is asked for is kept
            rows = min(_ROWS, height - start)
            data, channels, is_float = _agent.image_read(image, 0, start, width, rows)
            band = np.frombuffer(data, dtype=np.float32 if is_float else np.uint8).reshape(rows, width, channels)
            if out is None:
                out = np.empty((height, width, len(wanted)), dtype=band.dtype)
            for k, component in enumerate(wanted):
                if component == 3 and channels in (1, 3):
                    out[start:start + rows, :, k] = 1.0 if is_float else 255
                else:
                    # Grey stands for R, G and B; with two channels the second is alpha.
                    out[start:start + rows, :, k] = band[:, :, component if channels > 2 else int(component == 3)]
        assert out is not None
        return _Components(out, {component: k for k, component in enumerate(wanted)}), 16 if image.is_float else 8


def _array(value: npt.ArrayLike, what: str) -> Pixels:
    """An array source (H x W, or H x W x 1 to 4: grey, grey + alpha, RGB, RGBA) as H x W x 4."""
    array = np.asarray(value, dtype=np.float32)
    if array.ndim == 2:
        array = array[:, :, None]
    if array.ndim != 3 or not 1 <= array.shape[2] <= 4 or array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError(f"{what} must be H x W or H x W x 1..4, not shape {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{what} must be finite")
    channels = array.shape[2]
    grey = array[..., :1]
    if channels <= 2:
        rgb = np.repeat(grey, 3, axis=2)
        alpha = array[..., 1:2] if channels == 2 else np.ones_like(grey)
    else:
        rgb = array[..., :3]
        alpha = array[..., 3:4] if channels == 4 else np.ones_like(grey)
    return np.concatenate((rgb, alpha), axis=2)


def _resize(pixels: Pixels, height: int, width: int, resample: str = "LINEAR") -> Pixels:
    """Bilinear (``LINEAR``) or nearest-texel (``NEAREST``) resampling between texel centres,
    edges clamped."""
    h, w = pixels.shape[:2]
    if (h, w) == (height, width):
        return pixels
    if resample == "NEAREST":
        rows = np.minimum(((np.arange(height) + 0.5) * h / height).astype(np.int64), h - 1)
        columns = np.minimum(((np.arange(width) + 0.5) * w / width).astype(np.int64), w - 1)
        return pixels[rows][:, columns]

    def axis(count: int, source: int) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], Pixels]:
        position = np.clip((np.arange(count) + 0.5) * source / count - 0.5, 0.0, source - 1)
        low = np.floor(position).astype(np.int64)
        return low, np.minimum(low + 1, source - 1), (position - low).astype(np.float32)

    y0, y1, fy = axis(height, h)
    x0, x1, fx = axis(width, w)
    rows = pixels[y0] * (1.0 - fy)[:, None, None] + pixels[y1] * fy[:, None, None]
    return (rows[:, x0] * (1.0 - fx)[None, :, None] + rows[:, x1] * fx[None, :, None]).astype(np.float32)


# ---------------------------------------------------------------------------------------------
# UDIM tiles


def _png_path(filepath: str, what: str) -> Path:
    path = Path(bpy.path.abspath(filepath))
    if path.suffix.lower() != ".png":
        raise ValueError(f"{what} must be a .png path, not {filepath!r}")
    if _UDIM in str(path.parent):
        raise ValueError(f"{what}: {_UDIM} may only be in the file name, not {filepath!r}")
    return path


def _tile_path(path: Path, tile: int | None) -> Path:
    return path if tile is None else path.with_name(path.name.replace(_UDIM, str(tile)))


def _tiles(sources: Mapping[str, Path], out: Path, what: str) -> list[int | None]:
    """The UDIM tiles to write: those any ``<UDIM>`` source has (reading one a source lacks fails)."""
    patterns = {key: path for key, path in sources.items() if _UDIM in path.name}
    if (_UDIM in out.name) != bool(patterns):
        raise ValueError(f"{what}: the output path and the image sources must both have {_UDIM} in their "
                         "file names, or neither")
    if not patterns:
        return [None]
    tiles: set[int] = set()
    for path in patterns.values():
        regex = re.compile(re.escape(path.name).replace(re.escape(_UDIM), r"(1\d{3})") + r"\Z")
        names = [f.name for f in path.parent.iterdir()] if path.parent.is_dir() else []
        tiles |= {int(m.group(1)) for name in names if (m := regex.match(name)) and int(m.group(1)) >= 1001}
    if not tiles:
        raise ValueError(f"{what}: no UDIM tiles match {', '.join(str(p) for p in patterns.values())}")
    return [*sorted(tiles)]


# ---------------------------------------------------------------------------------------------
# Packing


def _layout(layout: str | Mapping[str, str], sources: Mapping[str, object]) -> dict[str, tuple[str, int | None]]:
    """Output component to (source name, component index or None for the source's first)."""
    if isinstance(layout, str):
        if layout not in PRESETS:
            raise ValueError(f"unknown layout {layout!r}{suggest(layout, PRESETS)}; presets: {', '.join(PRESETS)}")
        layout = PRESETS[layout]
    if not layout or any(key not in tuple(_COMPONENTS) for key in layout):
        raise ValueError(f"a layout maps some of R, G, B, A to sources, not {dict(layout)}")
    resolved: dict[str, tuple[str, int | None]] = {}
    for key in _COMPONENTS:
        if key not in layout:
            continue
        value = str(layout[key])
        name, dot, component = (value, "", "") if value in sources else value.rpartition(".")
        if not dot:
            name = value
        if name not in sources:
            raise ValueError(f"layout {key}: no source {name!r}{suggest(name, sources)}; sources: {', '.join(sources)}")
        if dot and (len(component) != 1 or component not in _COMPONENTS):
            raise ValueError(f"layout {key}: {layout[key]!r} must be a source name, or one with .R, .G, .B or .A")
        resolved[key] = (name, _COMPONENTS.index(component) if dot else None)
    return resolved


def _size(size: int | tuple[int, int] | None) -> tuple[int, int] | None:
    """(height, width) from ``size`` (a side, or (width, height))."""
    if size is None:
        return None
    sides: tuple[object, ...] = (
        (size, size) if isinstance(size, int)
        else tuple(size) if isinstance(size, tuple | list)  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        else ())
    if len(sides) != 2 or not all(isinstance(s, int) and not isinstance(s, bool) and 1 <= s <= 8192 for s in sides):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"size must be a side or (width, height) from 1 to 8192, not {size!r}")
    return sides[1], sides[0]


def pack(
    sources: Mapping[str, str | npt.ArrayLike | float],
    layout: str | Mapping[str, str],
    filepath: str,
    *,
    size: int | tuple[int, int] | None = None,
    bit_depth: int = 8,
    invert: Collection[str] = (),
    resample: str = "LINEAR",
) -> str:
    """
    Pack sources into the components of one PNG.

    :param sources: Name to an image file path (its stored values, no colour transform), an
        array (H x W, or H x W x 1 to 4; 0 to 1; bottom row first, as Blender stores images) or a
        constant. A path with ``<UDIM>`` in its file name stands for each UDIM tile found.
    :param layout: A preset from ``PRESETS``, or output component (``R``, ``G``, ``B``, ``A``) to
        a source name: its first component, or one picked with ``name.R``, ``name.G`` and so on.
        Missing R, G or B are 0; the file has alpha only if the layout has ``A``.
    :param filepath: The .png to write; with ``<UDIM>`` in its name exactly when a source has.
    :param size: Resample every source to this side, or (width, height). Without it, the image
        sources must share one size.
    :param bit_depth: 8 or 16 bits per component.
    :param invert: Output components to write as 1 - the value (e.g. ``{"G"}`` for gloss).
    :param resample: ``LINEAR`` or ``NEAREST`` (for IDs and masks, whose values must not blend),
        when ``size`` differs from a source's.
    :return: The path written (with ``<UDIM>`` for the tile).
    :raises TypeError: For a string ``invert``.
    :raises ValueError: For an unknown preset or source, a bad layout, size, bit depth or path,
        mismatched sizes without ``size``, no size at all (only constants), missing tiles, or
        unreadable or non-finite sources. Nothing is written then.
    """
    with staged_writes() as stage:
        return _pack(sources, layout, filepath, size=size, bit_depth=bit_depth, invert=invert, resample=resample,
                     stage=stage)


def _pack(sources: Mapping[str, str | npt.ArrayLike | float], layout: str | Mapping[str, str], filepath: str, *,
          size: int | tuple[int, int] | None, bit_depth: int, invert: Collection[str], stage: Stage,
          resample: str = "LINEAR") -> str:
    if resample not in ("LINEAR", "NEAREST"):
        raise ValueError(f"resample must be 'LINEAR' or 'NEAREST', not {resample!r}")
    if bit_depth not in (8, 16):
        raise ValueError(f"bit_depth must be 8 or 16, not {bit_depth}")
    if isinstance(invert, str):
        raise TypeError("invert must be a collection of components, e.g. {'G'}, not a string")
    resolved = _layout(layout, sources)
    if not set(invert) <= set(resolved):
        raise ValueError(f"invert names components the layout does not write: {sorted(set(invert) - set(resolved))}")
    out = _png_path(filepath, "filepath")
    shape = _size(size)
    used = {name for name, _component in resolved.values()}
    constants: dict[str, float] = {}
    arrays: dict[str, _Components] = {}
    paths: dict[str, Path] = {}
    for name in sorted(used):
        value = sources[name]
        if isinstance(value, str | Path):
            paths[name] = Path(bpy.path.abspath(str(value)))
        elif isinstance(value, int | float) and not isinstance(value, bool):
            if not finite(value):
                raise ValueError(f"source {name!r} must be finite, not {shown(value)}")
            constants[name] = float(value)
        else:
            arrays[name] = _Components(_array(value, f"source {name!r}"), {c: c for c in range(4)})

    alpha = "A" in resolved
    for tile in _tiles(paths, out, "pack"):
        images = dict(arrays)
        for name, path in paths.items():
            images[name] = _load(_tile_path(path, tile), [c or 0 for source, c in resolved.values() if source == name])[0]
        if shape is None:
            shapes = {name: image.shape for name, image in images.items()}
            if not shapes:
                raise ValueError("every source is a constant: give the size")
            if len(set(shapes.values())) > 1:
                raise ValueError(f"sources differ in size (height, width): {shapes}; give size to resample them")
            height, width = next(iter(shapes.values()))
        else:
            height, width = shape
        for name, image in images.items():
            images[name] = image.resized(height, width, resample)
        rows = partial(_packed_rows, resolved, constants, images, width, frozenset(invert))
        _ = write_rows(stage(_tile_path(out, tile)), (height, width, 4 if alpha else 3), rows, bit_depth=bit_depth)
    return str(out)


def _packed_rows(layout: Mapping[str, tuple[str, int | None]], constants: Mapping[str, float], images: Mapping[str, _Components],
                 width: int, invert: Collection[str], first: int, last: int) -> Pixels:
    """Rows ``first`` to ``last`` of a packed picture."""
    out = np.zeros((last - first, width, 4 if "A" in layout else 3), dtype=np.float32)
    for index, key in enumerate(_COMPONENTS[:out.shape[2]]):
        if key not in layout:
            continue
        name, component = layout[key]
        value = constants[name] if name in constants else images[name].rows(first, last, component or 0)
        out[..., index] = 1.0 - value if key in invert else value
    return out


def convert_normal(src: str, dst: str, *, to: str = "DIRECTX") -> str:
    """
    Convert a tangent-space normal map between the OpenGL (+Y, Blender's) and DirectX (-Y)
    conventions by flipping green (the same flip either way). Keeps the bit depth (16 for float
    sources). ``<UDIM>`` in both names converts each tile.

    :param to: ``DIRECTX`` or ``OPENGL``, the convention ``src`` is converted to.
    :return: The path written.
    :raises ValueError: For another ``to``, a bad path, or an unreadable source.
    """
    with staged_writes() as stage:
        return _convert_normal(src, dst, to=to, stage=stage)


def _convert_normal(src: str, dst: str, *, to: str, stage: Stage) -> str:
    if to not in ("DIRECTX", "OPENGL"):
        raise ValueError(f"to must be 'DIRECTX' or 'OPENGL', not {to!r}")
    source = Path(bpy.path.abspath(src))
    out = _png_path(dst, "dst")
    for tile in _tiles({"src": source}, out, "convert_normal"):
        pixels, depth = _load(_tile_path(source, tile), range(3))
        rows = partial(_packed_rows, {key: ("n", k) for k, key in enumerate("RGB")}, {}, {"n": pixels}, pixels.shape[1], ("G",))
        _ = write_rows(stage(_tile_path(out, tile)), (*pixels.shape, 3), rows, bit_depth=depth)
    return str(out)


# ---------------------------------------------------------------------------------------------
# Texture sets


@returns(dynamic=True)
def export_texture_set(baked: Mapping[str, str], out_dir: str, name: str, *, preset: str = "UE_STANDARD") -> dict[str, str]:
    """
    Write an engine texture set from baked maps (channel name to file, as ``bake_channels``
    returns, plus ``face_sdf``: a face SDF map's file) as ``T_<name>_<map>.png`` in ``out_dir``
    (``name`` cleaned by ``bpy.path.clean_name``; ``.<UDIM>`` before ``.png`` for UDIM sets).

    ``UE_STANDARD`` writes ``BC`` (base_color, 8-bit sRGB as baked), ``N`` (normal, DirectX, its
    bit depth; skipped without a normal) and ``ORM`` (ao, roughness, metallic; 8-bit linear).
    ``UE_ANIME`` adds ``ILM`` (the ``ANIME_LIGHTMAP`` packing; 8-bit linear) and ``SDF`` (the face
    SDF's first component; 16-bit grey) when ``face_sdf`` is given. Packed channels missing from
    ``baked`` take their ``CHANNELS`` defaults. Maps a set has no place for (``emission``,
    ``height``, or ``face_sdf`` with ``UE_STANDARD``) are not written. The PNGs carry no colour
    space: import BC as sRGB and the others as linear data. ILM's alpha is ``ramp_id`` (0 unless
    baked), data rather than transparency.

    :return: Map name (``BC``, ``N``, ...) to the path written.
    :raises ValueError: For an unknown preset or baked key, no base_color, an empty name, or
        anything ``pack`` rejects. Nothing is written then.
    """
    with staged_writes() as stage:
        return _export_texture_set(baked, out_dir, name, preset=preset, stage=stage)


def _export_texture_set(baked: Mapping[str, str], out_dir: str, name: str, *, preset: str,
                        stage: Stage) -> dict[str, str]:
    if preset not in TEXTURE_SETS:
        raise ValueError(f"unknown texture set {preset!r}{suggest(preset, TEXTURE_SETS)}; "
                         f"sets: {', '.join(TEXTURE_SETS)}")
    known = (*CHANNELS, "face_sdf")
    for key in baked:
        if key not in known:
            raise ValueError(f"unknown baked map {key!r}{suggest(key, known)}; maps: {', '.join(known)}")
    if "base_color" not in baked:
        raise ValueError("a texture set needs the base_color map")
    stem = bpy.path.clean_name(name)
    if not name.strip() or not stem.strip("_"):
        raise ValueError(f"name must contain letters or digits, not {name!r}")
    base_color = Path(bpy.path.abspath(baked["base_color"]))
    udim = _UDIM in base_color.name
    folder = Path(bpy.path.abspath(out_dir))

    def target(suffix: str) -> str:
        return str(folder / (f"T_{stem}_{suffix}" + (f".{_UDIM}" if udim else "") + ".png"))

    written: dict[str, str] = {}
    written["BC"] = _pack({"c": baked["base_color"]}, {"R": "c.R", "G": "c.G", "B": "c.B"}, target("BC"), size=None,
                          bit_depth=8, invert=(), stage=stage)
    tiles = _tiles({"c": base_color}, Path(target("BC")), "base_color")
    if "normal" in baked:
        written["N"] = _convert_normal(baked["normal"], target("N"), to="DIRECTX", stage=stage)
    packs = {"ORM": "ORM"} if preset == "UE_STANDARD" else {"ORM": "ORM", "ILM": "ANIME_LIGHTMAP"}
    for suffix, layout in packs.items():
        channels = PRESETS[layout].values()
        sources: dict[str, str | float] = {
            ch: baked[ch] if ch in baked else float(CHANNELS[ch][1]) for ch in channels  # pyright: ignore[reportArgumentType]
        }
        if any(ch in baked for ch in channels):
            written[suffix] = _pack(sources, layout, target(suffix), size=None, bit_depth=8, invert=(), stage=stage)
            continue
        # Only defaults: one image per base-colour tile, at its size.
        for tile in tiles:
            with _opened(_tile_path(base_color, tile)) as (_image, height, width):
                pass
            _ = _pack(sources, layout, str(_tile_path(Path(target(suffix)), tile)), size=(width, height), bit_depth=8,
                      invert=(), stage=stage)
        written[suffix] = target(suffix)
    if preset == "UE_ANIME" and "face_sdf" in baked:
        source = Path(bpy.path.abspath(baked["face_sdf"]))
        out = Path(target("SDF"))
        for tile in _tiles({"sdf": source}, out, "face_sdf"):
            grey = _load(_tile_path(source, tile), (0,))[0]
            _ = write_png(stage(_tile_path(out, tile)), grey.rows(0, grey.shape[0], 0), bit_depth=16)
        written["SDF"] = str(out)
    return written


# ---------------------------------------------------------------------------------------------
# Kits

# What a piece without layer stacks bakes by default.
_KIT_CHANNELS = ("base_color", "roughness", "metallic", "normal")


@returns(dynamic=True, nested={"*": ("*",)})
def export_kit(objects: Sequence[bpy.types.Object], out_dir: str, *, preset: str = "UE_STANDARD", size: int = 2048,
               channels: Sequence[str] | None = None, device: str = "GPU") -> dict[str, dict[str, str]]:
    """
    Bake each object and write its engine texture set into ``out_dir`` (``T_<object>_<map>.png``,
    as ``export_texture_set``): the pieces of a kit in one call, all or nothing.

    :param channels: The channels to bake for every object. Default: each object's layer-stack
        channels, or base_color, roughness, metallic and normal for one without layer stacks.
    :param size: The bake size in pixels.
    :param device: As ``bake_channels``.
    :return: Object name to its set (map name to path).
    :raises TypeError: For a non-mesh object.
    :raises ValueError: For no objects, an unknown preset, an object name without letters or
        digits, two objects whose cleaned names collide, or anything ``bake_channels`` or
        ``export_texture_set`` rejects. No file is written then (though ``out_dir`` may have
        been created).
    """
    if preset not in TEXTURE_SETS:
        raise ValueError(f"unknown texture set {preset!r}{suggest(preset, TEXTURE_SETS)}; "
                         f"sets: {', '.join(TEXTURE_SETS)}")
    pieces = [objects] if isinstance(objects, bpy.types.Object) else list(objects)
    if not pieces:
        raise ValueError("no objects to export")
    stems: dict[str, str] = {}
    for obj in pieces:
        if not isinstance(obj, bpy.types.Object) or not isinstance(obj.data, bpy.types.Mesh):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
            raise TypeError(f"expected mesh objects, not {obj!r}")
        stem = bpy.path.clean_name(obj.name)
        if not stem.strip("_"):  # before any bake, which would be wasted
            raise ValueError(f"{obj.name!r} has no letters or digits to name its textures by: rename it")
        if stem in stems:
            raise ValueError(f"{obj.name!r} and {stems[stem]!r} would both write T_{stem}_*.png: rename one")
        stems[stem] = obj.name
    results: dict[str, dict[str, str]] = {}
    with tempfile.TemporaryDirectory(prefix="agent_kit_") as scratch, staged_writes() as stage:
        for obj in pieces:
            chosen = channels
            if chosen is None and not any(
                    slot.material is not None and LayerStack.has_stack(slot.material) for slot in obj.material_slots):
                chosen = _KIT_CHANNELS
            baked = bake_channels(obj, channels=chosen, size=size, out_dir=str(Path(scratch) / bpy.path.clean_name(obj.name)),
                                  device=device)
            results[obj.name] = _export_texture_set(baked, out_dir, obj.name, preset=preset, stage=stage)
    return results
