# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false

"""
Images as numpy arrays, with the row order always stated.

Blender stores an image's bottom row first; files, screens and most image libraries put the top
row first. Every function here takes ``origin``, with no default: ``"TOP"`` when row 0 of the
array is the top of the picture, ``"BOTTOM"`` when it is the bottom (as ``Image.pixels`` is).
Arrays are H x W x 4 float32 RGBA. Values are not colour-converted: ``read`` gives what the file
or ``Image.pixels`` holds, ``write`` and ``to_blender`` store what they are given.

``text`` and ``grid`` make labelled contact sheets without a window (``blf`` drawing into an
image buffer); ``atlas`` packs same-size cells into one texture and says where each went.
"""

from __future__ import annotations

__all__ = (
    "ORIGINS",
    "atlas",
    "framing",
    "grid",
    "read",
    "text",
    "to_blender",
    "write",
)

import math
import numbers
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import _agent
import blf
import bpy
import imbuf
import numpy as np
import numpy.typing as npt

from ._numbers import number, shown, whole
from ._result import returns
from .schema import suggest

ORIGINS = ("TOP", "BOTTOM")
_MOST_TEXT_PX = 1024  # the tallest text ``text`` draws

#: The font ``text`` draws with: Blender's interface font, loaded as a font of this module's own.
_UI_FONT = "Inter.woff2"
#: Where the baseline sits in a text box, and the box's height, as fractions of the size.
_BASELINE = 0.8
_BOX = 1.3


def _check_origin(origin: str) -> None:
    if origin not in ORIGINS:
        raise ValueError(f"origin must be 'TOP' or 'BOTTOM', not {origin!r}")


def _check_int(name: str, value: object) -> int:
    """``value`` if it is an int (not a bool); TypeError naming ``name`` otherwise."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an int, not {type(value).__name__} {value!r}")
    return int(value)


def _check_str(name: str, value: object) -> str:
    """``value`` if it is a str; TypeError naming ``name`` otherwise (MCP callers send any JSON)."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__} {value!r}")
    return value


def _check_pair(name: str, value: object) -> tuple[int, int]:
    if not isinstance(value, (tuple, list)):
        raise TypeError(f"{name} must be a (column, row) pair of ints, not {value!r}")
    items = cast("Sequence[object]", value)
    if len(items) != 2:
        raise TypeError(f"{name} must be a (column, row) pair of ints, not {value!r}")
    return _check_int(name, items[0]), _check_int(name, items[1])


def _check_path(name: str, value: object) -> Path:
    if not isinstance(value, (str, Path)):
        raise TypeError(f"{name} must be a path (str or Path), not {type(value).__name__}")
    return Path(value)


def _rgba(pixels: npt.ArrayLike, *, flip: bool = False) -> npt.NDArray[np.float32]:
    """``pixels`` (H x W grey, or H x W x 1..4) as an H x W x 4 float32 RGBA copy, its rows the other way up with ``flip``."""
    array = np.asarray(pixels)
    if array.ndim == 2:
        array = array[:, :, None]
    if array.ndim != 3 or not 1 <= array.shape[2] <= 4 or array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError(f"pixels must be H x W or H x W x 1..4, not shape {array.shape}")
    if flip:
        array = array[::-1]
    channels = array.shape[2]
    if channels == 4:
        return np.array(array, dtype=np.float32, order="C")
    out = np.ones((*array.shape[:2], 4), dtype=np.float32)
    if channels <= 2:
        out[..., :3] = array[..., :1]
    else:
        out[..., :3] = array
    if channels == 2:
        out[..., 3] = array[..., 1]
    return out


def _top_first(array: npt.NDArray[np.float32], origin: str) -> npt.NDArray[np.float32]:
    """``array`` with its top row first (a view; flipping again restores the origin)."""
    return array if origin == "TOP" else array[::-1]


def _set_colorspace(image: bpy.types.Image, name: str) -> None:
    settings = image.colorspace_settings
    assert settings is not None
    # A runtime enum (OpenColorIO's spaces): the stub lists only its static "NONE".
    settings.name = name  # pyright: ignore[reportAttributeAccessIssue]


def _image_pixels(image: bpy.types.Image, origin: str) -> npt.NDArray[np.float32]:
    """``image``'s pixels as H x W x 4, read where they are stored: no second array as large on the way."""
    size = np.zeros(2, dtype=np.int32)
    image.size.foreach_get(size)  # loads the file's pixels if they are not yet
    width, height = int(size[0]), int(size[1])
    if width < 1 or height < 1 or not 1 <= image.channels <= 4:
        raise ValueError(f"image {image.name!r} has no pixels (is its file missing?)")
    data, channels, is_float = _agent.image_read(image, 0, 0, width, height)
    if is_float:
        return _rgba(np.frombuffer(data, dtype=np.float32).reshape(height, width, channels), flip=origin == "TOP")
    stored = np.frombuffer(data, dtype=np.uint8).reshape(height, width, channels)
    # As Image.pixels has it: each byte times the float nearest 1 / 255.
    return np.multiply(stored if origin == "BOTTOM" else stored[::-1], np.float32(1.0 / 255.0), dtype=np.float32, order="C")


def read(source: str | Path | bpy.types.Image, *, origin: str) -> npt.NDArray[np.float32]:
    """
    An image's pixels.

    :param source: A file Blender reads (PNG, JPEG, EXR, ...), or an image data-block. A file is
        read with no colour conversion (as ``Non-Color``), so the array holds the file's values;
        an image data-block gives what its ``pixels`` hold. Reading a file leaves nothing in the
        blend file.
    :param origin: ``"TOP"``: row 0 of the array is the top of the picture; ``"BOTTOM"``: the bottom.
    :return: H x W x 4 float32 RGBA (grey and RGB images get alpha 1).
    :raises ValueError: A bad origin, a path that is not a file, or an image without pixels.
    """
    _check_origin(origin)
    if isinstance(source, bpy.types.Image):
        return _image_pixels(source, origin)
    path = _check_path("source", source).expanduser()
    if not path.is_file():
        raise ValueError(f"{str(source)!r} is not a file")
    image = bpy.data.images.load(str(path.absolute()), check_existing=False)
    try:
        # Set before the pixels load: 16-bit and float files would otherwise be converted
        # to scene linear (and premultiplied) as they load.
        _set_colorspace(image, "Non-Color")
        image.alpha_mode = "STRAIGHT"
        return _image_pixels(image, origin)
    finally:
        bpy.data.images.remove(image)


def write(path: str | Path, pixels: npt.ArrayLike, *, origin: str, bit_depth: int = 8) -> Path:
    """
    Write a PNG.

    :param path: Where to write (folders are made).
    :param pixels: H x W grey or H x W x 1..4 (grey, grey + alpha, RGB, RGBA) values in 0..1,
        clipped and rounded to the nearest level; written as given, with no colour conversion.
    :param origin: Which row of ``pixels`` is the top: ``"TOP"`` (row 0) or ``"BOTTOM"``.
    :param bit_depth: 8 or 16 bits per channel.
    :return: The path written.
    :raises ValueError: A bad origin, shape or bit depth, or values that are not finite.
    """
    # Here, not at the top: importing agent.texture imports agent.snapshot, which imports this module.
    from .texture._png import write_png

    _check_origin(origin)
    target = _check_path("path", path)
    array = np.asarray(pixels)
    return write_png(target, array[::-1] if origin == "TOP" and array.ndim > 0 else array, bit_depth=bit_depth)


#: How far a pixel's colour may stray from the corners' and still be background (no alpha).
_BACKGROUND_TOLERANCE = 0.08
#: A row or column with no more than this share of it in the subject holds only specks.
_SPECKS = 0.002
#: Share of the border that may differ from the corners before a background counts as busy.
_BUSY_BORDER = 0.25


@returns("ok", "problems", "alpha", "bbox", "subject_share", "size")
def framing(path: str | Path, *, origin: str = "TOP", min_size: int = 512, margin: float = 0.03,
            min_share: float = 0.2, max_share: float = 0.9) -> dict[str, Any]:
    """
    Whether an image is framed for image-to-3D generation: big enough, one subject clear of the
    edges and filling a fair share of the frame, on transparency or a plain background. The
    spend gate refuses a paid generation whose input fails this.

    The subject is where alpha is over 0.5 when the image has transparency, else what differs
    from the corners' colours, blended between them, by more than 0.08 in any channel.

    :param path: The image file.
    :param origin: ``"TOP"``: ``bbox`` rows count from the top; ``"BOTTOM"``: from the bottom.
    :param min_size: The shorter side's least size in pixels.
    :param margin: The least gap between the subject and each edge, as a share of that side.
    :param min_share: The subject's larger extent (as a share of its side) at least this…
    :param max_share: …and at most this.
    :return: ``ok`` (no problems); ``problems``, any of ``too_small``, ``touches_edge``,
        ``too_small_subject``, ``too_large_subject``, ``no_alpha_and_busy_background`` and
        ``no_subject``; ``alpha`` (whether the image has transparency); ``bbox`` ``[x0, y0, x1,
        y1]`` in pixels, ends exclusive (None without a subject); ``subject_share``; ``size``
        ``[width, height]``.
    """
    _check_origin(origin)
    least = whole(min_size, "min_size", low=1)
    gap = number(margin, "margin", low=0.0, high=0.45)
    low_share = number(min_share, "min_share", low=0.0, high=1.0)
    high_share = number(max_share, "max_share", low=0.0, high=1.0)
    if low_share > high_share:
        raise ValueError(f"min_share ({low_share:g}) must not exceed max_share ({high_share:g})")
    pixels = read(_check_path("path", path), origin="TOP")
    height, width = int(pixels.shape[0]), int(pixels.shape[1])
    problems: list[str] = []
    if min(width, height) < least:
        problems.append("too_small")
    alpha, busy = bool((pixels[..., 3] < 0.999).any()), False
    if alpha:
        mask = pixels[..., 3] > 0.5
    else:
        rgb = pixels[..., :3]
        k = max(1, min(width, height) // 50)
        # From corner to corner a plain background may grow lighter or darker.
        top_left, top_right, low_left, low_right = (np.median(corner.reshape(-1, 3), axis=0).astype(np.float32) for corner in (
            rgb[:k, :k], rgb[:k, -k:], rgb[-k:, :k], rgb[-k:, -k:]))
        across = np.linspace(0.0, 1.0, width, dtype=np.float32)[:, None]
        down = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
        background = (1.0 - down) * (top_left + across * (top_right - top_left)) + down * (
            low_left + across * (low_right - low_left))
        mask = np.abs(rgb - background).max(axis=2) > _BACKGROUND_TOLERANCE
        border = np.concatenate([mask[:k].ravel(), mask[-k:].ravel(), mask[:, :k].ravel(), mask[:, -k:].ravel()])
        busy = float(border.mean()) > _BUSY_BORDER
        if busy:
            problems.append("no_alpha_and_busy_background")
    if not mask.any():
        problems.append("no_subject")
        return {"ok": False, "problems": problems, "alpha": alpha, "bbox": None, "subject_share": 0.0,
                "size": [width, height]}
    # Lone pixels are noise, unless there is nothing else.
    rows = np.flatnonzero(mask.sum(axis=1) > _SPECKS * width)
    cols = np.flatnonzero(mask.sum(axis=0) > _SPECKS * height)
    if not len(rows) or not len(cols):
        rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    # (On a busy background the subject is not told from what is behind it: nothing to say of its edges.)
    if not busy and (x0 < gap * width or y0 < gap * height or x1 > width - gap * width or y1 > height - gap * height):
        problems.append("touches_edge")
    share = max((x1 - x0) / width, (y1 - y0) / height)
    if share < low_share:
        problems.append("too_small_subject")
    elif share > high_share:
        problems.append("too_large_subject")
    if origin == "BOTTOM":
        y0, y1 = height - y1, height - y0
    return {"ok": not problems, "problems": problems, "alpha": alpha, "bbox": [x0, y0, x1, y1],
            "subject_share": round(share, 4), "size": [width, height]}


def to_blender(pixels: npt.ArrayLike, name: str, *, origin: str, colorspace: str = "sRGB") -> bpy.types.Image:
    """
    An image data-block holding ``pixels`` exactly (a float buffer): a new one, or the image
    already named ``name``, made a generated image of the new size (no longer tied to a file),
    so running a script again updates the same image. It lives in memory: ``pack()`` or
    ``save()`` it to keep it with the blend file.

    :param pixels: H x W or H x W x 1..4 values (see ``write``).
    :param name: The image's name. An image of that name linked from a library, or a Render Result
        or Viewer image, is left alone and a new one made (Blender numbers its name; use the
        returned image). An image reused loses its packed file and alpha mode, as a new one has
        neither.
    :param origin: Which row of ``pixels`` is the top: ``"TOP"`` or ``"BOTTOM"``.
    :param colorspace: How Blender interprets the values: ``"sRGB"`` for colours as seen on screen,
        ``"Non-Color"`` for data (normals, masks), or another colour space of this build.
    :raises ValueError: A bad origin, shape or colour space.
    """
    _check_origin(origin)
    if not _check_str("name", name):
        raise ValueError("name must not be empty")
    array = _rgba(pixels, flip=origin == "TOP")
    spaces: Any = bpy.types.ColorManagedInputColorspaceSettings.bl_rna.properties["name"]
    names: list[str] = [str(item.identifier) for item in spaces.enum_items]
    if colorspace not in names:
        raise ValueError(f"no colour space {colorspace!r}{suggest(colorspace, names)}")
    height, width = array.shape[:2]
    image = bpy.data.images.get(name)
    if image is None or image.library is not None or image.type in {"RENDER_RESULT", "COMPOSITING"}:
        image = bpy.data.images.new(name, width, height, alpha=True, float_buffer=True)
    else:
        if image.packed_file is not None:  # Packed, the old pixels would come back with the file.
            image.unpack(method="REMOVE")
        image.alpha_mode = "STRAIGHT"  # As a new image's.
        image.source = "GENERATED"
        image.generated_type = "BLANK"
        image.use_generated_float = True
        image.generated_width = width
        image.generated_height = height
        image.filepath_raw = ""
    # Before the pixels: changing a generated image's colour space regenerates its buffer.
    _set_colorspace(image, colorspace)
    image.pixels.foreach_set(array.ravel())  # pyright: ignore[reportArgumentType] (takes any buffer)
    image.update()
    return image


def _font() -> int:
    """
    The interface font under an id of this module's own, so drawing never changes the size,
    colour or position of font 0, which the interface and add-ons draw with.
    """
    # blf.load gives back the font already loaded from the same path (font 0 for this one), so the
    # font is loaded through a link in Blender's session temp folder, removed when it quits. Loaded
    # on each call, not kept: loading factory settings frees fonts, and a kept id would go stale.
    # (system_resource, which the stubs lack, finds folders only, not files.)
    utils: Any = bpy.utils
    ui_font = Path(str(utils.system_resource("DATAFILES", path="fonts"))) / _UI_FONT
    private = Path(bpy.app.tempdir) / f"agent_image_{_UI_FONT}"
    loaded = -1
    try:
        if not private.is_file():
            private.unlink(missing_ok=True)  # A link left broken.
            try:
                private.symlink_to(ui_font)
            except OSError:  # No symlinks here (Windows without the right): a copy will do.
                _ = shutil.copyfile(ui_font, private)
        if private.is_file():
            loaded = blf.load(str(private))
    except OSError:
        pass  # A missing font file or temp folder: draw with font 0, as before.
    return max(loaded, 0)


def _coverage(text: str, size_px: int) -> npt.NDArray[np.float32]:
    """How much ``text`` covers each pixel of its box (top row first, 0..1)."""
    font = _font()
    blf.size(font, size_px)
    width = max(1, math.ceil(blf.dimensions(font, text)[0]) + 2)
    height = max(1, math.ceil(size_px * _BOX))
    # The stubs give these context managers no __enter__ or __exit__.
    buffer: Any = imbuf.new((width, height), buffer_type="FLOAT")
    try:
        with buffer.with_buffer(write=True) as view:
            np.asarray(view)[...] = 0.0
        blf.color(font, 1.0, 1.0, 1.0, 1.0)
        # The box's top-left is (0, 0); blf places the baseline, counting rows from the bottom.
        blf.position(font, 1, height - 1 - round(size_px * _BASELINE), 0)
        binding: Any = blf.bind_imbuf(font, buffer)
        with binding:
            blf.draw_buffer(font, text)
        with buffer.with_buffer() as view:
            drawn: npt.NDArray[np.float32] = np.array(view, dtype=np.float32)
    finally:
        buffer.free()
    return np.clip(drawn[::-1, :, 0], 0.0, 1.0)


def _paste_text(top: npt.NDArray[np.float32], text: str, x: int, y: int, size_px: int,
                color: npt.NDArray[np.float32]) -> None:
    """Draw ``text`` into ``top`` (top row first) with its box's top-left at column x, row y."""
    if not text:
        return
    cover = _coverage(text, size_px) * color[3]
    rows, columns = top.shape[:2]
    y0, x0 = max(y, 0), max(x, 0)
    y1, x1 = min(y + cover.shape[0], rows), min(x + cover.shape[1], columns)
    if y0 >= y1 or x0 >= x1:
        return
    c = cover[y0 - y:y1 - y, x0 - x:x1 - x, None]
    region = top[y0:y1, x0:x1]
    region[..., :3] = region[..., :3] * (1.0 - c) + color[:3] * c
    region[..., 3:] = region[..., 3:] * (1.0 - c) + c


def text(pixels: npt.ArrayLike, text: str, xy: tuple[int, int], *, origin: str, size_px: int = 16,
         color: Sequence[float] = (1.0, 1.0, 1.0, 1.0)) -> npt.NDArray[np.float32]:
    """
    A copy of ``pixels`` with ``text`` drawn on it, upright, in Blender's interface font.

    :param pixels: H x W or H x W x 1..4 values (the result is H x W x 4).
    :param text: One line of text; what falls outside the image is cut off.
    :param xy: Column and row of the corner of the text's box nearest row 0: its top-left with
        ``origin="TOP"``, its bottom-left with ``"BOTTOM"``. The box is about 1.3 x ``size_px``
        tall (the baseline 0.8 x ``size_px`` from its top) and as wide as the text.
    :param origin: Which row of ``pixels`` is the top: ``"TOP"`` or ``"BOTTOM"``.
    :param size_px: The font size in pixels.
    :param color: RGBA, alpha blending the text over the image; stored as given.
    :raises ValueError: A bad origin, shape, size or colour.
    """
    _check_origin(origin)
    _ = _check_str("text", text)
    if not 1 <= _check_int("size_px", size_px) <= _MOST_TEXT_PX:
        raise ValueError(f"size_px must be 1 to {_MOST_TEXT_PX}, not {shown(size_px)}")
    x, y = _check_pair("xy", xy)
    rgba = np.asarray(color, dtype=np.float32)
    if rgba.shape != (4,):
        raise ValueError(f"color must be 4 values (RGBA), not {list(color)}")
    out = _rgba(pixels)
    top = _top_first(out, origin)
    if origin == "BOTTOM":
        y = top.shape[0] - y - math.ceil(size_px * _BOX)
    _paste_text(top, text, x, y, int(size_px), rgba)
    return out


def grid(cells: Sequence[npt.ArrayLike] | npt.NDArray[Any], *, columns: int, origin: str, labels: Sequence[str] | None = None,
         pad: int = 4, background: Sequence[float] = (0.1, 0.1, 0.1, 1.0), label_px: int = 16
         ) -> npt.NDArray[np.float32]:
    """
    A contact sheet: ``cells`` in rows of ``columns``, left to right and top to bottom, each with
    its label in a strip above it.

    Every slot is the size of the largest cell; a smaller cell sits at its slot's top-left.
    ``pad`` pixels of ``background`` surround and separate the slots.

    :param cells: Images, H x W or H x W x 1..4, all with the same ``origin`` (or one
        N x H x W x C array of N images).
    :param columns: Slots per row.
    :param origin: Which row of each cell (and of the sheet) is the top: ``"TOP"`` or ``"BOTTOM"``.
    :param labels: One per cell, or None for no label strips.
    :param label_px: The label strip's height; the text is about three quarters of it.
    :return: The sheet, H x W x 4, with the same ``origin``.
    :raises ValueError: No cells, a label count that differs from the cells', or a bad argument.
    """
    _check_origin(origin)
    if isinstance(cells, np.ndarray):
        if cells.ndim != 4:
            raise TypeError(f"cells must be a list of images (or an N x H x W x C array), not one array of shape "
                            f"{cells.shape}")
        cells = list(cells)
    if isinstance(labels, str):
        raise TypeError("labels must be a list of strings, one per cell, not one string")
    for name, value in (("columns", columns), ("pad", pad), ("label_px", label_px)):
        _ = _check_int(name, value)
    if len(cells) == 0:
        raise ValueError("grid needs at least one cell")
    if columns < 1 or pad < 0 or label_px < 1:
        raise ValueError(f"columns and label_px must be at least 1 and pad at least 0, not {columns}, {label_px}, {pad}")
    if labels is not None and len(labels) != len(cells):
        raise ValueError(f"{len(labels)} labels for {len(cells)} cells")
    fill = np.asarray(background, dtype=np.float32)
    if fill.shape != (4,):
        raise ValueError(f"background must be 4 values (RGBA), not {list(background)}")
    tops = [_top_first(_rgba(cell), origin) for cell in cells]
    cell_h = max(cell.shape[0] for cell in tops)
    cell_w = max(cell.shape[1] for cell in tops)
    strip = label_px if labels is not None else 0
    rows = math.ceil(len(tops) / columns)
    sheet = np.empty((pad + rows * (strip + cell_h + pad), pad + columns * (cell_w + pad), 4), dtype=np.float32)
    sheet[...] = fill
    text_px = max(1, round(label_px * 0.75))
    for index, cell in enumerate(tops):
        row, column = divmod(index, columns)
        x = pad + column * (cell_w + pad)
        y = pad + row * (strip + cell_h + pad)
        if labels is not None and labels[index]:
            label = np.empty((strip, cell_w, 4), dtype=np.float32)
            label[...] = fill
            # Centre the text's box in the strip; the strip clips it.
            _paste_text(label, labels[index], 2, (strip - math.ceil(text_px * _BOX)) // 2, text_px,
                        np.array((0.9, 0.9, 0.9, 1.0), dtype=np.float32))
            sheet[y:y + strip, x:x + cell_w] = label
        sheet[y + strip:y + strip + cell.shape[0], x:x + cell.shape[1]] = cell
    return np.ascontiguousarray(_top_first(sheet, origin))


#: The widest and tallest sheet ``atlas`` makes, in pixels.
_MOST_ATLAS = 16384


def _resampled(cell: npt.NDArray[np.float32], size: int) -> npt.NDArray[np.float32]:
    """``cell`` (H x W x 4) resampled to ``size`` x ``size``: bilinear, pixel centres lined up."""
    height, width = cell.shape[:2]
    if (height, width) == (size, size):
        return cell
    rows = np.clip((np.arange(size) + 0.5) * height / size - 0.5, 0.0, height - 1.0)
    cols = np.clip((np.arange(size) + 0.5) * width / size - 0.5, 0.0, width - 1.0)
    r0, c0 = np.floor(rows).astype(np.int64), np.floor(cols).astype(np.int64)
    r1, c1 = np.minimum(r0 + 1, height - 1), np.minimum(c0 + 1, width - 1)
    fr, fc = (rows - r0)[:, None, None], (cols - c0)[None, :, None]
    top = cell[r0][:, c0] * (1.0 - fc) + cell[r0][:, c1] * fc
    bottom = cell[r1][:, c0] * (1.0 - fc) + cell[r1][:, c1] * fc
    return (top * (1.0 - fr) + bottom * fr).astype(np.float32)


def _to_srgb(linear: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Linear values (clipped to 0..1) encoded with the sRGB transfer function."""
    c = np.clip(linear, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055).astype(np.float32)


def _from_srgb(encoded: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """sRGB-encoded values (clipped to 0..1) decoded to linear."""
    c = np.clip(encoded, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4)).astype(np.float32)


#: File types holding linear (scene-referred) values: ``atlas`` does not decode them from sRGB.
_LINEAR_FILES = frozenset((".exr", ".hdr"))


def atlas(cells: Mapping[str, npt.ArrayLike | str], *, columns: int = 4, cell_size: int = 256, origin: str,
          filepath: str | Path | None = None, srgb: bool = False
          ) -> tuple[npt.NDArray[np.float32], dict[str, tuple[int, int]]]:
    """
    Cells packed into one sheet (a texture atlas), in the order of ``cells``: left to right,
    top row first.

    :param cells: Name -> pixels (H x W or H x W x 1..4, row 0 as ``origin`` says) or an image:
        a file, or the name of an image in ``bpy.data.images``. A cell of another size is
        resampled (bilinear) to ``cell_size``.
    :param columns: Cells per row; the sheet has as many rows as the cells need.
    :param cell_size: Each cell's width and height in pixels; the sheet is at most 16384 wide
        and tall.
    :param origin: Which row of the arrays (given and returned) is the top of the picture:
        ``"TOP"`` or ``"BOTTOM"`` (as ``Image.pixels`` and ``agent.eyes.texture``). Required.
    :param filepath: Also write the sheet here (an 8-bit PNG, values as they are unless ``srgb``).
    :param srgb: The cells are colours in linear RGB, as ``agent.eyes.texture`` and
        ``agent.expressions.eye_cells`` give them: a cell given as a file (not an EXR or HDR,
        which hold linear values), or as an 8-bit image in the sRGB colour space, is decoded
        from sRGB to linear, and ``filepath`` gets the
        sheet's RGB encoded as sRGB (alpha as it is), as a colour texture's file holds it, so
        Blender and Unreal, which read the file as sRGB, get the sheet's colours back. False
        (the default) takes and writes every value as it is, for data (masks, normals).
    :return: (the sheet, rows·``cell_size`` tall and ``columns``·``cell_size`` wide, H x W x 4
        float32 with ``origin``, transparent black where no cell is; the layout, name ->
        (column, row), row 0 the top row). In UV space a cell spans u from column / columns
        and v from (rows - 1 - row) / rows, each 1 / columns by 1 / rows.
    :raises TypeError: ``cells`` that is not a mapping, or a cell or argument of the wrong type
        (``srgb`` not a bool), naming it.
    :raises ValueError: No cells, a bad origin, columns or cell size, a sheet over 16384 pixels,
        or a cell that is no file, image or picture, naming it.
    """
    _check_origin(origin)
    given = cast(object, cells)
    if not isinstance(given, Mapping):
        raise TypeError(f"cells must map names to pixels or images, not {type(given).__name__}")
    if not cells:
        raise ValueError("cells must name at least one cell")
    columns, cell_size = _check_int("columns", columns), _check_int("cell_size", cell_size)
    if not isinstance(cast(object, srgb), bool):
        raise TypeError(f"srgb must be True or False, not {shown(srgb)}")
    if columns < 1:
        raise ValueError(f"columns must be at least 1, not {columns}")
    if cell_size < 1:
        raise ValueError(f"cell_size must be at least 1, not {cell_size}")
    rows = math.ceil(len(cells) / columns)
    if max(columns, rows) * cell_size > _MOST_ATLAS:
        raise ValueError(f"cell_size: {rows} rows of {columns} cells of {cell_size} px is over {_MOST_ATLAS} px")
    target = None if filepath is None else _check_path("filepath", filepath)
    tops: list[npt.NDArray[np.float32]] = []
    for name, cell in cells.items():
        if not isinstance(cast(object, name), str):
            raise TypeError(f"cells: names must be strings, not {shown(name)}")
        if isinstance(cell, str):
            found = bpy.data.images.get(cell)
            if found is None and not Path(cell).expanduser().is_file():
                raise ValueError(f"cells[{name!r}]: {cell!r} is no file and no image")
            pixels = read(found if found is not None else cell, origin="TOP")
            # An 8-bit file and image hold sRGB-encoded values; a float image, an EXR or an HDR
            # file linear ones.
            encoded = Path(cell).suffix.lower() not in _LINEAR_FILES if found is None else (
                not found.is_float and found.colorspace_settings.name == "sRGB")
            if srgb and encoded:
                pixels[..., :3] = _from_srgb(pixels[..., :3])
        else:
            try:
                pixels = _top_first(_rgba(cell), origin)
            except ValueError as ex:
                raise ValueError(f"cells[{name!r}]: {ex}") from None
        tops.append(_resampled(pixels, cell_size))
    sheet = np.zeros((rows * cell_size, columns * cell_size, 4), dtype=np.float32)
    layout: dict[str, tuple[int, int]] = {}
    for index, (name, cell) in enumerate(zip(cells, tops, strict=True)):
        row, column = divmod(index, columns)
        sheet[row * cell_size:(row + 1) * cell_size, column * cell_size:(column + 1) * cell_size] = cell
        layout[name] = (column, row)
    out = np.ascontiguousarray(_top_first(sheet, origin))
    if target is not None:
        written = out.copy()
        if srgb:
            written[..., :3] = _to_srgb(written[..., :3])
        _ = write(target, written, origin=origin)
    return out, layout
