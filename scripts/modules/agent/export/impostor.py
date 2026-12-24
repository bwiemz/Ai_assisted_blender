# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The bpy stubs leave material slots and image members untyped.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Octahedral impostors: objects drawn from a grid of directions over the sphere (or the upper
hemisphere) into base colour, normal and depth atlases, for a far-away card whose material shows
the frame nearest the view (Unreal's Impostor Baker layout).
"""

from __future__ import annotations

import importlib
import shutil
import tempfile
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

import _agent
import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import shown, whole
from .._result import returns
from .._staged import missing_folders, move_in
from ..checkpoint import RolledBack, transaction
from ..snapshot import GBuffer, bounds, gbuffer
from ..texture._png import write_png

__all__ = (
    "IMPOSTOR_RECORD",
    "MAPS",
    "octahedral",
)

#: The record a card keeps: {"frames", "hemisphere", "radius", "centre", "size", "files", "sources"}.
IMPOSTOR_RECORD = "agent_impostor"
#: The atlases, by the key ``octahedral`` gives their files under.
MAPS = ("BaseColor", "Normal", "Depth")
_MOST_FRAMES = 64
_LEAST_FRAME = 32  # pixels: the smallest view ``snapshot.gbuffer`` draws
_MOST_SIZE = 8192

Floats = npt.NDArray[np.float64]


def _colors_module() -> Any:
    """``agent.ingest._colors``, imported when used: ``agent.ingest`` imports ``agent.rig``, which
    imports ``agent.toon``, which imports this package."""
    return importlib.import_module("..ingest._colors", __package__)


def _decode(u: float, v: float, hemisphere: bool) -> Floats:
    """The unit direction at (u, v) in -1..1 of an octahedral (or hemi-octahedral) map, Z up."""
    if hemisphere:  # the upper half of the octahedron, turned 45 degrees to fill the square
        x, y = (u + v) * 0.5, (u - v) * 0.5
    else:
        x, y = u, v
    z = 1.0 - abs(x) - abs(y)
    if z < 0.0:  # the lower half, folded out to the square's corners
        x, y = (1.0 - abs(y)) * (1.0 if x >= 0.0 else -1.0), (1.0 - abs(x)) * (1.0 if y >= 0.0 else -1.0)
    direction = np.array((x, y, z))
    return direction / np.linalg.norm(direction)


def _views(frames: int, hemisphere: bool) -> list[tuple[int, int, Floats]]:
    """(column, row, direction) of each frame: the grid's points run edge to edge, so the poles and
    the map's edges are drawn exactly."""
    steps = [-1.0 + 2.0 * k / (frames - 1) for k in range(frames)]
    return [(column, row, _decode(steps[column], steps[row], hemisphere))
            for row in range(frames) for column in range(frames)]


def _objects(objects: object) -> list[bpy.types.Object]:
    if isinstance(objects, str | bytes | bpy.types.Object) or not isinstance(objects, Sequence):
        raise TypeError(f"objects must be a list of objects, not {shown(objects)}")
    found: list[bpy.types.Object] = []
    for obj in objects:
        if not isinstance(obj, bpy.types.Object):
            raise TypeError(f"objects must be objects, not {shown(obj)}")
        if obj not in found:
            found.append(obj)
    if not found:
        raise ValueError("objects is empty: give the objects to draw")
    return found


class _Colours:
    """Each object's material slots' base colours (display values), images read once."""

    def __init__(self) -> None:
        self.colors: Any = _colors_module()
        self.slots: dict[str, list[Any]] = {}
        self.pixels: dict[str, npt.NDArray[np.float32]] = {}

    def of(self, buffer: GBuffer, index: int) -> Floats:
        """Object ``index``'s base colour (RGB) at its pixels of ``buffer``, (N, 3)."""
        tables = buffer.meshes[index]
        mask = buffer.mask(index)
        found = self.slots.get(tables.name)
        if found is None:
            obj = bpy.data.objects[tables.name]
            found = [self.colors.base_color(slot.material) for slot in obj.material_slots] or \
                [self.colors.base_color(None)]
            self.slots[tables.name] = found
        slot_of = np.clip(buffer.face_values(index, tables.material_indices)[mask], 0, len(found) - 1).astype(np.int64)
        out = np.zeros((int(mask.sum()), 3))
        for number, colour in enumerate(found):
            here = slot_of == number
            if not here.any():
                continue
            uv_name = colour.uv_map if colour.uv_map in tables.uv_maps else tables.active_uv
            if colour.image is None or uv_name is None:
                out[here] = colour.color
                continue
            pixels = self.pixels.get(colour.image.name)
            if pixels is None:
                pixels = self.colors.display_pixels(colour.image)
                self.pixels[colour.image.name] = pixels
            uv = buffer.corner_values(index, tables.uv_maps[uv_name])[mask][here]
            out[here] = self.colors.sample(pixels, uv)[:, :3]
        return out


def _dilated(values: npt.NDArray[np.float32], cell: int) -> npt.NDArray[np.float32]:
    """``values`` (cell x cell x C, NaN where nothing is drawn) with the empty pixels taking the
    nearest drawn value, so filtering at a silhouette does not blend in the background."""
    channels = values.shape[2]
    if not np.isnan(values[..., 0]).any() or np.isnan(values[..., 0]).all():
        return np.nan_to_num(values)
    filled = _agent.uv_dilate(np.ascontiguousarray(values, dtype=np.float32), cell, cell, channels, 2 * cell)
    return np.frombuffer(filled, dtype=np.float32).reshape(values.shape)


def _frame(buffer: GBuffer, towards: Floats, centre: Floats, radius: float, colours: _Colours
           ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """One view's base colour (RGBA, alpha the coverage), normal (RGB) and depth (grey)."""
    shape = buffer.tri.shape
    base = np.full((*shape, 3), np.nan, dtype=np.float32)
    normal = np.full((*shape, 3), np.nan, dtype=np.float32)
    for index, tables in enumerate(buffer.meshes):
        mask = buffer.mask(index)
        if not mask.any():
            continue
        base[mask] = colours.of(buffer, index)
        corner = buffer.corner_values(index, tables.corner_normals)[mask]
        world = corner @ np.linalg.pinv(tables.matrix_world[:3, :3])  # the inverse transpose, on rows
        world /= np.maximum(np.linalg.norm(world, axis=1, keepdims=True), 1e-12)
        world[(world @ towards) < 0.0] *= -1.0  # a back face shows its side facing the camera
        normal[mask] = world * 0.5 + 0.5
    drawn = buffer.tri >= 0
    positions = buffer.world_positions()
    depth = np.zeros(shape, dtype=np.float32)
    depth[drawn] = np.clip(0.5 * (1.0 + ((positions[drawn] - centre) @ towards) / radius), 0.0, 1.0)
    cell = shape[0]
    colour = np.concatenate((_dilated(base, cell), drawn[..., None].astype(np.float32)), axis=2)
    return colour, _dilated(normal, cell), depth


def _check(frames: object, size: object, hemisphere: object, name: object, out_dir: object) -> tuple[int, int, str]:
    count = whole(frames, "frames", low=2, high=_MOST_FRAMES)
    pixels = whole(size, "size", low=2 * _LEAST_FRAME, high=_MOST_SIZE)
    if pixels % count:
        raise ValueError(f"size must be a multiple of frames ({count}), not {pixels}")
    if pixels // count < _LEAST_FRAME:
        raise ValueError(f"each of the {count} x {count} frames would be {pixels // count} pixels wide; "
                         f"give at least {_LEAST_FRAME} (size {_LEAST_FRAME * count} or more, or fewer frames)")
    if not isinstance(hemisphere, bool):
        raise TypeError(f"hemisphere must be true or false, not {shown(hemisphere)}")
    if not isinstance(name, str) or not bpy.path.clean_name(name).strip("_"):
        raise ValueError(f"name must contain letters or digits, not {shown(name)}")
    if not isinstance(out_dir, str | Path) or not str(out_dir).strip():
        raise ValueError(f"out_dir must name a folder, not {shown(out_dir)}")
    return count, pixels, bpy.path.clean_name(name)


def _card(name: str, centre: Floats, radius: float, collections: Sequence[bpy.types.Collection]) -> bpy.types.Object:
    """A quad the bounding sphere's width at its centre, facing -Y, with UVs over it."""
    mesh = bpy.data.meshes.new(name)
    corners = [(-radius, 0.0, -radius), (radius, 0.0, -radius), (radius, 0.0, radius), (-radius, 0.0, radius)]
    mesh.from_pydata(corners, [], [(0, 1, 2, 3)])
    layer = mesh.uv_layers.new(name="UVMap")
    assert layer is not None
    layer.uv.foreach_set("vector", np.array([(0, 0), (1, 0), (1, 1), (0, 1)], dtype=np.float32).ravel())
    card = bpy.data.objects.new(name, mesh)
    card.location = centre.tolist()
    for collection in collections:
        collection.objects.link(card)
    return card


@returns("files", "frames", "card", "hemisphere", "radius", "centre", "views",
         nested={"files": MAPS, "views": ("cell", "direction")})
def octahedral(objects: Sequence[bpy.types.Object], *, frames: int = 8, size: int = 2048, hemisphere: bool = False,
               out_dir: str, name: str) -> dict[str, Any]:
    """
    Draw ``objects`` (as evaluated) from ``frames`` x ``frames`` directions into octahedral
    atlases of ``size`` pixels, each view framed on the objects' bounding sphere as
    ``snapshot.gbuffer`` frames them (orthographic; up +Z, or +Y looking straight down), and make
    the card that shows them.

    The frame in column c, row r (rows from the bottom) looks back along the direction at
    (u, v) = (2c / (frames - 1) - 1, 2r / (frames - 1) - 1) of the octahedral map
    (x, y, 1 - |x| - |y|) with the lower half folded to the corners, or with ``hemisphere`` the
    hemi-octahedral one (x, y) = ((u + v) / 2, (u - v) / 2), upper half only (for objects only
    seen from above). Directions are in Blender's world axes (Z up; Unreal's Y is Blender's -Y).

    Files in ``out_dir``, ``<name>_<map>.png`` (replacing files of those names):

    - ``BaseColor``: sRGB, each object's base colour (its material's base-colour image read
      through its UV map, else its colour), alpha 1 where an object is drawn. Image alpha is not
      tested: cut-out leaves draw whole.
    - ``Normal``: world-space normals (toward the camera) as 0.5 + 0.5 n.
    - ``Depth``: 16-bit, 0.5 + 0.5 d / r, d the distance toward the camera from the bounding
      sphere's centre and r its radius: 1 at the sphere's near side, 0 at its far side and where
      nothing is drawn.

    Colours and normals spread into the empty pixels around each silhouette.

    :param frames: Frames per side, 2 to 64.
    :param size: The atlases' width and height: a multiple of ``frames``, at least 32 pixels a frame.
    :param name: The files' stem and the card's name (the Blender way: ``.001`` when taken).
    :return: {"files": {"BaseColor", "Normal", "Depth"} paths, "frames", "card": a quad object
        the sphere's diameter wide at its centre (the first object's collections), recording
        ``agent_impostor``, "hemisphere", "radius", "centre", "views": [{"cell": [column, row],
        "direction"}]}.
    A call that raises leaves the file and ``out_dir`` as they were.

    :raises TypeError: For objects that are not a list of objects, or options of the wrong type.
    :raises ValueError: For no objects with geometry, or options out of range.
    :raises IsADirectoryError: For a folder in ``out_dir`` where one of the files goes.
    """
    sources = _objects(objects)
    count, pixels, stem = _check(frames, size, hemisphere, name, out_dir)
    folder = Path(bpy.path.abspath(str(out_dir)))
    lo, hi = bounds(sources)
    low, high = np.array(lo, dtype=np.float64), np.array(hi, dtype=np.float64)
    centre = (low + high) * 0.5
    radius = max(float(np.linalg.norm(high - low)) * 0.5, 1e-6)
    cell = pixels // count
    views = _views(count, hemisphere)
    atlases = {"BaseColor": np.zeros((pixels, pixels, 4), dtype=np.float32),
               "Normal": np.full((pixels, pixels, 3), 0.5, dtype=np.float32),
               "Depth": np.zeros((pixels, pixels), dtype=np.float32)}
    colours = _Colours()
    for column, row, towards in views:
        buffer = gbuffer(sources, size=cell, direction=towards.tolist())
        colour, normal, depth = _frame(buffer, towards, centre, radius, colours)
        rows, columns = slice(row * cell, (row + 1) * cell), slice(column * cell, (column + 1) * cell)
        atlases["BaseColor"][rows, columns] = colour
        atlases["Normal"][rows, columns] = normal
        atlases["Depth"][rows, columns] = depth

    files = {key: str(folder / f"{stem}_{key}.png") for key in MAPS}
    made_folders = missing_folders(folder)
    folder.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{stem}_impostor_", dir=folder))  # moved in once all is made
    done = False
    try:
        for key, bits in (("BaseColor", 8), ("Normal", 8), ("Depth", 16)):
            _ = write_png(staging / Path(files[key]).name, atlases[key], bit_depth=bits)
        with transaction():
            scene = bpy.context.scene
            assert scene is not None
            card = _card(name, centre, radius, list(sources[0].users_collection) or [scene.collection])
            card[IMPOSTOR_RECORD] = {"frames": count, "hemisphere": hemisphere, "radius": radius,
                                     "centre": centre.tolist(), "size": pixels, "files": files,
                                     "sources": [obj.name for obj in sources]}
            move_in(staging, folder)  # last, all or nothing: a failing move puts back what the others replaced
        done = True
    except RolledBack as rolled:
        raise rolled.original from None
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        if not done:  # out_dir as it was: the folders this call made go too
            for made_folder in made_folders:
                with suppress(OSError):
                    made_folder.rmdir()
    return {"files": files, "frames": count, "card": card, "hemisphere": hemisphere, "radius": radius,
            "centre": centre.tolist(),
            "views": [{"cell": [column, row], "direction": towards.tolist()} for column, row, towards in views]}
