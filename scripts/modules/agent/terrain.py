# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Terrain, as in Gaea or World Machine: fractal heightfields, hydraulic and thermal erosion, masks
for texturing and scattering (slope, flow, deposition, erosion, talus, curvature, aspect,
height), 16-bit heightmaps with the numbers Unreal and Unity need to import them at the right
size, terrain meshes and Poisson-disc scattering.

A ``Heightfield`` is a grid of heights in metres, rows from south (-Y) to north (+Y), columns
from west (-X) to east (+X), ``cell_size`` metres apart, centred on the origin.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import _agent
import bpy
import numpy as np
import numpy.typing as npt

from ._numbers import as_float, finite, number, real, shown, whole
from ._result import returns
from .export.checks import TARGETS
from .export.engines import EXPORT_SETTINGS, to_engine
from .export.layout import _write  # pyright: ignore[reportPrivateUsage] (its all-or-nothing writes)
from .parts import check_name, stamp
from .texture._png import write_png

__all__ = (
    "ENGINES",
    "KINDS",
    "MASKS",
    "POINTS_FORMAT",
    "UE_LANDSCAPE_SIZES",
    "UNITY_SIZES",
    "Heightfield",
    "erode",
    "export_heightmap",
    "export_masks",
    "export_points",
    "flow_map",
    "generate",
    "masks",
    "scatter",
    "terrace",
    "to_mesh",
)

#: Terrain shapes ``generate`` makes.
KINDS: tuple[str, ...] = ("MOUNTAINS", "ALPINE", "HILLS", "DUNES", "PLATEAU", "CANYON", "BADLANDS", "VOLCANO",
                          "ISLANDS", "COAST")
#: Masks ``masks`` makes, in the order ``to_mesh`` packs them into colour attributes.
MASKS: tuple[str, ...] = ("slope", "flow", "deposition", "erosion", "talus", "curvature", "aspect", "height")
#: Heightmap targets of ``export_heightmap``.
ENGINES: tuple[str, ...] = ("UE5", "UNITY", "RAW16")
#: Unreal's recommended landscape sizes (vertices per side), from its landscape technical guide.
UE_LANDSCAPE_SIZES: tuple[int, ...] = (505, 1009, 2017, 4033, 8129)
#: Unity's heightmap resolutions (2^n + 1).
UNITY_SIZES: tuple[int, ...] = (33, 65, 129, 257, 513, 1025, 2049, 4097)

# Default relief of each kind, as shares of the field's longer side (lowest, highest): median slopes
# near those of real terrain of the kind (mountains about 28 degrees; dune slip faces about 31). A
# kind with a sea starts below 0, its sea level.
_RELIEF = {"MOUNTAINS": (0.0, 0.10), "ALPINE": (0.0, 0.20), "HILLS": (0.0, 0.06), "DUNES": (0.0, 0.012),
           "PLATEAU": (0.0, 0.08), "CANYON": (0.0, 0.12), "BADLANDS": (0.0, 0.05), "VOLCANO": (0.0, 0.18),
           "ISLANDS": (-0.03, 0.09), "COAST": (-0.025, 0.09)}
#: The kinds with a sea: its shore is this share of the way up their shapes.
_SHORE = {kind: -low / (high - low) for kind, (low, high) in _RELIEF.items() if low < 0.0}
_MAX_SIDE = 16384
_MAX_CELLS = 1 << 26  # as the native kernels: a float32 field of 256 MiB
_MAX_GENERATE_SIDE = 8192  # generate() works on a square tile of the longer side
_MAX_MESH_VERTICES = 1 << 24
_MAX_CANDIDATES = 10_000_000
_HYDRAULIC_KEYS = frozenset((
    "droplets", "max_steps", "inertia", "capacity", "min_slope", "erode", "deposit", "evaporate", "gravity",
    "friction", "radius"))
_THERMAL_KEYS = frozenset(("talus_angle", "iterations", "strength"))
_GENERATOR = "agent.terrain.export_heightmap"

F32 = npt.NDArray[np.float32]


@dataclass(frozen=True, eq=False)
class Heightfield:
    """
    Heights in metres (``data``, rows south to north, columns west to east) ``cell_size`` metres
    apart. The field spans ``(width - 1) * cell_size`` by ``(height - 1) * cell_size`` metres,
    centred on the origin. ``data`` is a read-only float32 copy of the heights given.
    """

    data: F32
    cell_size: float = 1.0

    def __post_init__(self) -> None:
        shape = np.shape(self.data)  # checked before copying
        if len(shape) != 2 or min(shape) < 2 or max(shape) > _MAX_SIDE or shape[0] * shape[1] > _MAX_CELLS:
            raise ValueError(f"data must be a 2D grid of 2 to {_MAX_SIDE} cells a side and at most {_MAX_CELLS} "
                             f"cells, not shape {shape}")
        data = np.array(self.data, dtype=np.float32, order="C")
        if not np.isfinite(data).all():
            raise ValueError("heights must be finite")
        if not (finite(self.cell_size) and self.cell_size > 0.0):
            raise ValueError(f"cell_size must be a positive number of metres, not {shown(self.cell_size)}")
        data.flags.writeable = False
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "cell_size", float(self.cell_size))

    @property
    def width(self) -> int:
        """Cells west to east."""
        return int(self.data.shape[1])

    @property
    def height(self) -> int:
        """Cells south to north."""
        return int(self.data.shape[0])

    @property
    def extent(self) -> tuple[float, float]:
        """Metres from the west edge to the east edge, and from the south edge to the north."""
        return (self.width - 1) * self.cell_size, (self.height - 1) * self.cell_size

    @property
    def height_range(self) -> tuple[float, float]:
        """The lowest and highest height."""
        return float(self.data.min()), float(self.data.max())


# --------------------------------------------------------------------------------------------
# Generation


def _noise(side: int, scale: int, seed: int) -> F32:
    """One octave of tiling gradient noise, ``scale`` cells across, in about 0..1."""
    raw = _agent.tex_noise(side, side, kind="PERLIN", scale=scale, octaves=1, seed=seed & 0x7FFFFFFF)
    return np.frombuffer(raw, dtype=np.float32).reshape(side, side)


def _octave_scales(side: int, base: int, octaves: int) -> list[int]:
    """Lattice scales of up to ``octaves`` octaves, stopping before cells get under 2 pixels."""
    scales: list[int] = []
    scale = base
    while len(scales) < octaves and scale <= max(side // 2, base):
        scales.append(scale)
        scale *= 2
    return scales


def _fbm(side: int, base: int, octaves: int, seed: int, roughness: float = 0.5) -> F32:
    total = np.zeros((side, side), dtype=np.float32)
    weight, norm = 1.0, 0.0
    for i, scale in enumerate(_octave_scales(side, base, octaves)):
        total += np.float32(weight) * _noise(side, scale, seed * 7919 + i)
        norm += weight
        weight *= roughness
    return total / np.float32(norm)


def _ridged(side: int, base: int, octaves: int, seed: int) -> F32:
    """Ridged multifractal (Musgrave): sharp crests, detail where the crests are."""
    total = np.zeros((side, side), dtype=np.float32)
    previous = np.ones((side, side), dtype=np.float32)
    amplitude = 1.0
    norm = 0.0
    for i, scale in enumerate(_octave_scales(side, base, octaves)):
        ridge = (1.0 - np.abs(2.0 * _noise(side, scale, seed * 7919 + 101 + i) - 1.0)) ** 2
        ridge *= previous
        previous = np.clip(ridge * 2.0, 0.0, 1.0)
        total += np.float32(amplitude) * ridge
        norm += amplitude
        amplitude *= 0.5
    return total / np.float32(norm)


def _smoothstep(edge0: float, edge1: float, x: npt.NDArray[np.floating[Any]]) -> F32:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _normalised(values: npt.NDArray[np.floating[Any]]) -> F32:
    """``values`` stretched to 0..1 as float32 (all 0 when they are all the same)."""
    low, high = float(values.min()), float(values.max())
    if high - low < 1e-12:
        return np.zeros(values.shape, dtype=np.float32)
    return ((values - low) / (high - low)).astype(np.float32)


def _sample_wrapped(field: F32, x: F32, y: F32) -> F32:
    """Bilinear samples of a tiling field at pixel coordinates (wrapping)."""
    side_y, side_x = field.shape
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    x0 %= side_x
    y0 %= side_y
    x1 = (x0 + 1) % side_x
    y1 = (y0 + 1) % side_y
    top = field[y0, x0] * (1.0 - fx) + field[y0, x1] * fx
    bottom = field[y1, x0] * (1.0 - fx) + field[y1, x1] * fx
    return (top * (1.0 - fy) + bottom * fy).astype(np.float32)


def _unit_grid(side: int) -> tuple[F32, F32]:
    """Each cell's x and y over the tile, 0 to 1."""
    line = np.linspace(0.0, 1.0, side, dtype=np.float32)
    return np.broadcast_to(line[None, :], (side, side)), np.broadcast_to(line[:, None], (side, side))


def _shored(elevation: F32, kind: str) -> F32:
    """A shape of land (``elevation`` above 0) and sea bed (below), its shore at ``_SHORE``."""
    shore = np.float32(_SHORE[kind])
    top, bottom = max(float(elevation.max()), 1e-6), max(float(-elevation.min()), 1e-6)
    return np.where(elevation > 0.0, shore + elevation / np.float32(top) * (1.0 - shore),
                    shore + elevation / np.float32(bottom) * shore).astype(np.float32)


def _near(mask: npt.NDArray[np.bool_], reach: float) -> F32:
    """How near each cell is to the mask: 1 on it, 0 from ``reach`` cells away."""
    pad = math.ceil(reach) + 1  # the distance is measured across the image's edges as well
    padded = np.pad(mask, pad).astype(np.float32)
    height, width = padded.shape
    distance = np.frombuffer(_agent.tex_distance(padded, width, height, max_distance=reach),
                             dtype=np.float32).reshape(padded.shape)[pad:-pad, pad:-pad]
    return np.clip(1.0 - distance / np.float32(reach), 0.0, 1.0)


def _canyon(side: int, octaves: int, seed: int) -> F32:
    """A tableland falling a little to the south, cut by the canyons its own drainage makes: a
    trunk down to the floor in stepped walls, side canyons narrower and less deep."""
    _, y = _unit_grid(side)
    table = _normalised(_fbm(side, 2, octaves, seed, roughness=0.55))
    drained = _agent.terrain_drainage(table * np.float32(0.35) + y, side, side)
    area = np.frombuffer(drained["area"], dtype=np.float32).reshape(side, side) / np.float32(side * side)
    # Winding rims, and walls less even than the distance to the water.
    ragged = 0.55 + 0.9 * _normalised(_fbm(side, 6, octaves, seed + 21))
    cut = np.zeros((side, side), dtype=np.float32)
    for least, reach, depth in ((0.1, 0.075, 1.0), (0.03, 0.05, 0.75), (0.01, 0.03, 0.45)):
        channel = area >= least
        if channel.any():
            near = np.clip(_near(channel, reach * side) * ragged * 1.25, 0.0, 1.0)
            cut = np.maximum(cut, np.float32(depth) * _smoothstep(0.0, 0.85, near))
    # Hard beds stand as cliffs, soft ones as slopes.
    beds = 5.0
    level = (1.0 - cut) * np.float32(beds)
    whole_beds = np.floor(level)
    stepped = (whole_beds + _smoothstep(0.35, 0.8, level - whole_beds)) / np.float32(beds)
    walls = 0.35 * (1.0 - cut) + 0.65 * stepped
    return _normalised(0.8 * walls + 0.1 * y + 0.08 * table + 0.02 * _fbm(side, 16, octaves, seed + 22))


def _volcano(side: int, octaves: int, seed: int) -> F32:
    """A cone in the middle, steeper toward its crater, its flanks cut by gullies running down."""
    x, y = _unit_grid(side)
    dx, dy = 2.0 * x - 1.0, 2.0 * y - 1.0
    bent = 1.0 + 0.35 * (_fbm(side, 2, 4, seed) - 0.5)
    radius = np.hypot(dx, dy) * bent
    rim = 0.13
    down = np.clip((radius - rim) / (0.97 - rim), 0.0, 1.0)
    cone = (1.0 - down) ** 2.0
    # The gullies' noise is drawn out down the slope: around the cone in one axis, down it in the other.
    turn = np.arctan2(dy, dx) / np.float32(2.0 * math.pi)
    streaks = _sample_wrapped(_ridged(side, 12, octaves, seed + 31), (turn * side).astype(np.float32),
                              (radius * 0.12 * side).astype(np.float32))
    gullies = streaks * down * (1.0 - down) ** 1.5
    inside = np.clip(1.0 - radius / rim, 0.0, 1.0)
    crater = 0.3 * (1.0 - (1.0 - inside) ** 2) * (0.85 + 0.3 * _fbm(side, 6, octaves, seed + 32))
    plain = 0.07 * _normalised(_fbm(side, 3, octaves, seed + 33, roughness=0.45))
    return _normalised(cone - 0.35 * gullies - crater + plain)


def _shape(kind: str, side: int, octaves: int, seed: int) -> F32:
    """The terrain's shape in 0..1 on a ``side`` x ``side`` tile."""
    if kind == "ALPINE":
        # Ranges with sharp crests between broad glacial valleys: the lowest ground flattened,
        # the walls steepening up from it, the detail growing with the height.
        ranges = _normalised(_ridged(side, 2, octaves, seed) + 0.35 * _fbm(side, 2, octaves, seed + 1))
        floor = 0.24
        lifted = np.maximum(ranges - np.float32(floor), 0.0) / np.float32(1.0 - floor)
        crags = _ridged(side, 6, octaves, seed + 41)
        return _normalised(0.12 * np.minimum(ranges, np.float32(floor)) / np.float32(floor)
                           + lifted ** 1.25 * (0.72 + 0.4 * crags))
    if kind == "CANYON":
        return _canyon(side, octaves, seed)
    if kind == "VOLCANO":
        return _volcano(side, octaves, seed)
    if kind == "BADLANDS":
        # Bare hills cut by gullies at every size, their beds showing as steps.
        hills = _normalised(_fbm(side, 3, octaves, seed))
        cut = _normalised(np.sqrt(np.abs(2.0 * _fbm(side, 7, octaves, seed + 51) - 1.0)))
        body = _normalised(hills * (0.45 + 0.55 * cut))
        level = body * np.float32(9.0)
        beds = (np.floor(level) + _smoothstep(0.3, 0.9, level - np.floor(level))) / np.float32(9.0)
        return _normalised(0.55 * body + 0.45 * beds)
    if kind == "ISLANDS":
        x, y = _unit_grid(side)
        rim = _smoothstep(0.55, 1.0, np.maximum(np.abs(2.0 * x - 1.0), np.abs(2.0 * y - 1.0)))
        broad = _normalised(0.8 * _fbm(side, 3, octaves, seed, roughness=0.45)
                            + 0.2 * _ridged(side, 4, octaves, seed + 61))
        elevation = broad - np.float32(max(float(np.percentile(broad, 62.0)), 0.3)) - 0.6 * rim
        peaks = 0.45 + 0.55 * _ridged(side, 5, octaves, seed + 62)
        return _shored(np.where(elevation > 0.0, np.maximum(elevation, 0.0) ** 1.35 * peaks, elevation), kind)
    if kind == "COAST":
        # The sea to the south; bays and headlands, cliffs along some of the shore, hills inland.
        _, y = _unit_grid(side)
        inland = y - 0.4 + 0.8 * (_fbm(side, 2, octaves, seed) - 0.5)
        cliffs = _smoothstep(0.5, 0.62, _normalised(_fbm(side, 3, 3, seed + 71)))
        hills = 0.35 + 0.65 * _normalised(_ridged(side, 3, octaves, seed + 72))
        land = 1.1 * np.maximum(inland, 0.0) ** 1.3 * hills + 0.16 * cliffs * _smoothstep(0.0, 0.035, inland)
        return _shored(np.where(inland > 0.0, land, inland), kind)
    if kind == "MOUNTAINS":
        return _normalised(0.75 * _ridged(side, 3, octaves, seed) + 0.25 * _fbm(side, 2, octaves, seed + 1))
    if kind == "HILLS":
        return _normalised(_fbm(side, 2, octaves, seed, roughness=0.45))
    if kind == "DUNES":
        # Crests across the wind (+X), bent by low noise: gentle windward slopes, steep slip faces.
        x = np.broadcast_to(np.arange(side, dtype=np.float32)[None, :], (side, side))
        bend = _fbm(side, 2, 3, seed + 2)
        crests = 12.0
        phase = np.mod(x / np.float32(side) * crests + 3.0 * bend, 1.0)
        profile = np.where(phase < 0.75, phase / 0.75, (1.0 - phase) / 0.25).astype(np.float32)
        swell = 0.5 + 0.5 * _normalised(_fbm(side, 2, 4, seed + 3))
        return _normalised(profile * swell + 0.15 * _fbm(side, 8, octaves, seed + 4))
    # PLATEAU: mesas with cliffs, terraced, with a little detail.
    base = _normalised(_fbm(side, 3, octaves, seed))
    mesas = _smoothstep(0.45, 0.55, base)
    steps = 4.0
    level = base * np.float32(steps)
    terraces = (np.floor(level) + _smoothstep(0.85, 1.0, level - np.floor(level))) / np.float32(steps)
    return _normalised(0.6 * mesas + 0.4 * terraces + 0.05 * _fbm(side, 16, octaves, seed + 5))


def generate(
    size: int | tuple[int, int],
    *,
    cell_size: float = 1.0,
    kind: str = "MOUNTAINS",
    height_range: tuple[float, float] | None = None,
    octaves: int = 8,
    warp: float = 0.0,
    seed: int = 0,
) -> Heightfield:
    """
    A fractal heightfield. The shapes come from tiling noise, so a square field tiles too
    (``CANYON`` does not, and ``COAST`` only from west to east).

    :param size: Cells a side, or (west-east, south-north) cells.
    :param cell_size: Metres between cells.
    :param kind: ``MOUNTAINS`` (ridged multifractal: sharp crests), ``ALPINE`` (high ranges
        between broad glacial valleys), ``HILLS`` (smooth fBm), ``DUNES`` (asymmetric crests
        across a wind along +X), ``PLATEAU`` (terraced mesas), ``CANYON`` (a tableland cut by a
        branching canyon that falls to the south, its walls in steps), ``BADLANDS`` (bare hills
        cut by gullies), ``VOLCANO`` (a cone with a crater), ``ISLANDS`` (an archipelago, sea all
        round) or ``COAST`` (bays, headlands and cliffs, the sea to the south).
    :param height_range: The lowest and highest height, in metres: the field spans exactly this.
        By default from 0 to a relief suited to the kind and the field's size, as a share of the
        longer side: ``MOUNTAINS`` 10%, ``ALPINE`` 20%, ``HILLS`` 6%, ``DUNES`` 1.2%, ``PLATEAU``
        8%, ``CANYON`` 12%, ``BADLANDS`` 5%, ``VOLCANO`` 18% (slopes like real terrain of the
        kind); ``ISLANDS`` from -3% to 9% and ``COAST`` from -2.5% to 9%, their sea level at 0
        (in any range with 0 inside it). The shapes keep their proportions, so a higher relief at
        the same size is steeper all over.
    :param octaves: Detail layers, each at twice the frequency (1 to 12; fewer on small fields).
    :param warp: Domain warp, as a share of the field's size (0 to 0.5): bends the features
        like rock folded by tectonics.
    :param seed: Random seed: the same seed gives the same field.
    :raises ValueError: For an unknown kind, or a size, range, octave count or warp out of range.
    """
    width, height = (size, size) if isinstance(size, int) else size
    if not (2 <= width <= _MAX_GENERATE_SIDE and 2 <= height <= _MAX_GENERATE_SIDE):
        raise ValueError(f"size must be 2 to {_MAX_GENERATE_SIDE} cells a side, not {width} x {height} (the noise "
                         "is made on a square tile of the longer side); for a bigger field, resample one")
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r} (kinds: {', '.join(KINDS)})")
    if not (finite(cell_size) and cell_size > 0.0):
        raise ValueError(f"cell_size must be a positive number of metres, not {shown(cell_size)}")
    if height_range is None:
        across = (max(width, height) - 1) * cell_size
        height_range = (_RELIEF[kind][0] * across, _RELIEF[kind][1] * across)
    low, high = (as_float(v) for v in height_range)
    if not (finite(low) and finite(high) and high >= low):
        raise ValueError(f"height_range must be finite, lowest first, not {height_range}")
    if not 1 <= octaves <= 12:
        raise ValueError(f"octaves must be 1 to 12, not {octaves}")
    if not (finite(warp) and 0.0 <= warp <= 0.5):
        raise ValueError(f"warp must be 0 to 0.5, not {shown(warp)}")
    side = max(width, height)
    shape = _shape(kind, side, octaves, seed)
    shore = _SHORE.get(kind)
    if warp > 0.0:
        grid_y, grid_x = np.mgrid[0:side, 0:side].astype(np.float32)
        amount = np.float32(warp * side * 2.0)
        dx = (_fbm(side, 2, 3, seed + 11) - 0.5) * amount
        dy = (_fbm(side, 2, 3, seed + 12) - 0.5) * amount
        shape = _sample_wrapped(shape, grid_x + dx, grid_y + dy)
        if shore is None:
            shape = _normalised(shape)
    shape = shape[:height, :width]
    if shore is not None and low < 0.0 < high and float(shape.min()) < shore < float(shape.max()):
        # What the crop left of the land and of the sea bed, each over its own part of the range.
        level = np.float32(-low / (high - low))
        land = (shape - shore) / np.float32(float(shape.max()) - shore)
        bed = (shape - shore) / np.float32(shore - float(shape.min()))
        shape = np.where(shape > shore, level + land * (1.0 - level), level + bed * level).astype(np.float32)
    shape = _normalised(shape)
    data = np.float32(low) + shape * np.float32(high - low)
    return Heightfield(data, cell_size)


# --------------------------------------------------------------------------------------------
# Erosion and masks


def _settings(value: Mapping[str, Any] | bool, allowed: frozenset[str], arg: str) -> dict[str, Any] | None:
    if value is False:
        return None
    if value is True:
        return {}
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"{arg}: unknown setting {unknown[0]!r} (settings: {', '.join(sorted(allowed))})")
    return dict(value)


def erode(
    hf: Heightfield,
    *,
    hydraulic: Mapping[str, Any] | bool = True,
    thermal: Mapping[str, Any] | bool = True,
    passes: int = 1,
    seed: int = 0,
) -> tuple[Heightfield, dict[str, npt.NDArray[np.float32]]]:
    """
    Erode a heightfield: each pass runs droplet hydraulic erosion (``_agent.terrain_hydraulic``:
    rain carves gullies and drops sediment where it slows) and then thermal erosion
    (``_agent.terrain_thermal``: scree slides off slopes past the talus angle). The outermost
    ring of cells is the base level, where water and its sediment leave.

    :param hydraulic: True for the defaults, False to skip, or settings of
        ``_agent.terrain_hydraulic`` (``droplets``, ``max_steps``, ``inertia``, ``capacity``,
        ``min_slope``, ``erode``, ``deposit``, ``evaporate``, ``gravity``, ``friction``,
        ``radius``).
    :param thermal: True for the defaults, False to skip, or settings of
        ``_agent.terrain_thermal`` (``talus_angle``, ``iterations``, ``strength``).
    :param passes: How many times to run both (1 to 100).
    :param seed: Random seed (each pass uses the next one).
    :return: The eroded field (``hf`` is unchanged) and maps summed over the passes, each H x W
        float32: ``flow`` (rain water that passed over each cell), ``erosion``, ``deposition``
        and ``talus`` (metres taken, laid down by water, and laid down by sliding), and
        ``sediment_left`` (a 0-d array: metres of height, summed over cells, carried off the
        map).
    :raises ValueError: For an unknown setting, a setting out of range or ``passes`` out of range.
    """
    hydraulic_settings = _settings(hydraulic, _HYDRAULIC_KEYS, "hydraulic")
    thermal_settings = _settings(thermal, _THERMAL_KEYS, "thermal")
    if not 1 <= passes <= 100:
        raise ValueError(f"passes must be 1 to 100, not {passes}")
    heights = hf.data.copy()
    shape = heights.shape
    maps = {name: np.zeros(shape, dtype=np.float32) for name in ("flow", "erosion", "deposition", "talus")}
    left = 0.0
    for index in range(passes):
        if hydraulic_settings is not None:
            result = _agent.terrain_hydraulic(heights, hf.width, hf.height, cell_size=hf.cell_size,
                                              seed=seed + index, **hydraulic_settings)
            for name in ("flow", "erosion", "deposition"):
                maps[name] += np.frombuffer(result[name], dtype=np.float32).reshape(shape)
            left += float(result["sediment_left"])
        if thermal_settings is not None:
            result = _agent.terrain_thermal(heights, hf.width, hf.height, cell_size=hf.cell_size,
                                            **thermal_settings)
            maps["talus"] += np.frombuffer(result["talus"], dtype=np.float32).reshape(shape)
    out: dict[str, npt.NDArray[np.float32]] = dict(maps)
    out["sediment_left"] = np.array(left, dtype=np.float32)
    return Heightfield(heights, hf.cell_size), out


def _robust_unit(values: F32) -> F32:
    """``values`` over their 99th percentile of the non-zero ones, clipped to 0..1."""
    positive = values[values > 0.0]
    if positive.size == 0:
        return np.zeros_like(values, dtype=np.float32)
    top = float(np.percentile(positive, 99.0))
    return np.clip(values / np.float32(top if top > 0.0 else 1.0), 0.0, 1.0).astype(np.float32)


@returns(*MASKS)
def masks(
    hf: Heightfield,
    eroded_maps: Mapping[str, npt.ArrayLike] | None = None,
    *,
    flow_exponent: float = 4.0,
) -> dict[str, F32]:
    """
    Masks for texturing and scattering, each H x W float32 in 0..1:

    - ``slope``: the slope's angle over 90 degrees (0 flat, 0.5 at 45 degrees).
    - ``flow``: where water gathers: the area draining through each cell (depressions filled;
      ``_agent.terrain_flow`` with ``flow_exponent``: water shared among lower neighbours, so
      it spreads over open slopes and gathers in valleys, or 0 for D8), on a log scale from one
      cell (0) to the whole field (1). Rivers are near 1.
    - ``deposition``, ``erosion``, ``talus``: the maps of the same names from ``erode``, over
      their 99th percentile (0 everywhere without ``eroded_maps``).
    - ``curvature``: 0.5 where flat or evenly sloped, toward 1 on convex ground (ridges,
      crests) and toward 0 on concave ground (valleys, gullies), scaled by the 99th percentile.
    - ``aspect``: the direction the slope faces, clockwise from north (+Y) over 360 degrees
      (0 north, 0.25 east, 0.5 south, 0.75 west); 0 on flat ground.
    - ``height``: from the lowest point (0) to the highest (1).

    :raises ValueError: If a map's shape is not the field's, or ``flow_exponent`` is outside
        0 to 20.
    """
    shape = hf.data.shape
    eroded: dict[str, F32] = {}
    for name in ("deposition", "erosion", "talus"):
        if eroded_maps is not None and name in eroded_maps:
            values = np.asarray(eroded_maps[name], dtype=np.float32)
            if values.shape != shape:
                raise ValueError(f"eroded map {name!r} has shape {values.shape}, not the field's {shape}")
            eroded[name] = values
    result: dict[str, F32] = {}
    # Flow first (it checks the exponent), then the rest in float32 to keep big fields in memory.
    area = np.frombuffer(_agent.terrain_flow(hf.data, hf.width, hf.height, exponent=flow_exponent),
                         dtype=np.float32).reshape(shape)
    result["flow"] = np.clip(np.log(area) / np.float32(math.log(hf.width * hf.height)), 0.0, 1.0).astype(np.float32)
    del area
    for name in ("deposition", "erosion", "talus"):
        result[name] = _robust_unit(eroded[name]) if name in eroded else np.zeros(shape, dtype=np.float32)
    cell = np.float32(hf.cell_size)
    grad_y, grad_x = np.gradient(hf.data, cell)
    steepness = np.hypot(grad_x, grad_y)
    result["slope"] = (np.degrees(np.arctan(steepness)) / np.float32(90.0)).astype(np.float32)
    facing = np.mod(np.arctan2(-grad_x, -grad_y), np.float32(2.0 * math.pi)) / np.float32(2.0 * math.pi)
    result["aspect"] = np.where(steepness > 0.0, facing, np.float32(0.0)).astype(np.float32)
    del facing, steepness
    laplacian = np.gradient(grad_x, cell, axis=1)
    laplacian += np.gradient(grad_y, cell, axis=0)
    del grad_x, grad_y
    # Below this, curvature is the float32 rounding of the heights (planes would come out noisy).
    noise = 1e-5 * max(float(np.abs(hf.data).max()), 1e-6) / hf.cell_size ** 2
    spread = max(float(np.percentile(np.abs(laplacian), 99.0)), noise)
    result["curvature"] = np.clip(0.5 - laplacian / np.float32(2.0 * spread), 0.0, 1.0).astype(np.float32)
    del laplacian
    result["height"] = _normalised(hf.data)
    return {name: result[name] for name in MASKS}


# --------------------------------------------------------------------------------------------
# Stylized shapes and flow


def _field(hf: object) -> Heightfield:
    if not isinstance(hf, Heightfield):
        raise TypeError(f"hf must be a Heightfield, not {shown(hf)}")
    return hf


def terrace(hf: Heightfield, *, steps: int = 8, sharpness: float = 0.7) -> Heightfield:
    """
    Stepped cliffs, as stylized terrain draws them: the field's height range cut into ``steps``
    levels, each a flat tread rising into a steep riser up to the next. Within a step, a height a
    share f of the way up becomes f ** (1 / (1 - ``sharpness``)) of the way: sharpness 0 keeps
    the field as it is, near 1 the risers turn to walls. Heights keep their order and range.

    :param steps: Levels, 1 to 1024.
    :param sharpness: 0 (no change) to below 1 (sheer risers).
    :return: A new field (``hf`` is unchanged).
    :raises TypeError: If ``hf`` is not a ``Heightfield``.
    :raises ValueError: For ``steps`` or ``sharpness`` out of range.
    """
    field = _field(hf)
    count = whole(steps, "steps", low=1, high=1024)
    sharp = number(sharpness, "sharpness", low=0.0, high=1.0)
    if sharp >= 1.0:
        raise ValueError("sharpness must be below 1 (1 would make the risers vertical walls)")
    low, high = field.height_range
    if high <= low:
        return Heightfield(field.data, field.cell_size)
    share = (field.data.astype(np.float64) - low) / (high - low) * count
    level = np.clip(np.floor(share), 0.0, count - 1.0)
    within = np.clip(share - level, 0.0, 1.0) ** (1.0 / (1.0 - sharp))
    stepped = low + (level + within) / count * (high - low)
    return Heightfield(stepped.astype(np.float32), field.cell_size)


#: The least share of ``flow_map``'s unit vectors pointing down the slope.
_DOWNHILL = 0.1
#: How many cells into a flat (a filled hollow) ``flow_map`` carries the flow around it.
_FLAT_REACH = 256
#: The 8 neighbours (row, column offsets) ``flow_map`` shares water among.
_NEIGHBOURS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def _box_blur(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """A 3 x 3 box blur of an H x W x C array, edges repeated."""
    padded = np.pad(values, ((1, 1), (1, 1), (0, 0)), mode="edge")
    height, width = values.shape[:2]
    out = np.zeros_like(values)
    for dy in range(3):
        for dx in range(3):
            out += padded[dy:dy + height, dx:dx + width]
    return out / 9.0


def _unit_or_zero(vectors: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    length = np.linalg.norm(vectors, axis=2, keepdims=True)
    return np.where(length > 1e-12, vectors / np.maximum(length, 1e-12), 0.0)


def flow_map(hf: Heightfield, eroded_maps: Mapping[str, npt.ArrayLike] | None = None, *,
             smoothing: int = 2) -> npt.NDArray[np.float32]:
    """
    Where water runs on the field, for flow-map shaders: an H x W x 2 float32 array of unit
    vectors (x east, y north), each the sum of the directions to the cell's lower neighbours,
    weighted by the drop per metre to each and the square root of the water passing through it,
    so the flow runs downhill and, where water gathers, along the stream. Then blurred
    ``smoothing`` times (3 x 3) and made unit again; flats (filled hollows) take the flow around
    them (up to 256 cells in). Last, a vector the blur turned across or up the slope turns back
    until a tenth of it points down the slope. Cells on ground flat all around are (0, 0).

    :param eroded_maps: ``erode``'s maps: their ``flow`` (where the droplets ran) is the water
        passing each cell. Without it, the area draining through each cell (``masks``' flow,
        before its log scale).
    :param smoothing: Blur passes, 0 to 16.
    :raises TypeError: If ``hf`` is not a ``Heightfield`` or ``eroded_maps`` not a mapping.
    :raises ValueError: If the maps' ``flow`` is not the field's shape, or ``smoothing`` is out
        of range.
    """
    field = _field(hf)
    passes = whole(smoothing, "smoothing", low=0, high=16)
    shape = field.data.shape
    if eroded_maps is not None and not isinstance(cast(object, eroded_maps), Mapping):
        raise TypeError(f"eroded_maps must be erode's maps (a mapping), not {shown(eroded_maps)}")
    if eroded_maps is not None and "flow" in eroded_maps:
        try:
            water = np.asarray(eroded_maps["flow"], dtype=np.float64)
        except (TypeError, ValueError):
            raise ValueError(f"eroded_maps['flow'] must be a grid of numbers (erode's flow map), not "
                             f"{shown(eroded_maps['flow'])}") from None
        if water.shape != shape:
            raise ValueError(f"eroded_maps['flow'] has shape {water.shape}, not the field's {shape}")
        if not np.isfinite(water).all():
            raise ValueError("eroded_maps['flow'] must be finite")
        water = np.maximum(water, 0.0)
    else:
        water = np.frombuffer(_agent.terrain_flow(field.data, field.width, field.height),
                              dtype=np.float32).reshape(shape).astype(np.float64)
    heights = field.data.astype(np.float64)
    # Edges extended along their slope, so water at the rim keeps running off the map.
    padded = np.pad(heights, 1, mode="reflect", reflect_type="odd")
    passing = np.sqrt(np.pad(water, 1, mode="edge"))
    height, width = shape
    vectors = np.zeros((height, width, 2))
    for dy, dx in _NEIGHBOURS:
        distance = field.cell_size * math.hypot(dx, dy)
        lower = padded[1 + dy:1 + dy + height, 1 + dx:1 + dx + width]
        weight = np.maximum(heights - lower, 0.0) / distance * passing[1 + dy:1 + dy + height, 1 + dx:1 + dx + width]
        vectors[..., 0] += weight * (dx / math.hypot(dx, dy))
        vectors[..., 1] += weight * (dy / math.hypot(dx, dy))
    flow = _unit_or_zero(vectors)
    for _ in range(passes):
        flow = _unit_or_zero(_box_blur(flow))
    # Flats: the flow around them, blurred in a cell a pass (up to _FLAT_REACH cells deep).
    empty = np.linalg.norm(flow, axis=2) == 0.0
    for _ in range(_FLAT_REACH):
        if not empty.any():
            break
        grown = _unit_or_zero(_box_blur(flow))
        filled = empty & (np.linalg.norm(grown, axis=2) > 0.0)
        if not filled.any():
            break
        flow[filled] = grown[filled]
        empty &= ~filled
    # Never uphill: where the blur leaves the flow less than _DOWNHILL down the slope (central
    # differences), it turns toward the slope until it is.
    grad_y, grad_x = np.gradient(heights, field.cell_size)
    slope = np.stack((-grad_x, -grad_y), axis=2)
    steep = np.linalg.norm(slope, axis=2, keepdims=True)
    down = slope / np.maximum(steep, 1e-12)
    short = np.maximum(_DOWNHILL - np.sum(flow * down, axis=2, keepdims=True), 0.0)
    moved = (steep > 1e-9) & (np.linalg.norm(flow, axis=2, keepdims=True) > 0.0)
    flow = np.where(moved, _unit_or_zero(flow + short * down), flow)
    return flow.astype(np.float32)


# --------------------------------------------------------------------------------------------
# Export


def _resample_axis(data: F32, count: int, axis: int) -> F32:
    """Linear resampling along one axis to ``count`` samples, the first and last kept exactly."""
    size = data.shape[axis]
    if size == count:
        return data
    position = np.linspace(0.0, size - 1.0, count)
    start = np.minimum(np.floor(position).astype(np.int64), size - 2)
    shape = [1, 1]
    shape[axis] = count
    t = (position - start).astype(np.float32).reshape(shape)
    return np.take(data, start, axis=axis) * (1.0 - t) + np.take(data, start + 1, axis=axis) * t


def _resample(data: F32, width: int, height: int) -> F32:
    """Bilinear resampling that keeps the corners where they are (the field's extent)."""
    return _resample_axis(_resample_axis(data, width, 1), height, 0)


def _nearest(sizes: Sequence[int], value: int) -> int:
    """The size nearest ``value`` (the larger one on a tie)."""
    return min(sizes, key=lambda s: (abs(s - value), -s))


def _target_size(hf: Heightfield, engine: str, resample_to: int | tuple[int, int] | None) -> tuple[int, int]:
    wanted = (hf.width, hf.height) if resample_to is None else (
        (resample_to, resample_to) if isinstance(resample_to, int) else resample_to)
    if engine == "UE5":
        return _nearest(UE_LANDSCAPE_SIZES, wanted[0]), _nearest(UE_LANDSCAPE_SIZES, wanted[1])
    if engine == "UNITY":
        side = _nearest(UNITY_SIZES, max(wanted))  # Unity heightmaps are square
        return side, side
    if not (2 <= wanted[0] <= _MAX_SIDE and 2 <= wanted[1] <= _MAX_SIDE and wanted[0] * wanted[1] <= _MAX_CELLS):
        raise ValueError(f"resample_to must be 2 to {_MAX_SIDE} cells a side and at most {_MAX_CELLS} cells, "
                         f"not {wanted}")
    return wanted


@returns("generator", "engine", "file", "format", "width", "height", "rows", "height_min_m",
          "height_max_m", "cell_size_m", "extent_m", optional=("ue", "unity"))
def export_heightmap(
    hf: Heightfield,
    path: str | Path,
    *,
    engine: str = "UE5",
    resample_to: int | tuple[int, int] | None = None,
    span: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """
    Write a 16-bit heightmap, lowest height 0 and highest 65535, and beside it (``.json``) a
    manifest of how to import it at the right size and height. Resampling keeps the field's
    extent, so the cell size changes with the size.

    - ``UE5``: a 16-bit greyscale PNG, rows north first, each side snapped to the nearest of
      ``UE_LANDSCAPE_SIZES``. The manifest's ``ue`` entry has the landscape's scale and
      location in centimetres (Unreal: Z up, X forward, Y = Blender's -Y): X and Y scale are the
      cell size, Z scale is ``range_cm / 512 * 65536 / 65535`` (Unreal maps 65536 levels over
      512 x the Z scale), and the location centres the landscape on the origin with level 32768
      where Unreal puts it, so heights come back exactly.
    - ``UNITY``: 16-bit little-endian raw (Unity's "Windows" byte order), rows south first
      (Unity's "Flip Vertically" off), square, snapped to the nearest of ``UNITY_SIZES``. The
      manifest's ``unity`` entry has the heightmap resolution and the terrain's size and
      position in metres (Y up).
    - ``RAW16``: 16-bit little-endian raw, rows north first (as an image), no snapping.

    The engines' importers are not run here; the numbers follow their documentation.

    :param path: The file to write (the manifest goes to the same path with ``.json``).
    :param resample_to: Cells a side, or (west-east, south-north); snapped for UE5 and Unity.
    :param span: The heights (m) of level 0 and level 65535, which must hold the field's; None: its lowest and
        highest. The same span for a changed field keeps the landscape's scale in the engine.
    :return: The manifest: ``generator``, ``engine``, ``file``, ``format``, ``width``,
        ``height``, ``rows``, ``height_min_m``, ``height_max_m``, ``cell_size_m``, ``extent_m``,
        and ``ue`` (UE5) or ``unity`` (UNITY): the import settings.
    :raises ValueError: For an unknown engine or a size out of range.
    """
    if engine not in ENGINES:
        raise ValueError(f"unknown engine {engine!r} (engines: {', '.join(ENGINES)})")
    width, height = _target_size(hf, engine, resample_to)
    data = _resample(hf.data, width, height)
    low, high = float(data.min()), float(data.max())
    if span is not None:
        if not (finite(span[0]) and finite(span[1]) and span[0] <= low and span[1] >= high and span[1] > span[0]):
            raise ValueError(f"span must hold the field's heights, {low:.6g} to {high:.6g} m, not {span[0]} to {span[1]}")
        low, high = float(span[0]), float(span[1])
    relief = high - low
    unit = (data - np.float32(low)) / np.float32(relief) if relief > 0.0 else np.zeros(data.shape, dtype=np.float32)
    extent_x, extent_y = hf.extent
    cell = (extent_x / (width - 1), extent_y / (height - 1))
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if engine == "UE5":
        _ = write_png(target, unit, bit_depth=16)  # bottom row first in, north row first out
        rows = "north first"
    else:
        levels = np.rint(unit * 65535.0).astype("<u2")
        if engine == "RAW16":
            levels = levels[::-1]
        target.write_bytes(np.ascontiguousarray(levels).tobytes())
        rows = "south first" if engine == "UNITY" else "north first"
    manifest: dict[str, Any] = {
        "generator": _GENERATOR,
        "engine": engine,
        "file": target.name,
        "format": "PNG16" if engine == "UE5" else "R16",
        "width": width,
        "height": height,
        "rows": rows,
        "height_min_m": low,
        "height_max_m": high,
        "cell_size_m": list(cell),
        "extent_m": [extent_x, extent_y],
    }
    if engine == "UE5":
        range_cm = max(relief * 100.0, 1e-3)  # a flat field still needs a valid scale
        scale_z = range_cm / 512.0 * 65536.0 / 65535.0
        manifest["ue"] = {
            "scale": [cell[0] * 100.0, cell[1] * 100.0, scale_z],
            "location": [-extent_x * 50.0, -extent_y * 50.0, low * 100.0 + 32768.0 * scale_z / 128.0],
            "z_formula": "z_cm = location_z + (level - 32768) * scale_z / 128",
        }
    elif engine == "UNITY":
        manifest["unity"] = {
            "heightmap_resolution": width,
            "size": [extent_x, max(relief, 1e-3), extent_y],  # a flat field still needs a valid size
            "position": [-extent_x / 2.0, low, -extent_y / 2.0],
            "byte_order": "Windows (little-endian)",
            "flip_vertically": False,
        }
    target.with_suffix(".json").write_text(json.dumps(manifest, indent=2))
    return manifest


@returns(dynamic=True)
def export_masks(masks: Mapping[str, npt.ArrayLike], out_dir: str | Path, *, bit_depth: int = 16) -> dict[str, Path]:
    """
    Write each mask (H x W, 0..1, rows south first) to ``<out_dir>/<name>.png``, greyscale.

    :return: Mask name to the file written.
    :raises ValueError: For a mask that is not 2D, has values outside 0..1, or a bad name.
    """
    folder = Path(out_dir)
    written: dict[str, Path] = {}
    for name, values in masks.items():
        array = np.asarray(values, dtype=np.float32)
        if array.ndim != 2:
            raise ValueError(f"mask {name!r} must be 2D, not shape {array.shape}")
        if not (np.isfinite(array).all() and float(array.min()) >= 0.0 and float(array.max()) <= 1.0):
            raise ValueError(f"mask {name!r} must hold values from 0 to 1")
        stem = bpy.path.clean_name(name)
        if not name or stem != name:
            raise ValueError(f"mask name {name!r} must be letters, digits and _ only")
        written[name] = write_png(folder / f"{stem}.png", array, bit_depth=bit_depth)
    return written


#: The format ``export_points`` writes.
POINTS_FORMAT = "AGENT_POINTS"

_ATTRIBUTE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _column(name: str, values: object, count: int) -> list[float] | list[str]:
    """``values`` of attribute ``name`` as ``count`` numbers or ``count`` strings, else an error naming it."""
    if isinstance(values, (str, bytes)) or not isinstance(values, (Sequence, np.ndarray)):
        raise TypeError(f"attribute {name} must be a list of {count} values, not {shown(values)}")
    items = list(cast(Sequence[object], values))
    if len(items) != count:
        raise ValueError(f"attribute {name} has {len(items)} values for {count} points")
    if all(isinstance(item, str) for item in items):
        return [str(item) for item in items]
    if all(real(item) for item in items):
        numbers = [as_float(cast(float, item)) for item in items]
        if not all(finite(value) for value in numbers):
            raise ValueError(f"attribute {name} must hold finite numbers")
        return numbers
    raise ValueError(f"attribute {name} must hold only numbers or only strings")


@returns("format", "target", "units", "count", "points", "attributes", "filepath", nested={"units": ("per_meter",)})
def export_points(points: npt.ArrayLike, filepath: str, *, target: str = "UE5",
                  attributes: Mapping[str, Sequence[float | str]] | None = None) -> dict[str, Any]:
    """
    Write points for an engine, in its axes and units (``export.to_engine``): ``AGENT_POINTS``
    JSON, such as ``scatter``'s points for foliage and props, which Unreal's Agent JSON PCG node
    reads into points with attributes. The file is JSON:

    - "format": ``"AGENT_POINTS"``; "target": ``UE5``, ``UNITY`` or ``GODOT``; "units":
      {"per_meter"} (engine units in a metre).
    - "count": the number of points; "points": each [x, y, z] in the engine.
    - "attributes": {name: one value per point, in the points' order}.
    - "filepath": where it was written.

    :param points: N x 3 positions in Blender's world (metres, Z up), as ``scatter`` returns them.
    :param filepath: The ``.json`` file to write (its folder is made; a file there is replaced;
        on failure nothing is left).
    :param target: ``UE5``, ``UNITY`` or ``GODOT``.
    :param attributes: Values by attribute name (letters, digits and ``_``, not starting with a
        digit): each N numbers or N strings. Unreal's node gives every point a ``Kind``
        (``"point"`` unless the attributes name one, which must then be strings), which its
        graphs filter on.
    :return: What was written.
    :raises TypeError: For ``attributes`` that is not a mapping, or an attribute's values that
        are not a list.
    :raises ValueError: For points that are not N x 3 finite numbers (numbers written as text
        are refused, as Unreal's node refuses them; no points is an empty list or 0 x 3), a bad
        target or file path, a bad attribute name, an attribute with the wrong number or kind of
        values, or a ``Kind`` of numbers.
    """
    try:
        given = np.asarray(points)
    except (TypeError, ValueError) as error:
        raise ValueError(f"points must be N x 3 numbers, not {shown(points)}") from error
    if given.dtype.kind not in "iuf":
        # Text, even text of numbers, and booleans are refused: the node reads numbers only.
        raise ValueError(f"points must be N x 3 numbers, not {shown(points)}")
    array = given.astype(np.float64)
    if array.ndim == 1 and array.size == 0:
        array = array.reshape(0, 3)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"points must be N x 3 numbers, not shape {array.shape}")
    if not bool(np.isfinite(array).all()):
        raise ValueError("points must be finite")
    if not isinstance(cast(object, target), str) or target.upper() not in TARGETS:
        raise ValueError(f"target must be one of {', '.join(TARGETS)}, not {shown(target)}")
    target = target.upper()
    if not isinstance(cast(object, filepath), str) or not filepath.strip():
        raise ValueError(f"filepath must name a .json file, not {shown(filepath)}")
    path = Path(bpy.path.abspath(filepath))
    if path.suffix.lower() != ".json":
        raise ValueError(f"filepath must name a .json file, not {filepath!r}")
    count = len(array)
    columns: dict[str, list[float] | list[str]] = {}
    if attributes is not None:
        if not isinstance(cast(object, attributes), Mapping):
            raise TypeError(f"attributes must map names to values, not {shown(attributes)}")
        for name, values in attributes.items():
            if not isinstance(cast(object, name), str) or not _ATTRIBUTE_NAME.fullmatch(name):
                raise ValueError(f"attribute name {name!r} must be letters, digits and _, not starting with a digit")
            columns[name] = _column(name, values, count)
    kinds = columns.get("Kind")
    if kinds and not isinstance(kinds[0], str):
        raise ValueError("attribute Kind must be strings (Unreal's Agent JSON node filters on Kind)")
    result: dict[str, Any] = {
        "format": POINTS_FORMAT, "target": target,
        "units": {"per_meter": float(EXPORT_SETTINGS[target]["per_meter"])},
        "count": count, "points": (array @ to_engine(target).T).tolist(), "attributes": columns,
        "filepath": str(path),
    }
    _write([(path, json.dumps(result, indent=2))])
    return result


# --------------------------------------------------------------------------------------------
# Meshes and scattering


def _axis_samples(count: int, step: int) -> npt.NDArray[np.int64]:
    """Every ``step``-th index of ``count``, the last one always included."""
    indices = np.arange(0, count, step, dtype=np.int64)
    return indices if indices[-1] == count - 1 else np.append(indices, count - 1)


def to_mesh(
    hf: Heightfield,
    *,
    name: str = "Terrain",
    lod_step: int = 1,
    material_masks: bool = True,
    mask_values: Mapping[str, npt.ArrayLike] | None = None,
    part: str = "terrain",
) -> bpy.types.Object:
    """
    A grid mesh of the field, centred on the origin, linked to the scene, smooth shaded, with a
    ``UVMap`` running 0..1 across it (the same frame as the field's images and masks).

    :param lod_step: Keep every ``lod_step``-th row and column (and the last), for lower
        detail.
    :param material_masks: Store the masks (``mask_values``, or ``masks(hf)``) in two colour
        attributes, four per attribute in the order of ``MASKS``: ``terrain_masks_0`` (slope,
        flow, deposition, erosion) and ``terrain_masks_1`` (talus, curvature, aspect, height),
        for terrain materials to blend layers by. Neither becomes the active colour.
    :param part: The part (``agent.parts``) every face is in.
    :return: The object; its ``agent_terrain`` property records the cell size, the LOD step
        and the mask packing.
    :raises ValueError: For a ``lod_step`` under 1, a mesh of more than 2^24 vertices, or a part
        name that is not one.
    """
    own_part = check_name(part)
    if lod_step < 1:
        raise ValueError(f"lod_step must be at least 1, not {lod_step}")
    columns, rows = _axis_samples(hf.width, lod_step), _axis_samples(hf.height, lod_step)
    nx, ny = len(columns), len(rows)
    if nx * ny > _MAX_MESH_VERTICES:
        raise ValueError(f"{nx} x {ny} vertices is more than {_MAX_MESH_VERTICES}: raise lod_step")
    extent_x, extent_y = hf.extent
    grid_x = columns.astype(np.float64) * hf.cell_size - extent_x / 2.0
    grid_y = rows.astype(np.float64) * hf.cell_size - extent_y / 2.0
    co = np.empty((ny, nx, 3), dtype=np.float32)
    co[..., 0] = grid_x[None, :]
    co[..., 1] = grid_y[:, None]
    co[..., 2] = hf.data[np.ix_(rows, columns)]
    vertex = np.arange(nx * ny, dtype=np.int32).reshape(ny, nx)
    # Counter-clockwise from above: (i, j), (i, j+1), (i+1, j+1), (i+1, j) with j along x.
    quads = np.stack((vertex[:-1, :-1], vertex[:-1, 1:], vertex[1:, 1:], vertex[1:, :-1]), axis=-1).reshape(-1)
    faces = (nx - 1) * (ny - 1)
    mesh = bpy.data.meshes.new(name)
    try:
        mesh.vertices.add(nx * ny)
        mesh.vertices.foreach_set("co", co.reshape(-1))
        mesh.loops.add(faces * 4)
        mesh.loops.foreach_set("vertex_index", quads)
        mesh.polygons.add(faces)
        mesh.polygons.foreach_set("loop_start", np.arange(0, faces * 4, 4, dtype=np.int32))
        mesh.update(calc_edges=True)
        uv_layer = mesh.uv_layers.new(name="UVMap")
        assert uv_layer is not None
        uvs = np.empty((nx * ny, 2), dtype=np.float32)
        uvs[:, 0] = np.tile(columns / (hf.width - 1), ny)
        uvs[:, 1] = np.repeat(rows / (hf.height - 1), nx)
        uv_layer.uv.foreach_set("vector", uvs[quads].reshape(-1))
        info: dict[str, object] = {"cell_size": hf.cell_size, "lod_step": lod_step}
        if material_masks:
            values = masks(hf) if mask_values is None else {k: np.asarray(v, dtype=np.float32)
                                                           for k, v in mask_values.items()}
            packing: dict[str, list[str]] = {}
            for index in range(2):
                names = list(MASKS[index * 4:index * 4 + 4])
                rgba = np.zeros((ny, nx, 4), dtype=np.float32)
                for channel, mask_name in enumerate(names):
                    if mask_name in values:
                        grid = values[mask_name]
                        if grid.shape != hf.data.shape:
                            raise ValueError(f"mask {mask_name!r} has shape {grid.shape}, not the field's "
                                             f"{hf.data.shape}")
                        rgba[..., channel] = grid[np.ix_(rows, columns)]
                attribute = mesh.color_attributes.new(f"terrain_masks_{index}", 'FLOAT_COLOR', 'POINT')
                assert isinstance(attribute, bpy.types.FloatColorAttribute)
                attribute.data.foreach_set("color", rgba.reshape(-1))
                packing[attribute.name] = names
            # Data for materials, not colours to show or export (the first one added became both).
            mesh.color_attributes.active_color_name = ""
            mesh.color_attributes.default_color_name = ""
            info["masks"] = packing
        mesh.shade_smooth()
    except BaseException:
        bpy.data.meshes.remove(mesh)  # a refused mask leaves no orphan mesh behind
        raise
    obj = bpy.data.objects.new(name, mesh)
    scene = bpy.context.scene
    assert scene is not None
    scene.collection.objects.link(obj)
    try:
        _ = stamp(obj, own_part)
    except BaseException:
        bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)
        raise
    obj["agent_terrain"] = info
    return obj


def _bilinear(field: F32, column: npt.NDArray[np.float64], row: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Bilinear samples at fractional (column, row), clamped to the field."""
    height, width = field.shape
    c = np.clip(column, 0.0, width - 1.0)
    r = np.clip(row, 0.0, height - 1.0)
    c0 = np.minimum(np.floor(c).astype(np.int64), width - 2)
    r0 = np.minimum(np.floor(r).astype(np.int64), height - 2)
    fc, fr = c - c0, r - r0

    def at(rows: npt.NDArray[np.int64], columns: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
        return field[rows, columns].astype(np.float64)

    top = at(r0, c0) * (1.0 - fc) + at(r0, c0 + 1) * fc
    bottom = at(r0 + 1, c0) * (1.0 - fc) + at(r0 + 1, c0 + 1) * fc
    return top * (1.0 - fr) + bottom * fr


_SPACING_GRID_LIMIT = 1 << 24  # cells of a flat spacing grid; past it, a dict of the used ones


def _spaced(xs: list[float], ys: list[float], min_distance: float) -> npt.NDArray[np.int64]:
    """
    Indices of the points kept by dart throwing in order: each stays unless one already kept is
    closer than ``min_distance``. A grid of cells ``min_distance / sqrt(2)`` across holds at most
    one kept point each, so a test looks at the 5 x 5 cells around.
    """
    cell = min_distance / math.sqrt(2.0)
    limit = min_distance * min_distance
    x0, y0 = min(xs), min(ys)
    columns = int((max(xs) - x0) / cell) + 5
    rows = int((max(ys) - y0) / cell) + 5
    kept: list[int] = []
    if columns * rows <= _SPACING_GRID_LIMIT:
        # Flat lists (infinity: empty, never near) are several times faster than a dict here.
        grid_x = [math.inf] * (columns * rows)
        grid_y = [0.0] * (columns * rows)
        around = [ox + oy * columns for oy in range(-2, 3) for ox in range(-2, 3)]
        for index, (x, y) in enumerate(zip(xs, ys, strict=True)):
            here = int((x - x0) / cell) + 2 + (int((y - y0) / cell) + 2) * columns
            for offset in around:
                if (grid_x[here + offset] - x) ** 2 + (grid_y[here + offset] - y) ** 2 < limit:
                    break
            else:
                grid_x[here], grid_y[here] = x, y
                kept.append(index)
        return np.array(kept, dtype=np.int64)
    used: dict[tuple[int, int], tuple[float, float]] = {}
    for index, (x, y) in enumerate(zip(xs, ys, strict=True)):
        gx, gy = int((x - x0) / cell), int((y - y0) / cell)
        clear = all(
            (other := used.get((gx + ox, gy + oy))) is None or (other[0] - x) ** 2 + (other[1] - y) ** 2 >= limit
            for ox in range(-2, 3) for oy in range(-2, 3))
        if clear:
            used[(gx, gy)] = (x, y)
            kept.append(index)
    return np.array(kept, dtype=np.int64)


def scatter(
    hf: Heightfield,
    mask: npt.ArrayLike,
    *,
    density: float,
    min_distance: float = 0.0,
    seed: int = 0,
) -> npt.NDArray[np.float64]:
    """
    Points on the terrain, Poisson-disc spaced and weighted by a mask: candidates fall at
    ``density`` per square metre and each stays with the mask's value as its chance, unless it
    lands within ``min_distance`` of a point already kept. Where the mask is 1 and points are
    sparse, about ``density`` points per square metre stay; spacing keeps fewer when
    ``density`` is high for ``min_distance``.

    :param mask: H x W values in 0..1 (e.g. from ``masks``), the field's shape.
    :param density: Candidates per square metre.
    :param min_distance: Least distance between points, in metres, measured across the ground
        (in X and Y).
    :param seed: Random seed: the same seed gives the same points.
    :return: N x 3 world positions (X, Y and the terrain's height), in the frame of ``to_mesh``.
    :raises ValueError: For a mask of another shape or outside 0..1, or a density or distance
        out of range.
    """
    weights = np.asarray(mask, dtype=np.float32)
    if weights.shape != hf.data.shape:
        raise ValueError(f"mask has shape {weights.shape}, not the field's {hf.data.shape}")
    if not (np.isfinite(weights).all() and float(weights.min()) >= 0.0 and float(weights.max()) <= 1.0):
        raise ValueError("mask must hold values from 0 to 1")
    if not (finite(density) and density >= 0.0):
        raise ValueError(f"density must be a number of points per square metre, not {shown(density)}")
    if not (finite(min_distance) and min_distance >= 0.0):
        raise ValueError(f"min_distance must be a distance in metres, not {shown(min_distance)}")
    extent_x, extent_y = hf.extent
    expected = density * extent_x * extent_y
    if expected > _MAX_CANDIDATES:
        raise ValueError(f"density gives {expected:.0f} candidates, more than {_MAX_CANDIDATES}")
    count = round(expected)
    rng = np.random.default_rng(seed)
    column = rng.random(count) * (hf.width - 1)
    row = rng.random(count) * (hf.height - 1)
    keep = rng.random(count) < _bilinear(weights, column, row)
    column, row = column[keep], row[keep]
    x = column * hf.cell_size - extent_x / 2.0
    y = row * hf.cell_size - extent_y / 2.0
    if min_distance > 0.0 and len(x) > 1:
        chosen = _spaced(x.tolist(), y.tolist(), min_distance)
        column, row, x, y = column[chosen], row[chosen], x[chosen], y[chosen]
    z = _bilinear(hf.data, column, row)
    return np.stack((x, y, z), axis=1)
