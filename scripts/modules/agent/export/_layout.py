# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The bpy stubs leave attributes and UV maps untyped.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
A mesh's faces laid out on one picture, none on another, for drawing its materials onto: quickly, and the same for the
same mesh each time. The mesh's own UV map where that does already, else flat pieces cut where the surface turns away.
"""

from __future__ import annotations

import math
from collections.abc import Container, Sequence
from dataclasses import dataclass
from typing import Any, cast

import _agent
import bpy
import numpy as np
import numpy.typing as npt

from ..uv import place_islands

__all__ = ("Laid", "face_slots", "lay", "put_uvs", "width")

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]

_SMALLEST = 32
#: How much of the picture is taken to be covered when its size is chosen.
_COVERED = 0.6
#: Pixels between two pieces, and between those of a small picture.
_APART, _CLOSE = 4, 2
#: The most a piece is widened to make up for what of it lies slanted.
_WIDEN = 1.35
#: How many pixels wide a piece is at least: a narrower one can fall between them, and show as whatever was there.
_THINNEST = 2.0
#: How much more finely small things are drawn, at the most.
_CLOSER = 4.0
#: Of a piece seen from one side, no more than a little may lie so slanted (the cosine).
_SLANTED = 0.35
#: The way, of the six along the axes, that stands for a piece's own.
_WHOLE = 6
#: How often a piece that lies over itself is cut in two.
_CUTS = 5
_MAP = "Agent Layout"

#: For the six ways a face can look (+X, -X, +Y, -Y, +Z, -Z): which way is right on the picture, and which is up.
_RIGHT = np.array([[0, 1, 0], [0, -1, 0], [-1, 0, 0], [1, 0, 0], [1, 0, 0], [-1, 0, 0]], dtype=np.float64)
_UP = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 1, 0], [0, 1, 0]], dtype=np.float64)
#: Where a face looks as much one way as another the first wins, and not the noise in its last bits.
_FIRST = np.array([1.0, 0.999, 0.998])


@dataclass
class Laid:
    """Where the faces' corners lie on the picture."""

    #: Every corner's place, 0 to 1; what lies elsewhere is nought.
    uv: npt.NDArray[np.float32]
    #: Which corners those are.
    corners: npt.NDArray[np.bool_]
    #: How wide and high the picture is.
    size: int
    #: Whether it is the mesh's own UV map.
    own: bool
    #: How many pixels of the density asked for each one stands for: over 1 where the picture could not be wide enough.
    coarse: float


def _read(items: Any, name: str, width: int = 1, kind: type = np.float64) -> npt.NDArray[Any]:
    out = np.empty(len(items) * width, dtype=np.float32 if kind is np.float64 else np.int32)
    items.foreach_get(name, out)
    values = out.astype(kind)
    return values.reshape(-1, width) if width > 1 else values


def face_slots(mesh: bpy.types.Mesh) -> Ints:
    """The material slot each face shows."""
    return np.clip(_read(mesh.polygons, "material_index", kind=np.int64), 0, max(len(mesh.materials) - 1, 0))


def put_uvs(layer: Any, uv: npt.NDArray[np.float32], corners: npt.NDArray[np.bool_] | None = None) -> None:
    """``uv`` into a UV map, or only what lies at ``corners``."""
    if corners is not None and not corners.all():
        was = np.empty(2 * len(corners), dtype=np.float32)
        layer.uv.foreach_get("vector", was)
        uv = np.where(corners[:, None], uv, was.reshape(-1, 2))
    layer.uv.foreach_set("vector", np.ascontiguousarray(uv, dtype=np.float32).ravel())


def _density(area: float, density: float) -> float:
    """Pixels per metre for something of ``area`` square metres: small things are looked at from closer up."""
    return density * min(max(1.0 / math.sqrt(max(area, 1e-12)), 1.0), _CLOSER)


def width(area: float, density: float) -> float:
    """How many pixels wide a picture for ``area`` square metres should be."""
    return _density(area, density) * math.sqrt(max(area, 1e-12) / _COVERED)


def _size(area: float, density: float, most: int) -> int:
    """The same, as wide as pictures are made."""
    wanted = width(area, density)
    return int(np.clip(2 ** round(math.log2(max(wanted, 1.0))), min(_SMALLEST, most), most))


def lay(mesh: bpy.types.Mesh, slots: Container[int], scale: Sequence[float], density: float, most: int) -> Laid:
    """
    The faces of the material ``slots`` of ``mesh`` laid out.

    :param scale: How large the mesh is shown, along its axes.
    :param density: Pixels per metre, as far as ``most`` allows; more for what is smaller than a metre.
    :param most: The most pixels the picture is wide.
    :raises ValueError: For more pieces than fit.
    """
    shown = face_slots(mesh)
    faces = np.isin(shown, [slot for slot in range(max(len(mesh.materials), 1)) if slot in slots])
    totals = _read(mesh.polygons, "loop_total", kind=np.int64)
    of_face = np.repeat(np.arange(len(totals)), totals)
    corners = faces[of_face]
    if not faces.any():  # a material that the mesh has room for and no face wears
        return Laid(np.zeros((len(of_face), 2), dtype=np.float32), corners, min(_SMALLEST, most), own=False, coarse=1.0)
    of_vertex = _read(mesh.loops, "vertex_index", kind=np.int64)
    points = (_read(mesh.vertices, "co", 3) * np.abs(np.asarray(scale, dtype=np.float64)))[of_vertex]
    crossed = _crossed(points, totals)
    areas = 0.5 * np.linalg.norm(crossed, axis=1)
    area = float(areas[faces].sum())
    own = _own(mesh, bool(faces.all()))
    if own is not None:
        uv, covered = own
        size = _size(area * _COVERED / covered, density, most)
        got = size * math.sqrt(covered / max(area, 1e-12))
        return Laid(uv, corners, size, own=True, coarse=(_density(area, density) / got) ** 2)
    uv64, counts, order = _pieces(mesh, points, crossed, areas, totals, of_face, of_vertex, faces)
    size, wanted = _size(area, density, most), _density(area, density)
    while True:
        apart = _APART if size >= 512 else _CLOSE
        placed = place_islands(uv64, counts, apart / size)
        if size >= most or (placed is not None and placed[0] * size > 0.6 * wanted):
            break
        size *= 2
    if placed is not None:
        wider = _widened(uv64, counts, _THINNEST / (placed[0] * size))
        if wider is not None:
            placed = place_islands(wider, counts, apart / size) or placed
    if placed is None:
        placed = place_islands(uv64, counts, 0.0)
    if placed is None:
        raise ValueError(f"{mesh.name!r} has more loose pieces than fit on a picture")
    out = np.zeros((len(corners), 2), dtype=np.float32)
    out[order] = placed[1]
    return Laid(np.clip(out, 0.0, 1.0), corners, size, own=False,
                coarse=(wanted / max(placed[0] * size, 1e-9)) ** 2)


def _widened(points: Floats, counts: Ints, least: float) -> Floats | None:
    """The pieces with those that are narrower than ``least`` made as wide, whichever way they lie; None if none is."""
    whose = np.repeat(np.arange(len(counts)), counts)

    def mean(values: Floats) -> Floats:
        return np.bincount(whose, weights=values, minlength=len(counts)) / counts

    middle = np.column_stack((mean(points[:, 0]), mean(points[:, 1])))
    x, y = (points - middle[whose]).T
    angle = 0.5 * np.arctan2(2.0 * mean(x * y), mean(x * x) - mean(y * y))
    across = np.column_stack((-np.sin(angle), np.cos(angle)))
    off = x * across[whose, 0] + y * across[whose, 1]
    begins = np.cumsum(counts) - counts
    width = np.maximum.reduceat(off, begins) - np.minimum.reduceat(off, begins)
    factor = np.where((width < least) & (width > 1e-9), least / np.maximum(width, 1e-9), 1.0)
    if (factor == 1.0).all():
        return None
    return points + (off * (factor[whose] - 1.0))[:, None] * across[whose]


def _crossed(points: Floats, totals: Ints) -> Floats:
    """Each face's normal, twice as long as the face is large."""
    ends = np.cumsum(totals)
    begins = ends - totals
    following = np.arange(len(points)) + 1
    following[ends - 1] = begins
    middle = np.repeat(np.add.reduceat(points, begins, axis=0) / totals[:, None], totals, axis=0)
    return np.add.reduceat(np.cross(points - middle, points[following] - middle), begins, axis=0)


def _own(mesh: bpy.types.Mesh, every: bool) -> tuple[npt.NDArray[np.float32], float] | None:
    """The mesh's own UV map and how much of the picture it covers, where all its faces lie on that apart."""
    layer = next((each for each in mesh.uv_layers if each.active_render), None)
    if layer is None or not every:
        return None
    of: dict[str, Any] = _agent.mesh_health(mesh, uv_map=layer.name, self_intersections=False)["uv"]
    if of["overlapping_faces"] or of["out_of_bounds_faces"] or of["zero_area_faces"]:
        return None
    uv = np.empty(2 * len(mesh.loops), dtype=np.float32)
    layer.uv.foreach_get("vector", uv)
    uv = uv.reshape(-1, 2)
    flat = np.column_stack((uv.astype(np.float64), np.zeros(len(uv))))
    covered = 0.5 * float(np.abs(_crossed(flat, _read(mesh.polygons, "loop_total", kind=np.int64))[:, 2]).sum())
    return (uv, covered) if covered > 0.25 else None


def _pieces(mesh: bpy.types.Mesh, points: Floats, crossed: Floats, areas: Floats, totals: Ints, of_face: Ints,
            of_vertex: Ints, faces: npt.NDArray[np.bool_]) -> tuple[Floats, Ints, Ints]:
    """The faces as flat pieces in metres: their corners' places piece after piece, how many each piece has, and which
    corners those are."""
    normals = crossed / np.maximum(2.0 * areas, 1e-30)[:, None]
    axis = np.argmax(np.abs(normals) * _FIRST, axis=1)
    way = 2 * axis + (normals[np.arange(len(axis)), axis] < 0.0)
    # What can be seen from one side as a whole, such as a hill, is one piece.
    none = np.zeros(len(faces), dtype=np.int64)
    kept, part_of = np.unique(_joined(mesh, points, none, none, of_face, faces), return_inverse=True)
    if len(kept) < int(faces.sum()):
        _looks, plain = _looking(crossed[faces], normals[faces], areas[faces], part_of, len(kept))
        way[faces] = np.where(plain[part_of], _WHOLE, way[faces])
    begins = np.cumsum(totals) - totals
    following = np.arange(len(points)) + 1
    following[begins + totals - 1] = begins
    to_vertex = of_vertex[following]
    cut = np.zeros(len(faces), dtype=np.int64)
    turn = 0
    while True:
        kept, piece_of = np.unique(_joined(mesh, points, way, cut, of_face, faces), return_inverse=True)
        laid, order, whose, looks = _flat(points, crossed, normals, areas, way, of_face, faces, piece_of, len(kept))
        counts = np.bincount(whose, minlength=len(kept))
        folded = _folded(laid, order, whose, counts, of_vertex, to_vertex, following)
        if turn > _CUTS or not folded.any():
            return laid, counts, order
        # A piece that lies over itself is cut where it is half as deep; one that still does after a few, into its faces.
        number = np.flatnonzero(faces)
        deep = np.einsum("ij,ij->i", points[begins[number]], looks[piece_of])
        least, most = np.full(len(kept), np.inf), np.full(len(kept), -np.inf)
        np.minimum.at(least, piece_of, deep)
        np.maximum.at(most, piece_of, deep)
        apart = np.arange(len(number)) if turn == _CUTS else deep > 0.5 * (least + most)[piece_of]
        cut *= len(number) if turn == _CUTS else 2
        cut[number] += np.where(folded[piece_of], apart, 0)
        turn += 1


def _joined(mesh: bpy.types.Mesh, points: Floats, way: Ints, cut: Ints, of_face: Ints,
            faces: npt.NDArray[np.bool_]) -> Ints:
    """A number for each of ``faces``, the same for those that hang together, look the same ``way`` and are not cut."""
    # Such neighbours have the same places at the edge they share, and any others are far apart.
    far = 4.0 * float(np.abs(points).max(initial=1.0))
    way_of = way[of_face] % _WHOLE
    flat = np.column_stack((np.einsum("ij,ij->i", points, _RIGHT[way_of]) + far * cut[of_face],
                            np.einsum("ij,ij->i", points, _UP[way_of]) + far * (way_of + 8.0 * ~faces[of_face])))
    layer = cast(Any, mesh.uv_layers).new(name=_MAP, do_init=False)
    if layer is None:
        raise ValueError(f"{mesh.name!r} has no room for another UV map")
    name = str(layer.name)
    try:
        put_uvs(layer, flat.astype(np.float32))
        return np.frombuffer(_agent.uv_islands(mesh, name), dtype=np.int32).astype(np.int64)[faces]
    finally:
        mesh.uv_layers.remove(mesh.uv_layers[name])


def _flat(points: Floats, crossed: Floats, normals: Floats, areas: Floats, way: Ints, of_face: Ints,
          faces: npt.NDArray[np.bool_], piece_of: Ints, many: int) -> tuple[Floats, Ints, Ints, Floats]:
    """Each piece looked at along its own mean normal, where every face of it can be seen from there: the places of its
    corners, which corners those are, whose each is, and which way each piece looks."""
    number = np.full(len(faces), -1, dtype=np.int64)
    number[faces] = piece_of
    mean, plain = _looking(crossed[faces], normals[faces], areas[faces], piece_of, many)
    first = np.zeros(many, dtype=np.int64)
    first[piece_of] = way[faces] % _WHOLE
    signs = np.zeros((many, 3))
    signs[np.arange(many), first // 2] = 1.0 - 2.0 * (first % 2)
    looks = np.where(plain[:, None], mean, signs)
    up = np.where((np.abs(looks[:, 2]) > 0.7)[:, None], (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    up = up - looks * np.einsum("ij,ij->i", up, looks)[:, None]
    up /= np.maximum(np.linalg.norm(up, axis=1), 1e-30)[:, None]
    right = np.cross(up, looks)
    of_corner = number[of_face]
    order = np.argsort(of_corner, kind="stable")[int((of_corner < 0).sum()):]
    whose = of_corner[order]
    laid = np.column_stack((np.einsum("ij,ij->i", points[order], right[whose]),
                            np.einsum("ij,ij->i", points[order], up[whose])))
    # Curved ones get room for what of them lies slanted.
    seen = np.bincount(piece_of, weights=areas[faces] * np.maximum(
        np.einsum("ij,ij->i", normals[faces], looks[piece_of]), 0.0), minlength=many)
    whole = np.bincount(piece_of, weights=areas[faces], minlength=many)
    laid *= np.clip(np.sqrt(whole / np.maximum(seen, 1e-30)), 1.0, _WIDEN)[whose, None]
    return laid, order, whose, looks


def _looking(crossed: Floats, normals: Floats, areas: Floats, piece_of: Ints,
             many: int) -> tuple[Floats, npt.NDArray[np.bool_]]:
    """Which way each of ``many`` pieces looks on the whole, and whether all of it can be seen well from there."""
    mean = np.stack([np.bincount(piece_of, weights=crossed[:, each], minlength=many) for each in range(3)], 1)
    mean /= np.maximum(np.linalg.norm(mean, axis=1), 1e-30)[:, None]
    seen = np.where(areas > 1e-12, np.einsum("ij,ij->i", normals, mean[piece_of]), 1.0)
    least = np.ones(many)
    np.minimum.at(least, piece_of, seen)
    slanted = np.bincount(piece_of, weights=areas * (seen < _SLANTED), minlength=many)
    whole = np.bincount(piece_of, weights=areas, minlength=many)
    return mean, (least > 0.02) & (slanted <= 0.01 * whole)


def _folded(laid: Floats, order: Ints, whose: Ints, counts: Ints, of_vertex: Ints, to_vertex: Ints,
            following: Ints) -> npt.NDArray[np.bool_]:
    """Which pieces lie over themselves: those whose border, all of their faces looking up, crosses itself."""
    many = int(of_vertex.max(initial=0)) + 1
    begin, end = of_vertex[order], to_vertex[order]
    _names, edge = np.unique(np.minimum(begin, end) * many + np.maximum(begin, end), return_inverse=True)
    _names, edge = np.unique(whose * len(order) + edge, return_inverse=True)
    border = np.bincount(edge)[edge] == 1
    at = np.empty((len(of_vertex), 2))
    at[order] = laid
    offsets = np.concatenate(([0], np.cumsum(np.bincount(whose[border], minlength=len(counts))))).astype(np.int32)
    crossing = _agent.uv_borders_cross(np.ascontiguousarray(laid[border]), np.ascontiguousarray(
        at[following[order[border]]]), offsets)
    return np.frombuffer(crossing, dtype=np.uint8) != 0
