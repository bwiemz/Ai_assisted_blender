# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The stubs give foreach_get/foreach_set an ndarray of unknown dtype:
# pyright: reportUnknownMemberType=false

"""
The hero's shape-key library: the keys of ``keys.json`` as shape keys of the base character
(:func:`agent.hero.base_character`), each a slider with a range, and an API to set them.

- :func:`build` makes the authored keys on a base character, or remakes them (keeping their values);
  the base's ``build_*`` keys (MPFB's targets) join the library as they are.
- :func:`set` sets slider values, clamping each to its range; :func:`get` reads them;
  :func:`ranges` lists every slider with its range.

Each entry of ``keys.json`` is ``{"name", "group", "region", "op", "vector", "pivot", "falloff",
"range": [min, max], "symmetry"}``:

- ``group``: one of :data:`GROUPS`.
- ``region``: what the key moves, with a weight that falls off softly (``falloff``, one of
  :data:`FALLOFFS`) to 0 at its edge:

  - ``{"landmarks": [...], "radius": [inner, outer]}``: within ``outer`` of the nearest landmark
    (of their mean with ``"center": "MEAN"``), fully within ``inner``;
  - ``{"parts": [...], "radius": [inner, outer]}``: within ``outer`` of the parts' vertices;
  - ``{"between": [[from], [to]]}``: from the mean of landmarks ``from`` (weight 0) to that of
    ``to`` (weight 1), measured along the line between them; beyond ``to``, everything moves fully;
  - any of them with ``"within": [parts]``: only the vertices of those parts;
  - either of the first two with ``"size": [landmark, landmark, metres]``: ``radius`` is for a
    character those two landmarks are ``metres`` apart on, and grows and shrinks with that
    distance (an anime head's eyes are larger than the base's).

- ``op`` (with ``vector``), the move at weight 1 and value 1: ``translate`` by ``[x, y, z]`` metres,
  or ``{"along": [from, to], "length": metres}``; ``scale`` by factors ``[x, y, z]`` about
  ``pivot``; ``rotate`` by a rotation vector in degrees about ``pivot``; ``normal_offset`` along
  each vertex's normal (averaged over a few edge rings, so a small bump moves as a whole instead of
  folding), times ``[x, y, z]`` metres per axis; ``stored`` for a key the base already has (no
  region, vector, pivot or falloff). ``pivot`` is the mean of landmarks, or ``"REGION"``, the
  region's weighted centre.
- ``symmetry`` (one of :data:`SYMMETRIES`): ``MIRROR`` moves both sides with one key, ``PAIR``
  makes keys ``<name>_L`` and ``<name>_R``, ``NONE`` makes the key as written. ``MIRROR`` and
  ``PAIR`` are written for the left side (+x), and the right side is its mirror image (which needs
  the base's exact mirror symmetry).

Lengths are for a :data:`BASE_HEIGHT` metre base and scale with the base's height. Landmarks are
the base's (``obj["agent_landmarks"]``), parts its parts (:mod:`agent.parts`). The keys shape the
rest mesh; the rig is not refitted, and lengths grow downward (as MPFB's ``build_legs`` does), so
a consumer re-grounds the feet.

Typical use::

    hero = agent.hero.base_character()
    obj = bpy.data.objects[hero["mesh"]]
    agent.hero.sliders.build(obj)["groups"]["eye"]     # ["eye_size", "eye_width", ...]
    agent.hero.sliders.set(obj, {"eye_size": 0.6, "jaw_taper": 2.0})["clamped"]  # {"jaw_taper": 2.0}
"""

from __future__ import annotations

__all__ = (
    "BASE_HEIGHT",
    "FALLOFFS",
    "GROUPS",
    "KEYS_FILE",
    "OPS",
    "SYMMETRIES",
    "build",
    "get",
    "ranges",
    "set",
)

import json
import math
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils.kdtree import KDTree

from .._hung import follow as _lines_follow
from .._lids import join as _lids_join
from .._numbers import number, shown
from .._result import returns
from ..checkpoint import transaction
from ..eyes import follow as _eye_follows
from ..eyes import of as _eyes_of
from ..parts import mask as _part_mask
from .base import (
    _landmarks_of,  # pyright: ignore[reportPrivateUsage]  (the hero modules' one landmark reader)
    _mesh_object,  # pyright: ignore[reportPrivateUsage]  (the hero modules' one mesh-object check)
)
from .proportions import as_made

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Mask = npt.NDArray[np.bool_]

#: The library: a list of key entries (see the module's description).
KEYS_FILE = Path(__file__).with_name("keys.json")
#: The base height, in metres, the library's lengths are written for.
BASE_HEIGHT = 1.65
#: The groups a key belongs to.
GROUPS: tuple[str, ...] = ("face", "eye", "brow", "nose", "mouth", "jaw", "cheek", "ear", "head", "neck", "torso",
                           "arm", "leg", "build")
#: The ways a key moves its region.
OPS: tuple[str, ...] = ("translate", "scale", "rotate", "normal_offset", "stored")
#: How a key covers the two sides.
SYMMETRIES: tuple[str, ...] = ("MIRROR", "PAIR", "NONE")
#: How a region's weight falls from 1 inside to 0 at its edge.
FALLOFFS: tuple[str, ...] = ("SMOOTH", "LINEAR")

_FIELDS = ("name", "group", "region", "op", "vector", "pivot", "falloff", "range", "symmetry")
_REGION_FIELDS = {"landmarks": ("landmarks", "center", "radius", "size", "within"),
                  "parts": ("parts", "radius", "size", "within"),
                  "between": ("between", "within")}
#: Furthest a vertex may be from its mirror twin, in metres for a BASE_HEIGHT base.
_MIRROR_GAP = 1e-4
_MIRROR = np.array((-1.0, 1.0, 1.0))
#: Where ``agent_sliders`` records the keys :func:`build` made, on the mesh.
_RECORD = "agent_sliders"
#: How many times ``normal_offset``'s normals are averaged with their edge neighbours'.
_NORMAL_ROUNDS = 4
#: Blender's shape key slider limits: each end within these, the range at least this wide.
_SLIDER_LIMITS, _SLIDER_WIDTH = (-10.0, 10.0), 0.001
#: The most bytes of a Blender name.
_NAME_BYTES = 63


@dataclass(frozen=True)
class _Entry:
    name: str
    group: str
    region: dict[str, Any] | None
    op: str
    vector: Any
    pivot: list[str] | str | None
    falloff: str | None
    low: float
    high: float
    symmetry: str

    @property
    def keys(self) -> tuple[str, ...]:
        return (f"{self.name}_L", f"{self.name}_R") if self.symmetry == "PAIR" else (self.name,)

    def landmarks(self) -> list[str]:
        """Every landmark the entry names."""
        found: list[str] = []
        region = self.region or {}
        for field in ("landmarks", "between"):
            value = region.get(field, [])
            found += [n for names in value for n in names] if field == "between" else value
        found += cast(list[str], region.get("size", []))[:2]
        if isinstance(self.vector, dict):
            found += cast(list[str], cast(dict[str, Any], self.vector)["along"])
        if isinstance(self.pivot, list):
            found += self.pivot
        return found


def _names(value: object, where: str, count: int | None = None) -> list[str]:
    if (not isinstance(value, list) or not value or not all(isinstance(n, str) for n in cast(list[object], value))
            or (count is not None and len(cast(list[object], value)) != count)):
        size = f"{count} " if count is not None else ""
        raise ValueError(f"{where} must be a list of {size}names, not {shown(cast(object, value))}")
    return cast(list[str], value)


def _numbers(value: object, where: str, count: int) -> list[float]:
    if not isinstance(value, list) or len(cast(list[object], value)) != count:
        raise ValueError(f"{where} must be a list of {count} numbers, not {shown(cast(object, value))}")
    return [number(item, where) for item in cast(list[object], value)]


def _check_region(region: object, where: str) -> dict[str, Any]:
    kinds = [kind for kind in _REGION_FIELDS if isinstance(region, dict) and kind in region]
    if len(kinds) != 1:
        raise ValueError(f"{where}: region must have one of landmarks, parts or between (see agent.hero.sliders), "
                         f"not {shown(cast(object, region))}")
    found = cast(dict[str, Any], region)
    extra = sorted(str(field) for field in found if field not in _REGION_FIELDS[kinds[0]])
    if extra:
        raise ValueError(f"{where}: region field {', '.join(extra)} is none a {kinds[0]} region takes "
                         f"({', '.join(_REGION_FIELDS[kinds[0]])})")
    if kinds[0] == "between":
        ends = [_names(names, f"{where}: region between")
                for names in _names_lists(found["between"], f"{where}: region between")]
        if {*ends[0]} == {*ends[1]}:  # (this module's set is the slider setter)
            raise ValueError(f"{where}: region between's ends are the same landmarks {shown(ends[0])}: they must "
                             "be two places")
    else:
        _ = _names(found[kinds[0]], f"{where}: region {kinds[0]}")
        inner, outer = _numbers(found.get("radius"), f"{where}: region radius", 2)
        if not 0.0 <= inner < outer:
            raise ValueError(f"{where}: region radius must be [inner, outer] with 0 <= inner < outer, not "
                             f"{shown(found['radius'])}")
        if "size" in found:
            size = cast(list[object], found["size"])
            if not isinstance(cast(object, size), list) or len(size) != 3:
                raise ValueError(f"{where}: region size must be [landmark, landmark, metres], not {shown(size)}")
            _ = _names(size[:2], f"{where}: region size", 2)
            _ = number(size[2], f"{where}: region size", low=0.0, above=True)
    if found.get("center", "MEAN") != "MEAN":
        raise ValueError(f"{where}: region center must be MEAN, not {shown(found['center'])}")
    if "within" in found:
        _ = _names(found["within"], f"{where}: region within")
    return found


def _names_lists(value: object, where: str) -> list[object]:
    if not isinstance(value, list) or len(cast(list[object], value)) != 2:
        raise ValueError(f"{where} must be [[from landmarks], [to landmarks]], not {shown(cast(object, value))}")
    return cast(list[object], value)


def _check_move(op: str, vector: object, pivot: object, where: str) -> None:
    if op == "translate" and isinstance(vector, dict):
        along = cast(dict[str, Any], vector)
        if sorted(along) != ["along", "length"]:
            raise ValueError(f"{where}: vector must be [x, y, z] or {{along, length}}, not "
                             f"{shown(cast(object, vector))}")
        ends = _names(along["along"], f"{where}: vector along", 2)
        if ends[0] == ends[1]:
            raise ValueError(f"{where}: vector along names {ends[0]!r} twice: it runs between two landmarks")
        if number(along["length"], f"{where}: vector length") == 0.0:
            raise ValueError(f"{where}: vector length must not be 0")
    else:
        values = _numbers(vector, f"{where}: vector", 3)
        rest = 1.0 if op == "scale" else 0.0
        if all(v == rest for v in values) or (op == "scale" and min(values) <= 0.0):
            raise ValueError(f"{where}: vector {shown(vector)} does not move anything (or scales by 0 or less)")
    if op in ("scale", "rotate"):
        if pivot != "REGION":
            _ = _names(pivot, f"{where}: pivot")
    elif pivot is not None:
        raise ValueError(f"{where}: pivot is for scale and rotate, not {op}")


def _entry(item: object, index: int) -> _Entry:
    where = f"{KEYS_FILE.name}[{index}]"
    if not isinstance(item, dict) or sorted(cast(dict[str, Any], item)) != sorted(_FIELDS):
        raise ValueError(f"{where} must be an object with exactly {', '.join(_FIELDS)}")
    data = cast(dict[str, Any], item)
    name = data["name"]
    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError(f"{where}: name must be an identifier, not {shown(name)}")
    where = f"{KEYS_FILE.name} {name}"
    for field, allowed in (("group", GROUPS), ("op", OPS), ("symmetry", SYMMETRIES)):
        if data[field] not in allowed:
            raise ValueError(f"{where}: {field} must be one of {', '.join(allowed)}, not {shown(data[field])}")
    longest = len(name.encode()) + (2 if data["symmetry"] == "PAIR" else 0)
    if longest > _NAME_BYTES:
        raise ValueError(f"{where}: name must fit Blender's {_NAME_BYTES} bytes (with _L or _R for a PAIR), not "
                         f"{longest} bytes")
    low, high = _numbers(data["range"], f"{where}: range", 2)
    if not low < high:
        raise ValueError(f"{where}: range must be [min, max] with min < max, not {shown(data['range'])}")
    if low < _SLIDER_LIMITS[0] or high > _SLIDER_LIMITS[1] or high - low < _SLIDER_WIDTH:
        raise ValueError(f"{where}: range must lie within [{_SLIDER_LIMITS[0]:g}, {_SLIDER_LIMITS[1]:g}] and be at "
                         f"least {_SLIDER_WIDTH:g} wide (Blender's slider limits), not {shown(data['range'])}")
    op = cast(str, data["op"])
    region: dict[str, Any] | None = None
    if op == "stored":
        if (data["region"], data["vector"], data["pivot"], data["falloff"], data["symmetry"]) != (
                None, None, None, None, "NONE"):
            raise ValueError(f"{where}: a stored key has no region, vector, pivot or falloff, and symmetry NONE")
    else:
        if data["falloff"] not in FALLOFFS:
            raise ValueError(f"{where}: falloff must be one of {', '.join(FALLOFFS)}, not {shown(data['falloff'])}")
        region = _check_region(data["region"], where)
        _check_move(op, data["vector"], data["pivot"], where)
    return _Entry(name=name, group=cast(str, data["group"]), region=region, op=op, vector=data["vector"],
                  pivot=cast(list[str] | str | None, data["pivot"]), falloff=cast(str | None, data["falloff"]), low=low,
                  high=high, symmetry=cast(str, data["symmetry"]))


@cache
def _library() -> tuple[_Entry, ...]:
    raw = cast(object, json.loads(KEYS_FILE.read_text(encoding="utf-8")))
    if not isinstance(raw, list):
        raise TypeError(f"{KEYS_FILE.name} must hold a list of keys")
    entries = tuple(_entry(item, index) for index, item in enumerate(cast(list[object], raw)))
    names = [name for entry in entries for name in entry.keys]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"{KEYS_FILE.name} names keys {', '.join(repeated)} more than once")
    return entries


@returns(dynamic=True)
def ranges() -> dict[str, tuple[float, float]]:
    """Every slider of the library (a ``PAIR`` key as its ``_L`` and ``_R``) with its range, in order."""
    return {name: (entry.low, entry.high) for entry in _library() for name in entry.keys}


def _normals(mesh: bpy.types.Mesh, co: Floats) -> Floats:
    """
    Vertex normals of ``mesh``'s faces at positions ``co``: area-weighted, then averaged with their
    edge neighbours' :data:`_NORMAL_ROUNDS` times.
    """
    starts = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_start", starts)
    totals = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_total", totals)
    corners = np.zeros(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", corners)
    following = np.arange(1, len(corners) + 1)
    following[starts + totals - 1] = starts
    # Newell's method: each face's corners' cross products sum to twice its area times its normal.
    crossed: Floats = np.cross(co[corners], co[corners[following]])
    face_of = np.repeat(np.arange(len(starts)), totals)
    faces = _gather(face_of, crossed, len(starts))
    normals = _unit(_gather(corners, faces[face_of], len(co)))
    edges = np.zeros(len(mesh.edges) * 2, dtype=np.int64)
    mesh.edges.foreach_get("vertices", edges)
    firsts, seconds = edges[0::2], edges[1::2]
    for _round in range(_NORMAL_ROUNDS):
        normals = _unit(normals + _gather(firsts, normals[seconds], len(co)) + _gather(seconds, normals[firsts], len(co)))
    return normals


def _gather(index: Ints, values: Floats, count: int) -> Floats:
    """Sum rows of ``values`` (n x 3) into ``count`` rows by ``index``."""
    sums: list[Floats] = [np.bincount(index, weights=values[:, axis], minlength=count) for axis in range(3)]
    return np.stack(sums, axis=1)


def _unit(vectors: Floats) -> Floats:
    lengths: Floats = np.linalg.norm(vectors, axis=1)
    return vectors / np.maximum(lengths, 1e-30)[:, None]


def _twins(obj: bpy.types.Object, co: Floats, scale: float) -> Ints:
    """Each vertex's mirror twin across x = 0."""
    tree = KDTree(len(co))
    for index, point in enumerate(co.tolist()):
        tree.insert(point, index)
    tree.balance()
    twin = np.zeros(len(co), dtype=np.int64)
    worst = 0.0
    for index, (x, y, z) in enumerate(co.tolist()):
        _point, found, gap = tree.find((-x, y, z))
        twin[index], worst = cast(int, found), max(worst, cast(float, gap))
    if worst > _MIRROR_GAP * scale or not np.array_equal(twin[twin], np.arange(len(co))):
        raise ValueError(f"obj: {obj.name!r} is not mirror-symmetric across x = 0 (a vertex is {worst:.3g} from the "
                         "nearest mirror image); MIRROR and PAIR keys need the base's symmetry")
    return twin


class _Body:
    """The rest shape the keys are measured on: Basis positions and normals, landmarks, twins and scale."""

    def __init__(self, obj: bpy.types.Object, co: Floats, marks: dict[str, int]) -> None:
        self.obj: bpy.types.Object = obj
        self.co: Floats = co
        self.marks: dict[str, int] = marks
        self.scale: float = float(np.ptp(co[:, 2])) / BASE_HEIGHT
        if not self.scale > 0.0:
            raise ValueError(f"obj: {obj.name!r} has no height")
        self.normals: Floats = _normals(cast(bpy.types.Mesh, obj.data), co)
        self.twin: Ints = _twins(obj, co, self.scale)
        self._masks: dict[str, Mask] = {}
        self._distances: dict[tuple[str, ...], Floats] = {}

    def point(self, names: list[str]) -> Floats:
        """The mean of landmarks ``names``."""
        return self.co[[self.marks[name] for name in names]].mean(axis=0)

    def inside(self, parts: list[str]) -> Mask:
        """The vertices of any of ``parts``."""
        found = np.zeros(len(self.co), dtype=np.bool_)
        for name in parts:
            if name not in self._masks:
                self._masks[name] = _part_mask(self.obj, name, domain="POINT")
            found |= self._masks[name]
        return found

    def distance_to(self, parts: list[str]) -> Floats:
        """Each vertex's distance to the nearest vertex of ``parts``."""
        key = tuple(parts)
        if key not in self._distances:
            core = self.inside(parts)
            tree = KDTree(int(core.sum()))
            for index in np.flatnonzero(core).tolist():
                tree.insert(self.co[index].tolist(), index)
            tree.balance()
            distance = np.zeros(len(self.co))
            for index in np.flatnonzero(~core).tolist():
                distance[index] = cast(float, tree.find(self.co[index].tolist())[2])
            self._distances[key] = distance
        return self._distances[key]


def _weights(entry: _Entry, body: _Body) -> Floats:
    """Each vertex's weight in ``entry``'s region (its left side's, for MIRROR and PAIR)."""
    region = cast(dict[str, Any], entry.region)
    if "between" in region:
        start, end = (body.point(names) for names in cast(list[list[str]], region["between"]))
        axis = end - start
        if not float(np.linalg.norm(axis)) > _MIRROR_GAP * body.scale:
            raise ValueError(f"{KEYS_FILE.name} {entry.name}: region between's ends meet on {body.obj.name!r}: its "
                             "landmarks are at one place")
        ramp: Floats = np.clip((body.co - start) @ axis / float(axis @ axis), 0.0, 1.0)
    else:
        if "parts" in region:
            distance = body.distance_to(cast(list[str], region["parts"]))
        else:
            names = cast(list[str], region["landmarks"])
            centres = (body.point(names)[None, :] if region.get("center") == "MEAN"
                       else body.co[[body.marks[name] for name in names]])
            distance = np.linalg.norm(body.co[:, None, :] - centres[None, :, :], axis=2).min(axis=1)
        unit = body.scale
        if "size" in region:
            first, second, usual = cast(tuple[str, str, float], tuple(cast(list[Any], region["size"])))
            unit = float(np.linalg.norm(body.point([first]) - body.point([second]))) / usual
        inner, outer = (float(r) * unit for r in cast(list[float], region["radius"]))
        ramp = np.clip((outer - distance) / (outer - inner), 0.0, 1.0)
    weights = ramp * ramp * (3.0 - 2.0 * ramp) if entry.falloff == "SMOOTH" else ramp
    if "within" in region:
        weights = weights * body.inside(cast(list[str], region["within"]))
    return weights


def _rotation(degrees: list[float]) -> Floats:
    """The rotation matrix of rotation vector ``degrees`` (Rodrigues' formula)."""
    vector = np.array(degrees, dtype=np.float64)
    length = float(np.linalg.norm(vector))
    x, y, z = (vector / length).tolist()
    cross = np.array(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)))
    angle = math.radians(length)
    return np.eye(3) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * (cross @ cross)


def _deltas(entry: _Entry, body: _Body) -> dict[str, Floats]:
    """Each key ``entry`` makes, with its move of every vertex at value 1."""
    weights = _weights(entry, body)
    co = body.co
    if isinstance(entry.pivot, list):
        pivot = body.point(entry.pivot)
    else:
        pivot = (weights[:, None] * co).sum(axis=0) / max(float(weights.sum()), 1e-30)
    if entry.op == "translate" and isinstance(entry.vector, dict):
        along = cast(dict[str, Any], entry.vector)
        start, end = (body.point([name]) for name in cast(list[str], along["along"]))
        if not float(np.linalg.norm(end - start)) > _MIRROR_GAP * body.scale:
            raise ValueError(f"{KEYS_FILE.name} {entry.name}: vector along's landmarks meet on {body.obj.name!r}: it "
                             "has no direction")
        move: Floats = (end - start) / float(np.linalg.norm(end - start)) * float(along["length"]) * body.scale
    elif entry.op == "translate":
        move = np.array(entry.vector, dtype=np.float64) * body.scale
    elif entry.op == "scale":
        move = (co - pivot) * (np.array(entry.vector, dtype=np.float64) - 1.0)
    elif entry.op == "rotate":
        move = (co - pivot) @ _rotation(cast(list[float], entry.vector)).T + pivot - co
    else:
        move = body.normals * np.array(entry.vector, dtype=np.float64) * body.scale
    left: Floats = weights[:, None] * move
    if entry.symmetry == "MIRROR":
        return {entry.name: left + left[body.twin] * _MIRROR}
    if entry.symmetry == "PAIR":
        return {f"{entry.name}_L": left, f"{entry.name}_R": left[body.twin] * _MIRROR}
    return {entry.name: left}


def _key_blocks(mesh: bpy.types.Mesh) -> dict[str, bpy.types.ShapeKey]:
    keys = mesh.shape_keys
    return {} if keys is None else {block.name: block for block in keys.key_blocks}


def _recorded(mesh: bpy.types.Mesh) -> list[str]:
    raw: object = mesh.get(_RECORD)
    if raw is None:
        return []
    names = cast(list[object], raw) if isinstance(raw, list) else None
    if names is None or not all(isinstance(name, str) for name in names):
        raise ValueError(f"mesh: {mesh.name!r}'s {_RECORD} must list the keys sliders.build made, not {shown(cast(object, raw))}; "
                         "delete it to have build take the keys it names as someone else's")
    return [str(name) for name in names]


def _held(value: float) -> float:
    """``value`` as a key holds it (a float32), at the shortest decimal that is that float32."""
    return float(str(np.float32(value)))


def _limit(block: bpy.types.ShapeKey, low: float, high: float) -> None:
    # Blender keeps slider_min below slider_max: set whichever end keeps that true first.
    if low >= block.slider_max:
        block.slider_max = high
        block.slider_min = low
    else:
        block.slider_min = low
        block.slider_max = high


def _make(obj: bpy.types.Object, mesh: bpy.types.Mesh, entries: Sequence[_Entry], marks: dict[str, int]) -> None:
    """The library's keys on ``obj``, checked and as it was made."""
    assert mesh.shape_keys is not None
    basis = np.zeros(len(mesh.vertices) * 3)
    mesh.shape_keys.reference_key.data.foreach_get("co", basis)
    body = _Body(obj, basis.reshape(-1, 3), marks)
    shapes = {name: body.co + delta for entry in entries if entry.op != "stored"
              for name, delta in _deltas(entry, body).items()}
    with transaction():
        keys = mesh.shape_keys
        for name, co in shapes.items():
            block = keys.key_blocks.get(name)
            if block is None:
                block = obj.shape_key_add(name=name, from_mix=False)
                block.value = 0.0  # A new key starts at 1 in this Blender.
            block.relative_key = keys.reference_key
            block.data.foreach_set("co", co.astype(np.float32).ravel())
        for entry in entries:
            for name in entry.keys:
                _limit(keys.key_blocks[name], entry.low, entry.high)
        mesh[_RECORD] = list(shapes)
        _ = _lids_join(obj)
        _ = _lines_follow(mesh)
        for eye in _eyes_of(obj):
            _ = _eye_follows(eye, obj, [name for entry in entries for name in entry.keys])
        keys.update_tag()
        mesh.update_tag()


@returns("keys", "groups")
def build(obj: bpy.types.Object) -> dict[str, Any]:
    """
    Make the library's keys on base character ``obj`` (:func:`agent.hero.base_character`), relative
    to its Basis, each with its range as its slider's; or remake the keys an earlier ``build``
    made, keeping their values. The base's stored keys (``build_*``) get their ranges. The topology
    is unchanged. On a character with other proportions than it was made with (``agent.hero.proportions``) they are as much
    larger or smaller as what they shape. The lines of an anime face and its eyes (``agent.eyes``) move with the keys.

    :param obj: The hero's mesh object, with its landmarks (``agent_landmarks``), parts and stored
        keys, mirror-symmetric across x = 0.
    :returns: ``keys``, every slider name in the library's order (a ``PAIR`` key as ``<name>_L``
        and ``<name>_R``), and ``groups``, ``{group: [names]}``.
    :raises TypeError: For an ``obj`` that is not a mesh object.
    :raises ValueError: For an ``obj`` in Edit mode, without the landmarks, parts or stored keys
        the library uses, not mirror-symmetric, or with a shape key of a library name ``build`` did
        not make. Nothing is changed then.
    """
    obj = _mesh_object(obj, "obj")
    mesh = cast(bpy.types.Mesh, obj.data)
    entries = _library()
    marks = _landmarks_of(obj, [name for entry in entries for name in entry.landmarks()])
    blocks = _key_blocks(mesh)
    missing = [entry.name for entry in entries if entry.op == "stored" and entry.name not in blocks]
    if missing or mesh.shape_keys is None:
        raise ValueError(f"obj: {obj.name!r} lacks shape keys {', '.join(missing)}, which "
                         "agent.hero.base_character gives the hero")
    ours = _recorded(mesh)
    foreign = [name for entry in entries if entry.op != "stored" for name in entry.keys
               if name in blocks and name not in ours]
    if foreign:
        raise ValueError(f"obj: {obj.name!r} has shape keys {', '.join(foreign)} that sliders.build did not make; "
                         "rename or remove them")
    rigged = any(isinstance(modifier, bpy.types.ArmatureModifier) and modifier.object is not None
                 for modifier in obj.modifiers)
    with as_made(obj) if rigged else nullcontext():
        _make(obj, mesh, entries, marks)
    groups: dict[str, list[str]] = {}
    for entry in entries:
        groups.setdefault(entry.group, []).extend(entry.keys)
    return {"keys": [name for entry in entries for name in entry.keys], "groups": groups}


def _library_blocks(obj: bpy.types.Object) -> dict[str, bpy.types.ShapeKey]:
    blocks = _key_blocks(cast(bpy.types.Mesh, obj.data))
    missing = [name for name in ranges() if name not in blocks]
    if missing:
        listed = ", ".join(missing[:5]) + (f" and {len(missing) - 5} more" if len(missing) > 5 else "")
        raise ValueError(f"obj: {obj.name!r} lacks slider keys {listed}; run agent.hero.sliders.build on it first")
    return blocks


@returns(dynamic=True)
def get(obj: bpy.types.Object) -> dict[str, float]:
    """
    Every slider's value on ``obj``, by name in the library's order, as its key holds it (a value
    :func:`set` gave reads back as given, within float32).

    :raises TypeError: For an ``obj`` that is not a mesh object.
    :raises ValueError: For an ``obj`` without the library's keys (see :func:`build`).
    """
    obj = _mesh_object(obj, "obj")
    blocks = _library_blocks(obj)
    return {name: _held(blocks[name].value) for name in ranges()}


@returns("applied", "clamped")
def set(obj: bpy.types.Object, values: Mapping[str, float]) -> dict[str, Any]:
    """
    Set sliders of ``obj`` to ``values``, each clamped to its key's slider range (:func:`ranges`, as
    :func:`build` gave it, unless someone has changed it since); sliders not named keep their values.

    :param obj: A mesh object with the library's keys (see :func:`build`).
    :param values: ``{slider name: value}``.
    :returns: ``applied``, ``{name: the value its key holds}`` (as :func:`get` reads it), and
        ``clamped``, ``{name: the value asked for}`` for the values outside their key's range.
    :raises TypeError: For an ``obj`` that is not a mesh object, ``values`` that is not a mapping
        of names, or a value that is not a number.
    :raises ValueError: For names not in the library (naming them all), a value that is not
        finite, or an ``obj`` without the library's keys. Nothing is set then.
    """
    obj = _mesh_object(obj, "obj")
    given = cast(object, values)
    if not isinstance(given, Mapping):
        raise TypeError(f"values must be a mapping of slider names to numbers, not {shown(given)}")
    items = list(cast(Mapping[object, object], given).items())
    for name, _value in items:
        if not isinstance(name, str):
            raise TypeError(f"values: slider names must be strings, not {shown(name)}")
    limits = ranges()
    unknown = sorted(cast(str, name) for name, _value in items if name not in limits)
    if unknown:
        raise ValueError(f"values: no sliders named {', '.join(unknown)}; agent.hero.sliders.ranges() lists them")
    asked = {cast(str, name): number(value, f"values[{name!r}]") for name, value in items}
    blocks = _library_blocks(obj)
    kept = {name: min(max(value, float(blocks[name].slider_min)), float(blocks[name].slider_max))
            for name, value in asked.items()}
    for name, value in kept.items():
        blocks[name].value = value
    return {"applied": {name: _held(blocks[name].value) for name in kept},
            "clamped": {name: asked[name] for name in asked if kept[name] != asked[name]}}

