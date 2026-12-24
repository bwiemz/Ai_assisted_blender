# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Gate 1: the deterministic checks an asset must pass for its tier (``T1`` heroes, ``T2`` set
pieces, ``T3`` filler) and kind, before anything learned looks at it. They are hard gates: a
failed check fails the asset.

- ``manifold``: boundary and non-manifold edges (cards, such as hair cards, decals and foliage,
  are exempt, and vegetation wholly);
- ``normals``: edges whose faces wind against each other, and the share of back faces a ray sees
  in each of the clay views (:data:`CLAY_VIEWS`, cards left out);
- ``scale``: an object scale an engine would mishandle (``agent.export.checks``' ``SCALE_*``);
- ``uv_overlap``: the share of faces whose UVs overlap another face of their own material
  (allowed on an object whose ``obj["agent_uv_mirrored"]`` says its UVs are mirrored on purpose);
  a tiling material's faces, most of whose UVs leave the 0-1 square, share texels by design and
  are left out, and vegetation's overlap (leaf cards sharing an atlas) is reported, not judged;
- ``texel_spread``: the area-weighted 95th over 5th percentile of texel density, per object;
- ``size``: a character's height; each door's clear opening in buildings and modular pieces
  against the character height;
- ``triangles``: the triangle count against the tier's and kind's budget (:data:`DEFAULT_BUDGETS`);
- ``hero_topology``: for a ``T1`` character, each mesh made from the hero base
  (``agent.hero.base_character``, which records its topology in ``obj["agent_hero"]``) still has
  that topology (``agent.hero.topology_hash``): shaped by keys and moved vertices, never by
  added, removed or renumbered ones; absent when no mesh records one;
- ``silhouette``: with concept views, the IoU of the asset's silhouette with each view's, the
  asset first turned to the concept's camera (``agent.reference.align``); per view and per region
  (:data:`REGIONS`: the whole, the hair parts, the rest), against :data:`DEFAULT_SILHOUETTE` or
  thresholds :func:`calibrate` set from accepted assets.

Everything is measured in world space on the evaluated meshes (modifiers applied, toon outlines
left out), so a parented, rotated or scaled asset measures as it shows. Results go to the label
store (``agent_labels``) under the asset's id; :func:`record_implicit` records there what the
pipeline did with an asset (promoted it, regenerated it, or kept a polish that beat it), and
:func:`record_sheets` the pictures the triage app and the taste critic judge it by.
"""

from __future__ import annotations

__all__ = (
    "CLAY_VIEWS",
    "DEFAULT_BUDGETS",
    "DEFAULT_SILHOUETTE",
    "DEFAULT_THRESHOLDS",
    "KINDS",
    "REGIONS",
    "SHEET_PANELS",
    "TIERS",
    "asset_of",
    "calibrate",
    "check",
    "concept_masks",
    "record_implicit",
    "record_sheets",
    "tag_asset",
)

import json
import math
import re
import shutil
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, cast

import _agent
import agent_labels
import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ._numbers import number, shown, whole
from ._outline import outline_off
from ._result import returns
from ._seams import components
from .export.checks import check as export_check
from .health import report as health_report
from .parts import PART_ATTRIBUTE, has_parts, summary
from .parts import labels as part_labels
from .reference import _buffer, _concept_frames, _fit, _mask_of, _view_name, align  # pyright: ignore[reportPrivateUsage]
from .snapshot import DEFAULT_VIEWS, VIEWS, GBuffer, diagnostic_sheet, resolve_views
from .snapshot import panels as encoder_panels
from .uv import texel_density

#: The asset tiers: ``T1`` heroes, ``T2`` set pieces, ``T3`` filler.
TIERS: tuple[str, ...] = ("T1", "T2", "T3")
#: The asset kinds.
KINDS: tuple[str, ...] = ("character", "weapon", "prop", "modular", "building", "vegetation", "terrain")
#: Triangles (least, most) per (tier, kind); a pair not listed has no budget.
DEFAULT_BUDGETS: dict[tuple[str, str], tuple[int, int]] = {
    ("T1", "character"): (20_000, 150_000),
    ("T1", "weapon"): (2_000, 40_000),
    ("T2", "modular"): (50, 20_000),
    ("T2", "building"): (500, 60_000),
    ("T2", "prop"): (300, 15_000),
    ("T3", "prop"): (20, 3_000),
    ("T3", "vegetation"): (20, 8_000),
}
#: Each threshold's default. ``character_height`` and ``triangles`` (which defaults to the budget)
#: are (least, most); ``door_height`` is a multiple of the character height; the rest are the
#: most a check allows, except ``door_width`` (metres), the least.
DEFAULT_THRESHOLDS: dict[str, float | tuple[float, float]] = {
    "manifold": 0.0,
    "normals": 0.0,
    "back_faces": 0.005,
    "scale": 0.0,
    "uv_overlap": 0.005,
    "texel_spread": 2.0,
    "character_height": (1.2, 2.4),
    "door_height": 1.15,
    "door_width": 0.8,
}
#: The views ``normals`` looks for back faces from (``agent.snapshot`` views).
CLAY_VIEWS: tuple[str, ...] = DEFAULT_VIEWS
#: The silhouette's regions: the whole silhouette, the hair parts (``hair`` and ``hair_*``) and the rest.
REGIONS: tuple[str, ...] = ("all", "body", "hair")
#: The least silhouette IoU per view and region by default: front and back, and every other view ("side").
DEFAULT_SILHOUETTE: dict[str, dict[str, float]] = {
    "front": {"all": 0.85, "body": 0.85, "hair": 0.70},
    "back": {"all": 0.85, "body": 0.85, "hair": 0.70},
    "side": {"all": 0.80, "body": 0.80, "hair": 0.65},
}

_GATE = "G1"
_RANGES = ("character_height", "triangles")
_CARD_PARTS = ("hair", "leaves", "blade", "decal", "card")  # part names (and their name_* forms) that are cards
_CARD_RECORDS = ("agent_decal", "agent_foliage", "agent_card")  # an object holding one is a card throughout
_DOOR_KINDS = ("building", "modular")
_RAYS = 64  # rays across each clay view, each way
_REACH = 0.25  # metres either side of a door's frame along its normal that its passage is probed
_NUDGE = 1e-4  # metres a ray steps past a face it ignores
_SILHOUETTE_SIZE = 512  # pixels per side of the asset's silhouette renders
_CALIBRATED = ("silhouette",)  # the checks calibrate sets: higher is better, and accepted assets show how high
_LEAST_REPORTS = 5  # accepted assets calibrate needs

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]
Mask = npt.NDArray[np.bool_]


# ---------------------------------------------------------------------------------------------
# Arguments


def _choice(value: object, arg: str, choices: Sequence[str]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{arg} must be one of {', '.join(choices)}, not {shown(value)}")
    return value


def _given(objects: object) -> list[bpy.types.Object]:
    if isinstance(objects, bpy.types.Object):
        return [objects]
    if isinstance(objects, (str, bytes)) or not isinstance(objects, Sequence):
        raise TypeError(f"objects must be an object or a list of objects, not {shown(objects)}")
    given = list(objects)
    for index, item in enumerate(given):
        if not isinstance(item, bpy.types.Object):
            raise TypeError(f"objects[{index}] must be an object, not {shown(item)}")
    if not given:
        raise ValueError("objects must hold at least one object")
    return cast(list[bpy.types.Object], given)


def _asset_objects(objects: object) -> tuple[list[bpy.types.Object], list[bpy.types.Object]]:
    """The asset's objects (those given and their descendants) and its roots."""
    given = _given(objects)
    every: dict[str, bpy.types.Object] = {}
    for obj in given:
        for each in (obj, *obj.children_recursive):
            every.setdefault(each.name, each)
    roots = [obj for obj in given if obj.parent is None or obj.parent.name not in every]
    return list(every.values()), roots or given[:1]


def _concepts(concept: object, origin: str | None) -> dict[str, dict[str, Mask]]:
    """``concept`` as {view: {region: mask, top row first}}, its views' names canonical ("side" is "right")."""
    if concept is None:
        return {}
    if not isinstance(concept, Mapping):
        raise TypeError(f"concept must map views to masks (or to {{region: mask}}), or be None, not {shown(concept)}")
    found: dict[str, dict[str, Mask]] = {}
    for key, value in cast(Mapping[object, object], concept).items():
        view = _view_name(key)
        if view in found:
            raise ValueError(f"concept gives the {view} view twice ('side' means 'right')")
        if isinstance(value, Mapping):
            masks: dict[str, Mask] = {}
            for region, mask in cast(Mapping[object, object], value).items():
                if not isinstance(region, str) or region not in REGIONS:
                    raise ValueError(f"concept[{key!r}]: {shown(region)} is no region; regions: {', '.join(REGIONS)}")
                masks[region] = _mask_of(mask, f"concept[{key!r}][{region!r}]", origin)
            if "all" not in masks:
                raise ValueError(f"concept[{key!r}] needs the whole silhouette, 'all', to line the asset up with")
        else:
            masks = {"all": _mask_of(value, f"concept[{key!r}]", origin)}
        height, width = masks["all"].shape
        for region, mask in masks.items():
            if mask.shape != (height, width):
                raise ValueError(f"concept[{key!r}][{region!r}] is {mask.shape[1]} x {mask.shape[0]} pixels, not the "
                                 f"size of its 'all' mask, {width} x {height}")
        found[view] = masks
    return found


def _meshes(objects: Sequence[bpy.types.Object]) -> list[bpy.types.Object]:
    meshes = [obj for obj in objects if obj.type == 'MESH']
    if not meshes:
        raise ValueError(f"objects: {', '.join(repr(o.name) for o in objects)} hold no mesh object")
    for obj in meshes:
        if obj.mode == 'EDIT':
            raise ValueError(f"objects: {obj.name!r} is in Edit mode, whose changes live in a separate copy; "
                             "switch to Object mode")
    return meshes


def _limits(given: object, conn: Any, tier: str, kind: str) -> dict[str, Any]:
    """
    Each threshold: ``given`` first, then the label store's for this tier and kind, then the
    default. ``silhouette`` is there only when given: it varies by view and region otherwise.
    """
    if given is None:
        given = {}
    if not isinstance(given, Mapping):
        raise TypeError(f"thresholds must map check names to values, or be None, not {shown(given)}")
    known = (*DEFAULT_THRESHOLDS, "triangles", "silhouette")
    limits: dict[str, Any] = {}
    for key, value in cast(Mapping[object, object], given).items():
        if not isinstance(key, str) or key not in known:
            raise ValueError(f"thresholds: {shown(key)} is no threshold; thresholds: {', '.join(known)}")
        if key in _RANGES:
            if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 2:
                raise TypeError(f"thresholds[{key!r}] must be (least, most), not {shown(value)}")
            low, high = (number(v, f"thresholds[{key!r}]", low=0.0) for v in value)
            if high < low:
                raise ValueError(f"thresholds[{key!r}]: the most ({high:g}) is under the least ({low:g})")
            limits[key] = (low, high)
        else:
            limits[key] = number(value, f"thresholds[{key!r}]", low=0.0, high=1.0 if key == "silhouette" else None)
    for key, default in DEFAULT_THRESHOLDS.items():
        if key not in limits:
            stored = None if key in _RANGES else agent_labels.threshold(conn, _GATE, key, tier=tier, kind=kind)
            limits[key] = default if stored is None else stored
    return limits


# ---------------------------------------------------------------------------------------------
# The evaluated asset


@dataclass
class _Shape:
    """One object's evaluated mesh, world space, with what the checks need of its faces."""

    obj: bpy.types.Object
    positions: Floats  # vertices x 3
    tris: Ints  # triangles x 3: vertices
    tri_face: Ints  # triangles: their face
    faces: int
    open_edges: int  # boundary and non-manifold edges, cards' left out
    card: Bools  # faces: a card's
    door: Bools  # faces: a door's own (a leaf that opens: not in the way)
    door_frame: Bools  # faces: a door's frame (measured, and in the way)


def _named(name: str | None, stems: Sequence[str]) -> bool:
    return name is not None and any(name == stem or name.startswith(f"{stem}_") for stem in stems)


def _kit_kind(obj: bpy.types.Object) -> str | None:
    raw: object = obj.get("agent_kit")
    if not isinstance(raw, str):
        return None
    try:
        record: object = json.loads(raw)
    except ValueError:
        return None
    kind = cast(Mapping[str, object], record).get("kind") if isinstance(record, Mapping) else None
    return kind if isinstance(kind, str) else None


def _shape(obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph) -> _Shape:
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    assert mesh is not None
    try:
        faces, verts = len(mesh.polygons), len(mesh.vertices)
        co = np.zeros(verts * 3, dtype=np.float64)
        mesh.vertices.foreach_get("co", co)
        m = np.array(evaluated.matrix_world, dtype=np.float64)
        positions = co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
        mesh.calc_loop_triangles()
        tris = np.zeros(len(mesh.loop_triangles) * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", tris)
        if np.linalg.det(m[:3, :3]) < 0.0:
            tris = tris.reshape(-1, 3)[:, ::-1].ravel()  # a mirroring transform: drawn the right way out
        tri_face = np.zeros(len(mesh.loop_triangles), dtype=np.int32)
        mesh.loop_triangles.foreach_get("polygon_index", tri_face)
        totals = np.zeros(faces, dtype=np.int64)
        mesh.polygons.foreach_get("loop_total", totals)
        corner_edges = np.zeros(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("edge_index", corner_edges)
        names = part_labels(obj, mesh=mesh, strict=False) if has_parts(obj) else [None] * faces
    finally:
        evaluated.to_mesh_clear()
    door_kinds = {p["name"] for p in summary(obj)["parts"] if p["kind"] == "door"} if has_parts(obj) else set()
    whole_card = any(obj.get(record) is not None for record in _CARD_RECORDS)
    card = np.array([whole_card or _named(n, _CARD_PARTS) for n in names], dtype=np.bool_)
    door = np.array([_named(n, ("door",)) for n in names], dtype=np.bool_)
    framed = _kit_kind(obj) == "WALL_DOOR"
    door_frame = np.array([(framed and _named(n, ("frame",))) or (n in door_kinds and not _named(n, ("door",)))
                           for n in names], dtype=np.bool_)
    corner_face = np.repeat(np.arange(faces, dtype=np.int64), totals)
    edge_count = max(int(corner_edges.max(initial=-1)) + 1, 0)
    uses = np.bincount(corner_edges, minlength=edge_count)
    card_uses = np.bincount(corner_edges, weights=card[corner_face].astype(np.float64), minlength=edge_count)
    open_edges = int((((uses == 1) | (uses > 2)) & (card_uses < uses)).sum())
    return _Shape(obj, positions, tris.reshape(-1, 3).astype(np.int64), tri_face.astype(np.int64), faces,
                  open_edges, card, door, door_frame)


@dataclass
class _Scene:
    """Every shape's triangles in one ray tree, and what each triangle is."""

    tree: BVHTree
    positions: Floats
    tris: Ints
    card: Bools  # triangles
    door: Bools
    door_frame: Bools


def _scene(shapes: Sequence[_Shape]) -> _Scene:
    offsets = np.cumsum([0, *(len(s.positions) for s in shapes)])
    positions = np.concatenate([s.positions for s in shapes])
    tris = np.concatenate([s.tris + offsets[k] for k, s in enumerate(shapes)])
    card = np.concatenate([s.card[s.tri_face] for s in shapes])
    door = np.concatenate([s.door[s.tri_face] for s in shapes])
    door_frame = np.concatenate([s.door_frame[s.tri_face] for s in shapes])
    tree = BVHTree.FromPolygons(positions.tolist(), tris.tolist())
    return _Scene(tree, positions, tris, card, door, door_frame)


def _cast(tree: BVHTree, origin: Floats, direction: Floats, reach: float, skip: Bools, *,
          fronts_only: bool) -> tuple[float, int, bool] | None:
    """
    The first face along a ray that ``skip`` does not name (and that faces the ray, with
    ``fronts_only``): its distance, triangle and whether it faces away. None for none.
    """
    point, travelled = Vector(origin.tolist()), 0.0
    way = Vector(direction.tolist())
    while travelled < reach:  # each step goes at least _NUDGE further: through any number of faces it ignores
        hit, normal, index, distance = tree.ray_cast(point, way, reach - travelled)
        if hit is None or index is None or normal is None or distance is None:
            return None
        travelled += distance + _NUDGE
        if skip[index]:
            # A face it ignores can lie on one it does not (a hair cap's underside on the scalp), at the same
            # distance: the step past would miss that face, so it is taken here.
            for _co, other_normal, other, _gap in tree.find_nearest_range(hit, _NUDGE / 10.0):
                if not skip[other] and abs(other_normal.dot(normal)) > 0.999:
                    index, normal = other, other_normal
                    break
        back = normal.dot(way) > 0.0
        if not skip[index] and not (fronts_only and back):
            return travelled - _NUDGE, index, back
        point = hit + way * _NUDGE
    return None


# ---------------------------------------------------------------------------------------------
# Checks


def _entry(name: str, passed: bool | None, value: float | None, threshold: Any, *, view: str | None = None,
           region: str | None = None, **detail: Any) -> dict[str, Any]:
    return {"gate": _GATE, "name": name, "passed": passed, "value": value, "threshold": threshold, "view": view,
            "region": region, "detail": detail}


def _back_faces(scene: _Scene, limit: float, kind: str) -> list[dict[str, Any]]:
    """Each clay view's share of back faces among the faces rays from it meet first."""
    positions = scene.positions
    found: list[dict[str, Any]] = []
    for view in CLAY_VIEWS:
        toward, up_hint = (np.asarray(v, dtype=np.float64) for v in VIEWS[view])
        toward /= np.linalg.norm(toward)
        across = np.cross(up_hint, toward)
        across /= np.linalg.norm(across)
        up = np.cross(toward, across)
        depth = positions @ toward
        a, b = positions @ across, positions @ up
        reach = float(depth.max() - depth.min()) + 2.0
        hits = backs = 0
        for p in np.linspace(a.min(), a.max(), _RAYS + 2)[1:-1]:
            for q in np.linspace(b.min(), b.max(), _RAYS + 2)[1:-1]:
                origin = p * across + q * up + (float(depth.max()) + 1.0) * toward
                hit = _cast(scene.tree, origin, -toward, reach, scene.card, fronts_only=False)
                if hit is not None:
                    hits += 1
                    backs += hit[2]
        share = backs / hits if hits else None
        if kind == "vegetation":
            found.append(_entry("normals", None, share, limit, view=view, reason="vegetation is exempt"))
        else:
            found.append(_entry("normals", None if share is None else share <= limit, share, limit, view=view,
                                rays=hits))
    return found


def _clusters(scene: _Scene) -> list[Ints]:
    """The triangles of each door: door and door-frame triangles joined through shared vertices, then
    joined again where their bounds meet."""
    measured = np.flatnonzero(scene.door | scene.door_frame)
    if not measured.size:
        return []
    tris = scene.tris[measured]
    count = len(scene.positions)
    roots = components(count, np.concatenate((tris[:, 0], tris[:, 1])), np.concatenate((tris[:, 1], tris[:, 2])))
    labels = np.unique(roots[tris[:, 0]], return_inverse=True)[1].ravel()
    groups = [measured[labels == k] for k in range(int(labels.max()) + 1)]
    merged = True
    while merged and len(groups) > 1:
        merged = False
        bounds = [(scene.positions[scene.tris[g]].reshape(-1, 3).min(axis=0) - 0.01,
                   scene.positions[scene.tris[g]].reshape(-1, 3).max(axis=0) + 0.01) for g in groups]
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                if np.all(bounds[i][0] <= bounds[j][1]) and np.all(bounds[j][0] <= bounds[i][1]):
                    groups[i] = np.concatenate((groups[i], groups.pop(j)))
                    merged = True
                    break
            if merged:
                break
    return groups


def _doors(scene: _Scene, character_height: float, limits: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Each door's clear height and width: the least free span found across its passage."""
    need_height = float(limits["door_height"]) * character_height
    need_width = float(limits["door_width"])
    skip = scene.door | scene.card  # a door's leaf opens; cards are not walls
    up = np.array((0.0, 0.0, 1.0))
    found: list[dict[str, Any]] = []
    for k, group in enumerate(_clusters(scene)):
        points = scene.positions[scene.tris[group]].reshape(-1, 3)
        flat = points[:, :2] - points[:, :2].mean(axis=0)
        values, vectors = np.linalg.eigh(flat.T @ flat)
        if values[-1] <= 0.0:
            continue
        along = np.array((vectors[0, -1], vectors[1, -1], 0.0))
        normal = np.array((-along[1], along[0], 0.0))
        s, t, z = points @ along, points @ normal, points[:, 2]
        middle, half = (float(s.min()) + float(s.max())) / 2.0, (float(s.max()) - float(s.min())) / 2.0
        centre_t, half_t = (float(t.min()) + float(t.max())) / 2.0, (float(t.max()) - float(t.min())) / 2.0
        floor = float(z.min())
        # Across the frame's own depth finely (a stepped profile reaches in by bands), and beyond it.
        beyond = np.array((0.05, 0.15, _REACH))
        depths = np.concatenate((centre_t - half_t - beyond, centre_t + np.linspace(-half_t, half_t, 11),
                                 centre_t + half_t + beyond))
        reach = 1e4
        heights: list[float] = []
        for depth in depths:
            for offset in (-0.25, 0.0, 0.25):
                origin = (middle + offset * half) * along + float(depth) * normal + (floor + 0.01) * up
                hit = _cast(scene.tree, origin, up, reach, skip, fronts_only=True)
                heights.append(math.inf if hit is None else hit[0] + 0.01)
        height = min(heights)
        span = min(height, need_height)
        widths: list[float] = []
        for depth in depths:
            for share in (0.1, 0.5, 0.9):
                origin = middle * along + float(depth) * normal + (floor + share * span) * up
                sides = [_cast(scene.tree, origin, way, reach, skip, fronts_only=True) for way in (along, -along)]
                widths.append(math.inf if None in sides else sum(cast(tuple[float, int, bool], h)[0] for h in sides))
        width = min(widths)
        passed = height >= need_height and width >= need_width
        shown_height = float(height) if np.isfinite(height) else None  # None: open above
        found.append(_entry("size", passed, shown_height, need_height, region="door", opening=k, height=shown_height,
                            width=float(width) if np.isfinite(width) else None, min_width=need_width))
    return found


def _size(scene: _Scene, kind: str, character_height: float, limits: Mapping[str, Any]) -> list[dict[str, Any]]:
    positions = scene.positions
    height = float(positions[:, 2].max() - positions[:, 2].min())
    if kind == "character":
        low, high = limits["character_height"]
        return [_entry("size", low <= height <= high, height, [low, high])]
    if kind in _DOOR_KINDS:
        doors = _doors(scene, character_height, limits)
        if doors:
            return doors
        return [_entry("size", None, height, None, reason="no door or door frame parts")]
    return [_entry("size", None, height, None, reason=f"no size rule for {kind}")]


def _regions(buffer: GBuffer) -> dict[str, Mask]:
    """The pixels each region is drawn on, top row first: the whole silhouette, the hair parts and the rest."""
    covered = buffer.tri >= 0
    hair = np.zeros(covered.shape, dtype=np.bool_)
    for index, name in enumerate(buffer.names):
        obj = bpy.data.objects[name]
        ids = [p["id"] for p in summary(obj)["parts"] if _named(p["name"], ("hair",))] if has_parts(obj) else []
        values = buffer.attribute(index, PART_ATTRIBUTE) if ids else None
        if values is not None:
            hair |= np.isin(np.nan_to_num(values, nan=-1.0), ids)
    return {region: np.ascontiguousarray(mask[::-1]) for region, mask in
            (("all", covered), ("hair", hair), ("body", covered & ~hair))}


def _silhouette_limit(limits: Mapping[str, Any], conn: Any, tier: str, kind: str, view: str, region: str) -> float:
    """The silhouette threshold: given, else the label store's for this view and region, else the default."""
    if "silhouette" in limits:
        return float(limits["silhouette"])
    stored = agent_labels.threshold(conn, _GATE, "silhouette", tier=tier, kind=kind, view=view, region=region)
    return stored if stored is not None else DEFAULT_SILHOUETTE.get(view, DEFAULT_SILHOUETTE["side"])[region]


def _silhouettes(meshes: Sequence[bpy.types.Object], concepts: Mapping[str, Mapping[str, Mask]],
                 limit: Callable[[str, str], float]) -> list[dict[str, Any]]:
    """Per concept view, the asset turned to it and each region's IoU with the concept's."""
    found: list[dict[str, Any]] = []
    for view, masks in concepts.items():
        fit = align(meshes, masks["all"], view, size=_SILHOUETTE_SIZE, origin="TOP")
        drawn = _regions(_buffer(meshes, view, float(fit["yaw"]), _SILHOUETTE_SIZE, (PART_ATTRIBUTE,)))
        ious, mirrored, _scale, _offset = _fit(drawn, _concept_frames(masks, view), view)
        for region in REGIONS:
            least = limit(view, region)
            if region not in masks:
                found.append(_entry("silhouette", None, None, least, view=view, region=region,
                                    reason="no concept mask for this region"))
                continue
            iou = ious[region]
            found.append(_entry("silhouette", None if iou is None else iou >= least, iou, least, view=view,
                                region=region, yaw=fit["yaw"], mirrored=mirrored))
    return found


#: A material at least this share of whose faces have UVs outside the 0-1 square tiles its texture:
#: its faces share texels by design, so their overlap is not counted.
_TILING_SHARE = 0.5
_UV_EPS = 1e-5


def _uv_faces(mesh: bpy.types.Mesh, uv_map: str) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
    """
    Each face's material slot as Blender draws it (an index past the last slot is the last), and
    whether any of its UVs leaves the 0-1 square.
    """
    count = len(mesh.polygons)
    index = np.zeros(count, np.int64)
    mesh.polygons.foreach_get("material_index", index)
    index = np.clip(index, 0, _last_slot(mesh))
    starts = np.zeros(count, np.int64)
    mesh.polygons.foreach_get("loop_start", starts)
    uv = np.zeros(len(mesh.loops) * 2, np.float32)
    mesh.uv_layers[uv_map].uv.foreach_get("vector", uv)
    corners = uv.reshape(-1, 2)
    outside = np.any((corners < -_UV_EPS) | (corners > 1.0 + _UV_EPS), axis=1)
    return index, (np.logical_or.reduceat(outside, starts) if count else np.zeros(0, np.bool_))


def _last_slot(mesh: bpy.types.Mesh) -> int:
    """The last material slot of ``mesh`` (0 when it has none): where Blender draws a face whose index is past it."""
    return max(len(mesh.materials) - 1, 0)


def _material_overlap(mesh: bpy.types.Mesh, material: int, uv_map: str) -> int:
    """How many faces drawn with slot ``material`` (as ``_uv_faces`` gives it) have UVs overlapping another such face."""
    bm = bmesh.new()
    temp = bpy.data.meshes.new("agent_gate_uv")
    last = _last_slot(mesh)
    try:
        bm.from_mesh(mesh)
        _ = bmesh.ops.delete(bm, geom=[f for f in bm.faces if min(max(f.material_index, 0), last) != material],
                             context='FACES')
        bm.to_mesh(temp)
        found = _agent.mesh_health(temp, uv_map=uv_map, texture_size=1024, self_intersections=False, max_pairs=0)
        return int(found["uv"]["overlapping_faces"])
    finally:
        bm.free()
        bpy.data.meshes.remove(temp)


def _overlap(obj: bpy.types.Object, report: Mapping[str, Any]) -> tuple[int, int, list[str]]:
    """
    The faces of ``obj`` whose UVs overlap another face of their own material and the faces
    counted, tiling materials (:data:`_TILING_SHARE`) left out, and the tiling materials' names.
    Measured on the evaluated mesh, its toon outline off, as ``report`` was.
    """
    uv_map = str(report["uv"]["map"])
    with ExitStack() as cleanup:
        _ = outline_off(obj, cleanup)
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = evaluated.to_mesh()
        assert mesh is not None
        try:
            index, outside = _uv_faces(mesh, uv_map)
            slots = list(mesh.materials)
            names = {int(m): slots[m].name if m < len(slots) and slots[m] is not None else f"slot {m}"
                     for m in np.unique(index)}
            tiling = [m for m in names if float(outside[index == m].mean()) >= _TILING_SHARE]
            kept = [m for m in names if m not in tiling]
            if len(names) == 1:
                overlapping = 0 if tiling else int(report["uv"]["overlapping_faces"])
            else:
                overlapping = sum(_material_overlap(mesh, m, uv_map) for m in kept)
            counted = int(np.isin(index, kept).sum())
        finally:
            evaluated.to_mesh_clear()
    return overlapping, counted, [names[m] for m in tiling]


def _uv_checks(meshes: Sequence[bpy.types.Object], reports: Sequence[Mapping[str, Any]], texture_size: int,
               limits: Mapping[str, Any], kind: str) -> list[dict[str, Any]]:
    overlapping = faces = 0
    mirrored: list[str] = []
    tiling: set[str] = set()
    spreads: dict[str, float] = {}
    for obj, report in zip(meshes, reports, strict=True):
        found = report.get("uv")
        if not found:
            continue
        if obj.get("agent_uv_mirrored"):
            mirrored.append(obj.name)
        else:
            mine, counted, tiles = _overlap(obj, report)
            overlapping += mine
            faces += counted
            tiling.update(tiles)
        density = texel_density(obj, texture_size)
        if density["p5"] and density["p95"] is not None:
            spreads[obj.name] = float(density["p95"]) / float(density["p5"])
    limit = float(limits["uv_overlap"])
    share = overlapping / faces if faces else (0.0 if tiling else None)
    judged = None if share is None or kind == "vegetation" else share <= limit
    reason = {"reason": "vegetation's cards share texels by design"} if kind == "vegetation" else {}
    overlap = _entry("uv_overlap", judged, share, limit, overlapping_faces=overlapping, mirrored=mirrored,
                     tiling=sorted(tiling), **reason)
    spread_limit = float(limits["texel_spread"])
    worst = max(spreads.values()) if spreads else None
    spread = _entry("texel_spread", None if worst is None else worst <= spread_limit, worst, spread_limit,
                    per_object=spreads)
    return [overlap, spread]


def _hero_topology(meshes: Sequence[bpy.types.Object]) -> list[dict[str, Any]]:
    """
    The ``hero_topology`` check over the meshes recording a hero base topology
    (``obj["agent_hero"]["topology"]``): each mesh whose faces no longer hash to it fails; none
    when no mesh records one.
    """
    from .hero.character import topology_hash

    heroes = [obj for obj in meshes if obj.get("agent_hero") is not None]
    if not heroes:
        return []
    changed: list[str] = []
    for obj in heroes:
        record = cast(Any, obj["agent_hero"])
        recorded = record.get("topology") if hasattr(record, "get") else None
        if recorded != topology_hash(obj):
            changed.append(obj.name)
    return [_entry("hero_topology", not changed, len(changed), 0, objects=changed)]


def _store_row(entry: Mapping[str, Any]) -> dict[str, Any]:
    """A check as a ``gate_results`` row: a (least, most) threshold stored as the bound nearer its value."""
    limit = entry["threshold"]
    if isinstance(limit, list):
        low, high = cast(list[float], limit)
        value = entry["value"]
        limit = low if value is None or abs(value - low) <= abs(value - high) else high
    return {"gate": entry["gate"], "check": entry["name"], "view": entry["view"], "region": entry["region"],
            "value": entry["value"], "threshold": limit, "passed": entry["passed"], "advisory": False}


def _tagged(roots: Sequence[bpy.types.Object]) -> str | None:
    """
    The id the asset ``roots`` make already has: a root's ``agent_asset_id``, else the nearest
    tagged ancestor's (the roots are part of that asset, as a rig's meshes are), else the one id
    their descendants carry (a gate tagged the meshes before the rig was tagged). None when
    there is none, or when the descendants carry several ids: they are several assets.
    """
    def tag(obj: bpy.types.Object) -> str | None:
        value = obj.get("agent_asset_id")
        return str(value) if value else None

    for root in roots:
        if (found := tag(root)) is not None:
            return found
    for root in roots:
        above = root.parent
        while above is not None:
            if (found := tag(above)) is not None:
                return found
            above = above.parent
    below = {found for root in roots for obj in root.children_recursive if (found := tag(obj)) is not None}
    return below.pop() if len(below) == 1 else None


def _asset_for(roots: Sequence[bpy.types.Object]) -> str:
    """
    The id the roots already have (:func:`_tagged`), else a new one: from the file and the
    roots' names in a saved file, else a unique one (an unsaved file's names say nothing
    lasting: another session's unsaved "Box" is another asset).
    """
    tagged = _tagged(roots)
    if tagged:
        return tagged
    names = ",".join(sorted(o.name for o in roots))
    return agent_labels.asset_id(f"{bpy.data.filepath}|{names}" if bpy.data.filepath
                                 else f"<unsaved>|{names}|{uuid.uuid4().hex}")


@returns("passed", "tier", "kind", "checks", "advisory", "asset_id",
         nested={"checks": ("gate", "name", "passed", "value", "threshold", "view", "region", "detail")})
def check(objects: bpy.types.Object | Sequence[bpy.types.Object], tier: str, kind: str, *, texture_size: int = 2048,
          character_height: float = 1.8, concept: Mapping[str, Any] | None = None,
          thresholds: Mapping[str, Any] | None = None, origin: str | None = None,
          record: bool = True) -> dict[str, Any]:
    """
    Run Gate 1 on an asset: ``objects`` and their descendants (the meshes among them with faces
    are checked). The results go to the label store's ``gate_results`` under the asset's id: the
    one it has (the roots' ``agent_asset_id``, a tagged ancestor's, or the one id its
    descendants carry: :func:`tag_asset`), else a new one, which the roots are given (with
    ``record`` False, neither: ``asset_id`` is then None unless the asset has one).

    :param tier: ``T1``, ``T2`` or ``T3`` (:data:`TIERS`).
    :param kind: What the asset is (:data:`KINDS`): it picks the budget and the size rule.
    :param texture_size: The texture size texel density is measured at, in pixels.
    :param character_height: The height (m) doors must let through, at ``door_height`` times it.
    :param concept: The concept's views for the silhouette check: ``{view: mask}``, or ``{view:
        {region: mask}}`` with the whole silhouette, ``"all"``, and any of the other
        :data:`REGIONS` (``"side"`` means ``"right"``). A mask is a file (its figure) or an array
        in ``origin`` order (a boolean mask, or an image whose figure is taken); a region's is
        the pixels it shows, the same size as its view's ``"all"``. A region without one is
        reported unmeasured. None: no silhouette check.
    :param thresholds: Overrides of :data:`DEFAULT_THRESHOLDS` (and ``triangles``: (least, most);
        ``silhouette``: the least IoU in every view and region). Without one, a threshold the
        label store holds for this tier and kind (and view and region) wins over the default.
    :param origin: Row order of arrays in ``concept``: 'TOP' or 'BOTTOM'; required when it holds any.
    :param record: Write the results to the label store and tag the roots; False for a copy that
        is not an asset of its own (a defect benchmark's broken copies).
    :return: ``passed`` (no check failed: one that could not measure, ``passed`` None, does not
        fail), ``tier``, ``kind``, ``checks`` (``{"gate": "G1", "name", "passed", "value",
        "threshold", "view", "region", "detail"}`` each), ``advisory`` (learned scores: none yet)
        and ``asset_id``.
    :raises ValueError: For a bad tier, kind, size, threshold or concept, or objects holding no
        mesh with faces.
    """
    every, roots = _asset_objects(objects)
    level = _choice(tier, "tier", TIERS)
    sort = _choice(kind, "kind", KINDS)
    size = whole(texture_size, "texture_size", low=1)
    tallest = number(character_height, "character_height", low=0.0, above=True)
    concepts = _concepts(concept, origin)
    if not isinstance(cast(object, record), bool):
        raise TypeError(f"record must be true or false, not {shown(record)}")
    meshes = _meshes(every)
    conn = agent_labels.connect()
    try:
        limits = _limits(thresholds, conn, level, sort)
        budget = limits.get("triangles", DEFAULT_BUDGETS.get((level, sort)))
        with ExitStack() as cleanup:
            for obj in meshes:
                _ = outline_off(obj, cleanup)  # a render effect, not the mesh
            depsgraph = bpy.context.evaluated_depsgraph_get()
            shapes = [shape for obj in meshes if (shape := _shape(obj, depsgraph)).faces]
            if not shapes:
                raise ValueError(f"objects: {', '.join(repr(o.name) for o in meshes)} have no faces to check")
            meshes = [shape.obj for shape in shapes]
            outlines = _silhouettes(meshes, concepts, lambda view, region: _silhouette_limit(
                limits, conn, level, sort, view, region))
        reports = [health_report(obj, self_intersections=False) for obj in meshes]
        scene = _scene(shapes)
        checks: list[dict[str, Any]] = []
        open_edges = sum(s.open_edges for s in shapes)
        manifold = float(limits["manifold"])
        checks.append(_entry("manifold", None, open_edges, manifold, reason="vegetation is exempt") if sort == "vegetation"
                      else _entry("manifold", open_edges <= manifold, open_edges, manifold))
        winding = sum(int(r["inconsistent_winding_edges"]) for r in reports)
        checks.append(_entry("normals", winding <= float(limits["normals"]), winding, float(limits["normals"])))
        checks += _back_faces(scene, float(limits["back_faces"]), sort)
        scaled = sorted({issue.object for issue in export_check(meshes) if issue.code.startswith("SCALE_")})
        checks.append(_entry("scale", len(scaled) <= float(limits["scale"]), len(scaled), float(limits["scale"]),
                             objects=scaled))
        checks += _uv_checks(meshes, reports, size, limits, sort)
        checks += _size(scene, sort, tallest, limits)
        triangles = int(sum(len(s.tris) for s in shapes))
        if budget is None:
            checks.append(_entry("triangles", None, triangles, None, reason=f"no budget for {level} {sort}"))
        else:
            low, high = budget
            checks.append(_entry("triangles", low <= triangles <= high, triangles, [low, high]))
        if level == "T1" and sort == "character":
            checks += _hero_topology(meshes)
        checks += outlines
        if record:
            asset: str | None = _asset_for(roots)
            tagging = [root for root in roots if not root.get("agent_asset_id") and root.library is None]  # a linked object keeps no property
            for root in tagging:  # the roots first: a store row no object names could not be found again
                root["agent_asset_id"] = asset
            try:
                _ = conn.execute("BEGIN IMMEDIATE")
                _ = agent_labels.add_asset(conn, asset, name=", ".join(r.name for r in roots), source="blender",
                                           tier=level, kind=sort)
                _ = agent_labels.add_gate_results(conn, asset, [_store_row(c) for c in checks])
                _ = conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    _ = conn.execute("ROLLBACK")
                for root in tagging:
                    del root["agent_asset_id"]
                raise
        else:
            asset = _tagged(roots)
    finally:
        conn.close()
    return {"passed": all(c["passed"] is not False for c in checks), "tier": level, "kind": sort, "checks": checks,
            "advisory": [], "asset_id": asset}


def _report_checks(reports: object) -> list[tuple[str, str, list[Mapping[str, Any]]]]:
    """Each report's tier, kind and checks, else an error naming ``reports``."""
    if isinstance(reports, (str, bytes, Mapping)) or not isinstance(reports, Sequence):
        raise TypeError(f"reports must be a list of check results, not {shown(reports)}")
    given = reports
    if len(given) < _LEAST_REPORTS:
        raise ValueError(f"reports: calibrating needs at least {_LEAST_REPORTS} accepted assets' reports, not "
                         f"{len(given)}")
    found: list[tuple[str, str, list[Mapping[str, Any]]]] = []
    for index, report in enumerate(given):
        if not isinstance(report, Mapping):
            raise TypeError(f"reports[{index}] must be a check result, not {shown(report)}")
        fields = cast(Mapping[str, object], report)
        checks = fields.get("checks")
        if isinstance(checks, (str, bytes)) or not isinstance(checks, Sequence) or \
                not all(isinstance(c, Mapping) for c in checks):
            raise TypeError(f"reports[{index}]['checks'] must be a list of checks, not {shown(checks)}")
        tier = _choice(fields.get("tier"), f"reports[{index}]['tier']", TIERS)
        kind = _choice(fields.get("kind"), f"reports[{index}]['kind']", KINDS)
        found.append((tier, kind, list(cast(Sequence[Mapping[str, Any]], checks))))
    return found


@returns("thresholds", "n", nested={"thresholds": ("check", "view", "region", "tier", "kind", "value", "values")})
def calibrate(reports: Sequence[Mapping[str, Any]], *, quantile: float = 0.05, margin: float = 0.02) -> dict[str, Any]:
    """
    Set Gate 1's silhouette thresholds from accepted assets: per check, view and region, the
    ``quantile`` of the values the reports measured, less ``margin`` (and not under 0). They go
    to the label store's thresholds (source ``calibrated``) under the reports' tier and kind when
    they all share one, else for any; :func:`check` then uses them in place of
    :data:`DEFAULT_SILHOUETTE`. A view and region fewer than 5 reports measured is left as it was.

    :param reports: :func:`check` results of assets a person accepted: at least 5.
    :param quantile: Which quantile of the accepted values, 0 to 1 (0.05: all but the lowest 5 %).
    :param margin: How far under that quantile the threshold sits.
    :return: ``thresholds``: those set, ``{"check", "view", "region", "tier", "kind" ("" for
        any), "value", "values" (how many it came from)}`` each; ``n``: the reports.
    :raises ValueError: For fewer than 5 reports, or a quantile or margin out of range.
    """
    given = _report_checks(reports)
    share = number(quantile, "quantile", low=0.0, high=1.0)
    below = number(margin, "margin", low=0.0)
    groups: dict[tuple[str, str, str], tuple[list[float], set[str], set[str]]] = {}
    for tier, kind, checks in given:
        for entry in checks:
            name, value = entry.get("name"), entry.get("value")
            if name not in _CALIBRATED or value is None:
                continue
            key = (cast(str, name), str(entry.get("view") or ""), str(entry.get("region") or ""))
            values, tiers, kinds = groups.setdefault(key, ([], set(), set()))
            values.append(number(value, f"reports: {name} value"))
            tiers.add(tier)
            kinds.add(kind)
    rows: list[dict[str, Any]] = []
    for (name, view, region), (values, tiers, kinds) in sorted(groups.items()):
        if len(values) < _LEAST_REPORTS:
            continue
        value = round(max(0.0, float(np.quantile(values, share)) - below), 4)
        rows.append({"check": name, "view": view, "region": region, "tier": next(iter(tiers)) if len(tiers) == 1 else "",
                     "kind": next(iter(kinds)) if len(kinds) == 1 else "", "value": value, "values": len(values)})
    conn = agent_labels.connect()
    try:
        _ = conn.execute("BEGIN IMMEDIATE")
        try:
            for row in rows:
                agent_labels.set_threshold(conn, _GATE, row["check"], row["value"], tier=row["tier"], kind=row["kind"],
                                           view=row["view"], region=row["region"], source="calibrated")
        except BaseException:
            _ = conn.execute("ROLLBACK")
            raise
        _ = conn.execute("COMMIT")
    finally:
        conn.close()
    return {"thresholds": rows, "n": len(given)}


@returns(dynamic=True)  # view names, then region names
def concept_masks(objects: bpy.types.Object | Sequence[bpy.types.Object],
                  views: Sequence[str] = ("front", "right", "back"), *,
                  yaws: Mapping[str, float] | None = None) -> dict[str, dict[str, Mask]]:
    """
    The asset's own silhouettes as a concept for :func:`check`: per view, each region's pixels
    (:data:`REGIONS`), top row first (``origin="TOP"``), drawn as the silhouette check draws them.
    A good asset's, to measure a changed copy against (the defect benchmark does). The scene is
    not changed.

    :param views: The views (``"side"`` means ``"right"``).
    :param yaws: A turn about the up axis per view, in degrees (-180 to 180), to draw that view
        at; a view not named is drawn at 0. :func:`check` draws each view at the turn that fits
        the concept best, its silhouette checks' ``detail["yaw"]``: given those, the asset is
        drawn as the check compared it.
    :raises TypeError: For ``views`` or ``yaws`` of the wrong type.
    :raises ValueError: For an unknown view, a yaw for a view not drawn or out of range, or
        objects holding no mesh with faces.
    """
    every, _roots = _asset_objects(objects)
    meshes = [obj for obj in _meshes(every) if isinstance(obj.data, bpy.types.Mesh) and len(obj.data.polygons)]
    if not meshes:
        raise ValueError(f"objects: {', '.join(repr(o.name) for o in every)} have no faces to draw")
    if isinstance(views, str) or not isinstance(cast(object, views), Sequence):
        raise TypeError(f"views must be a list of view names, not {shown(views)}")
    names = [_view_name(view) for view in views]
    turns: dict[str, float] = {}
    if yaws is not None:
        if not isinstance(cast(object, yaws), Mapping):
            raise TypeError(f"yaws must map view names to degrees, not {shown(yaws)}")
        for key, value in cast(Mapping[object, object], yaws).items():
            name = _view_name(key)
            if name not in names:
                raise ValueError(f"yaws: view {key!r} is not drawn; views: {', '.join(names)}")
            turns[name] = number(value, f"yaws[{key!r}]", low=-180.0, high=180.0)
    found: dict[str, dict[str, Mask]] = {}
    with ExitStack() as cleanup:
        for obj in meshes:
            _ = outline_off(obj, cleanup)
        for name in names:
            found[name] = _regions(_buffer(meshes, name, turns.get(name, 0.0), _SILHOUETTE_SIZE, (PART_ATTRIBUTE,)))
    return found


def asset_of(objects: bpy.types.Object | Sequence[bpy.types.Object]) -> str:
    """
    The id of the asset ``objects`` (with their descendants) make, changing nothing: the roots'
    ``agent_asset_id``, else the nearest tagged ancestor's, else the one id their descendants
    carry, else one made as :func:`tag_asset` makes it (from the file and the roots' names in a
    saved file, else a unique one).
    """
    _every, roots = _asset_objects(objects)
    return _asset_for(roots)


def tag_asset(objects: bpy.types.Object | Sequence[bpy.types.Object], *, tier: str, kind: str,
              asset_id: str | None = None) -> str:
    """
    Mark ``objects`` (with their descendants) as one asset: its root objects get ``agent_tier``,
    ``agent_kind`` and ``agent_asset_id``, and the label store records it. One asset keeps one
    id whichever of its objects are named: a rig's meshes take the rig's id, and a rig takes the
    id its meshes were given.

    :param tier: ``T1``, ``T2`` or ``T3``.
    :param kind: One of :data:`KINDS`.
    :param asset_id: The id to give it; None keeps the id it has (as :func:`asset_of` finds it),
        else makes one (from the file and the roots' names in a saved file, else a unique one).
    :return: The asset's id.
    """
    _every, roots = _asset_objects(objects)
    level = _choice(tier, "tier", TIERS)
    sort = _choice(kind, "kind", KINDS)
    if asset_id is not None and (not isinstance(cast(object, asset_id), str) or not asset_id):
        raise TypeError(f"asset_id must be a non-empty string or None, not {shown(asset_id)}")
    asset = asset_id or _asset_for(roots)
    keys = ("agent_tier", "agent_kind", "agent_asset_id")
    held = [{key: root[key] for key in keys if key in root} for root in roots]
    try:
        for root in roots:  # the roots first: a store row no object names could not be found again
            root["agent_tier"] = level
            root["agent_kind"] = sort
            root["agent_asset_id"] = asset
        conn = agent_labels.connect()
        try:
            _ = agent_labels.add_asset(conn, asset, name=", ".join(r.name for r in roots), source="blender",
                                       tier=level, kind=sort)
        finally:
            conn.close()
    except BaseException:
        for root, had in zip(roots, held, strict=True):
            for key in keys:
                if key in had:
                    root[key] = had[key]
                elif key in root:
                    del root[key]
        raise
    return asset


_IMPLICIT_VERDICTS = {"promoted": "ACCEPT", "regenerated": "REJECT"}


@returns("asset_id", "event", "table", "id", "weight")
def record_implicit(asset_id: str, event: str, *, pair: str | None = None) -> dict[str, Any]:
    """
    Record what the pipeline did with an asset as an implicit label, weighted below an explicit
    verdict's 1.0 (``agent_labels.IMPLICIT_WEIGHT``): a ``promoted`` asset gets an ``ACCEPT``
    label, a ``regenerated`` one a ``REJECT`` label, and a ``polish_win`` (the polished
    ``asset_id`` beat the version it came from) a pair, ``asset_id`` the winner over ``pair``.

    :param asset_id: The asset's id.
    :param event: ``promoted``, ``regenerated`` or ``polish_win``.
    :param pair: For ``polish_win`` only: the id of the version it beat.
    :return: ``asset_id``, ``event``, ``table`` (``labels`` or ``pairs``), the row's ``id`` and
        its ``weight``.
    """
    conn = agent_labels.connect()
    try:
        return _implicit(conn, asset_id, event, pair=pair)
    finally:
        conn.close()


def _implicit(conn: Any, asset_id: str, event: str, *, pair: str | None = None) -> dict[str, Any]:
    """:func:`record_implicit` on connection ``conn``, in its transaction when one is open (a
    refinement loop writes a kept step's labels with the step)."""
    if not isinstance(cast(object, asset_id), str) or not asset_id:
        raise TypeError(f"asset_id must be a non-empty string, not {shown(asset_id)}")
    happened = _choice(event, "event", tuple(agent_labels.IMPLICIT_WEIGHT))
    if happened == "polish_win":
        if not isinstance(cast(object, pair), str) or not pair:
            raise ValueError(f"pair must name the version a polish_win beat, not {shown(pair)}")
        if pair == asset_id:
            raise ValueError(f"pair must be another version than asset_id {asset_id!r}")
    elif pair is not None:
        raise ValueError(f"pair is only for polish_win, not {happened}")
    if happened == "polish_win":
        table = "pairs"
        row = agent_labels.add_pair(conn, asset_id, cast(str, pair), "A", consistent=True, source="implicit",
                                    event=happened)
    else:
        table = "labels"
        row = agent_labels.add_label(conn, asset_id, _IMPLICIT_VERDICTS[happened], source="implicit",
                                     event=happened)
    return {"asset_id": asset_id, "event": happened, "table": table, "id": row,
            "weight": agent_labels.IMPLICIT_WEIGHT[happened]}


#: The encoder panels :func:`record_sheets` draws: CLAY (DINOv2's) and TOON (SigLIP 2's, which
#: the taste critic reads when there is no Unreal lookdev).
SHEET_PANELS: tuple[str, ...] = ("CLAY", "TOON")


@returns("asset_id", "folder", "diagnostic", "panels", "sheets")
def record_sheets(objects: bpy.types.Object | Sequence[bpy.types.Object], *,
                  views: str | Sequence[str] = "TURNTABLE_8", size: int = 256) -> dict[str, Any]:
    """
    Draw a tagged asset's sheets and record them in the label store: its diagnostic sheet
    (``agent.snapshot.diagnostic_sheet``, kind ``diagnostic``: the picture the triage app shows)
    and its encoder panels (``agent.snapshot.panels`` in :data:`SHEET_PANELS`, kind ``panels``:
    the listing the taste critic trains on), in a new folder
    ``labels_dir()/sheets/<asset id>/<UTC time>``. The scene is not changed; when drawing fails,
    nothing is written or recorded.

    :param objects: The asset: objects and their descendants, tagged (:func:`tag_asset` or
        :func:`check` tags them; as :func:`asset_of` finds the id).
    :param views: Views and turntable presets, or one preset (default 8 round the asset).
    :param size: Pixels per panel side, 32 to 1024.
    :return: ``asset_id``, ``folder``, ``diagnostic`` (the sheet's PNG), ``panels`` (the
        ``panels.json`` listing) and ``sheets`` (each kind's row id).
    :raises ValueError: For an asset that is not tagged, objects holding no mesh, an unknown view
        or a size out of range.
    """
    every, roots = _asset_objects(objects)
    meshes = _meshes(every)
    asset = _tagged(roots)
    if asset is None:
        raise ValueError(f"objects: {', '.join(repr(r.name) for r in roots)} are not a tagged asset; tag it first "
                         "(tag_asset, or check)")
    cell = whole(size, "size", low=32, high=1024)
    shown_views = resolve_views(views)
    if not shown_views:
        raise ValueError("views is empty")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    folder = ((agent_labels.labels_dir() / "sheets").resolve() / re.sub(r"[^A-Za-z0-9_-]", "_", asset)
              / f"{stamp}-{uuid.uuid4().hex[:6]}")
    folder.mkdir(parents=True)
    try:
        sheet = diagnostic_sheet(meshes, views=shown_views, size=cell, filepath=str(folder / "diagnostic.png"))
        drawn = encoder_panels(meshes, views=shown_views, passes=SHEET_PANELS, size=cell, folder=str(folder / "panels"))
        conn = agent_labels.connect()
        try:
            _ = conn.execute("BEGIN IMMEDIATE")
            try:
                ids = {"diagnostic": agent_labels.add_sheet(conn, asset, str(sheet["filepath"]), kind="diagnostic"),
                       "panels": agent_labels.add_sheet(conn, asset, str(drawn["listing"]), kind="panels")}
            except BaseException:
                _ = conn.execute("ROLLBACK")
                raise
            _ = conn.execute("COMMIT")
        finally:
            conn.close()
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return {"asset_id": asset, "folder": str(folder), "diagnostic": str(sheet["filepath"]),
            "panels": str(drawn["listing"]), "sheets": ids}
