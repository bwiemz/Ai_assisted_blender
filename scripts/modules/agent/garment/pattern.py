# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Garment patterns: flat panels cut from fabric, the seams that join their edges, and the mesh
they make.

A panel's outline is a list of points in metres, counter-clockwise, in the panel's own flat
"pattern space" (x right, y up, as on a cutting table). A seam joins a run of one panel's
outline (an "edge") to a run of another's, or of the same panel's (a tube). ``build_pattern``
turns them into one triangle mesh laid flat in the XY plane, panels side by side, whose UV map
``Pattern`` is the layout itself, so textures follow the fabric's grain. Templates give common
garments: ``skirt``, ``top``, ``sleeve`` and ``pants``.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

from .._numbers import finite, shown
from ..parts import NAME_PATTERN, check_name, stamp
from ..schema import suggest

__all__ = (
    "PATTERN_UV",
    "Panel",
    "Seam",
    "build_pattern",
    "edge_length",
    "layout",
    "pants",
    "pattern_of",
    "seam_pairs",
    "skirt",
    "sleeve",
    "to_svg",
    "top",
)

Point = tuple[float, float]
Floats = npt.NDArray[np.float64]

#: Name of the UV map that holds the flat layout.
PATTERN_UV = "Pattern"

_LAYOUT_GAP = 0.05  # metres between panels in the flat layout


@dataclass(frozen=True)
class Panel:
    """
    A flat piece of fabric.

    :param name: Unique within a garment. It also names the vertex group of the panel's vertices.
    :param outline: Points in metres, counter-clockwise, not repeating the first point at the
        end. Give curves as many points.
    :param grain: Direction of the warp (the lengthwise grain), in radians counter-clockwise
        from +Y. Fabric stretches least along the warp.
    :param fabric: A name from ``agent.garment.FABRICS``.
    """

    name: str
    outline: tuple[Point, ...]
    grain: float = 0.0
    fabric: str = "cotton"

    def __post_init__(self) -> None:
        object.__setattr__(self, "outline", tuple((float(x), float(y)) for x, y in self.outline))


@dataclass(frozen=True)
class Seam:
    """
    Joins an edge of panel ``a`` to an edge of panel ``b`` (``b`` may be ``a``, for a tube).

    An edge ``(start, end)`` is the run of outline points from index ``start`` to index
    ``end`` counter-clockwise: indices increase and wrap past the last point, so on a
    6-point outline ``(4, 1)`` is points 4, 5, 0, 1. With ``reverse`` (the default), ``b``'s
    edge is joined end-to-start, as when two counter-clockwise panels are laid face to face:
    the start of ``a``'s edge meets the end of ``b``'s.
    """

    a: str
    a_edge: tuple[int, int]
    b: str
    b_edge: tuple[int, int]
    reverse: bool = True


# --------------------------------------------------------------------------------------------
# Geometry


def _area(points: Floats) -> float:
    x, y = points[:, 0], points[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def _cross(o: Floats, a: Floats, b: Floats) -> float:
    return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))


def _segments_cross(p1: Floats, p2: Floats, q1: Floats, q2: Floats) -> bool:
    d1, d2 = _cross(q1, q2, p1), _cross(q1, q2, p2)
    d3, d4 = _cross(p1, p2, q1), _cross(p1, p2, q2)
    return (d1 * d2 < 0.0) and (d3 * d4 < 0.0)


def _edge_segments(count: int, edge: tuple[int, int]) -> list[int]:
    """Outline segments (segment k runs from point k to point k + 1) along ``edge``."""
    start, end = edge
    return [(start + k) % count for k in range((end - start) % count)]


def _edge_points(points: Floats, edge: tuple[int, int]) -> Floats:
    count = len(points)
    start, end = edge
    return points[[(start + k) % count for k in range((end - start) % count + 1)]]


def _polyline_length(points: Floats) -> float:
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def _resample(points: Floats, segments: int) -> Floats:
    """``segments + 1`` points evenly spaced by arc length along a polyline."""
    lengths = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    targets = np.linspace(0.0, lengths[-1], segments + 1)
    return np.stack([np.interp(targets, lengths, points[:, 0]), np.interp(targets, lengths, points[:, 1])],
                    axis=1)


def _inside(points: Floats, polygon: Floats) -> npt.NDArray[np.bool_]:
    """Even-odd point-in-polygon test for many points."""
    x, y = points[:, 0:1], points[:, 1:2]
    ax, ay = polygon[:, 0], polygon[:, 1]
    bx, by = np.roll(ax, -1), np.roll(ay, -1)
    straddles = (ay > y) != (by > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        cross_x = ax + (y - ay) * (bx - ax) / (by - ay)
    return (np.count_nonzero(straddles & (x < cross_x), axis=1) % 2) == 1


def _distance_to_polygon(points: Floats, polygon: Floats) -> Floats:
    a = polygon[None, :, :]
    b = np.roll(polygon, -1, axis=0)[None, :, :]
    p = points[:, None, :]
    ab = b - a
    t = np.clip(np.sum((p - a) * ab, axis=2) / np.maximum(np.sum(ab * ab, axis=2), 1e-30), 0.0, 1.0)
    closest = a + ab * t[:, :, None]
    return np.sqrt(np.min(np.sum((p - closest) ** 2, axis=2), axis=1))


# --------------------------------------------------------------------------------------------
# Validation


def _check(panels: Sequence[Panel], seams: Sequence[Seam]) -> dict[str, int]:
    """Panel name to its index, after checking the panels and seams."""
    by_name: dict[str, int] = {}
    for index, panel in enumerate(panels):
        # Callers over MCP pass whatever their JSON held.
        if not isinstance(panel, Panel):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"panels[{index}] is a {type(panel).__name__}, not a Panel")
        if panel.name in by_name:
            raise ValueError(f"two panels are named {panel.name!r}")
        by_name[panel.name] = index
        points = np.array(panel.outline, dtype=np.float64).reshape(-1, 2)
        if len(points) < 3:
            raise ValueError(f"panel {panel.name!r} has {len(points)} outline points; it needs at least 3")
        if not np.isfinite(points).all():
            raise ValueError(f"panel {panel.name!r} has a point that is not finite")
        area = _area(points)
        if area == 0.0:
            raise ValueError(f"panel {panel.name!r} has no area")
        if area < 0.0:
            raise ValueError(f"panel {panel.name!r}'s outline runs clockwise; give it counter-clockwise")
        count = len(points)
        for i in range(count):
            for j in range(i + 2, count):
                if i == 0 and j == count - 1:
                    continue  # neighbours through the wrap
                if _segments_cross(points[i], points[(i + 1) % count], points[j], points[(j + 1) % count]):
                    raise ValueError(f"panel {panel.name!r}'s outline crosses itself "
                                     f"(segments {i}-{(i + 1) % count} and {j}-{(j + 1) % count})")
    owners: dict[tuple[str, int], int] = {}
    for index, seam in enumerate(seams):
        for side, name, edge in (("a", seam.a, seam.a_edge), ("b", seam.b, seam.b_edge)):
            if name not in by_name:
                raise ValueError(f"seams[{index}].{side}: no panel {name!r}{suggest(name, by_name)}")
            count = len(panels[by_name[name]].outline)
            start, end = edge
            if not (0 <= start < count and 0 <= end < count):
                raise ValueError(f"seams[{index}].{side}_edge {edge} is out of range for panel {name!r} "
                                 f"({count} points)")
            if start == end:
                raise ValueError(f"seams[{index}].{side}_edge {edge} is empty: start and end are the same point")
            for segment in _edge_segments(count, edge):
                other = owners.setdefault((name, segment), index)
                if other != index or (seam.a == seam.b and side == "b" and segment in
                                      _edge_segments(count, seam.a_edge)):
                    raise ValueError(f"seams[{index}] and seams[{other}] both use segment {segment} of "
                                     f"panel {name!r}")
    return by_name


def edge_length(panel: Panel, edge: tuple[int, int]) -> float:
    """Length in metres of an edge ``(start, end)`` of ``panel``'s outline (see ``Seam``)."""
    return _polyline_length(_edge_points(np.array(panel.outline, dtype=np.float64), edge))


def layout(panels: Sequence[Panel]) -> list[tuple[float, float]]:
    """
    Where each panel goes in the flat layout: offsets that put the panels side by side along
    +X with their bounding boxes' bottoms on y = 0, 5 cm apart. Used by ``build_pattern`` and
    ``to_svg``.
    """
    offsets: list[tuple[float, float]] = []
    cursor = 0.0
    for panel in panels:
        points = np.array(panel.outline, dtype=np.float64)
        low, high = points.min(axis=0), points.max(axis=0)
        offsets.append((cursor - float(low[0]), -float(low[1])))
        cursor += float(high[0] - low[0]) + _LAYOUT_GAP
    return offsets


# --------------------------------------------------------------------------------------------
# Meshing


@dataclass
class _Sampled:
    points: Floats  # boundary then interior points, pattern space
    boundary: int  # how many of ``points`` are on the boundary (CCW, first)
    seam_side: dict[tuple[int, str], list[int]]  # (seam, "a"/"b") -> point indices, start to end


def _seam_segments(panels: Sequence[Panel], seams: Sequence[Seam], by_name: Mapping[str, int],
                   spacing: float) -> list[int]:
    counts: list[int] = []
    for seam in seams:
        length_a = edge_length(panels[by_name[seam.a]], seam.a_edge)
        length_b = edge_length(panels[by_name[seam.b]], seam.b_edge)
        counts.append(max(1, round(max(length_a, length_b) / spacing)))
    return counts


def _sample_panel(panel: Panel, seams: Sequence[Seam], seam_counts: Sequence[int], spacing: float) -> _Sampled:
    outline = np.array(panel.outline, dtype=np.float64)
    count = len(outline)
    owner: list[tuple[int, str] | None] = [None] * count
    for index, seam in enumerate(seams):
        for side, name, edge in (("a", seam.a, seam.a_edge), ("b", seam.b, seam.b_edge)):
            if name == panel.name:
                for segment in _edge_segments(count, edge):
                    owner[segment] = (index, side)
    # Start the walk where the owner changes, so no run wraps past the start.
    first = next((k for k in range(count) if owner[k] != owner[k - 1]), 0)
    boundary: list[Floats] = []
    pending: list[tuple[int, str]] = []  # seam sides whose end point is the next run's start
    seam_side: dict[tuple[int, str], list[int]] = {}
    k = 0
    while k < count:
        segment = (first + k) % count
        run = 1
        while k + run < count and owner[(first + k + run) % count] == owner[segment]:
            run += 1
        start_index = sum(len(b) for b in boundary)
        for side in pending:
            seam_side[side].append(start_index)
        pending = []
        key = owner[segment]
        if key is None:
            for s in range(segment, segment + run):
                a, b = outline[s % count], outline[(s + 1) % count]
                steps = max(1, math.ceil(float(np.linalg.norm(b - a)) / spacing))
                t = np.arange(steps)[:, None] / steps
                boundary.append(a + (b - a) * t)
        else:
            points = _edge_points(outline, (segment, (segment + run) % count))
            sampled = _resample(points, seam_counts[key[0]])[:-1]
            boundary.append(sampled)
            seam_side[key] = list(range(start_index, start_index + len(sampled)))
            pending.append(key)
        k += run
    for side in pending:
        seam_side[side].append(0)  # the walk's last run ends where it began
    edge_points = np.concatenate(boundary)

    # Interior: a triangular lattice at ``spacing``, kept clear of the boundary.
    low, high = outline.min(axis=0), outline.max(axis=0)
    row = spacing * math.sqrt(3.0) / 2.0
    ys = np.arange(low[1] + row / 2.0, high[1], row)
    grid: list[Floats] = []
    for r, y in enumerate(ys):
        xs = np.arange(low[0] + (spacing / 2.0 if r % 2 else spacing / 4.0), high[0], spacing)
        grid.append(np.stack([xs, np.full(len(xs), y)], axis=1))
    interior = np.concatenate(grid) if grid else np.zeros((0, 2))
    if len(interior):
        keep = _inside(interior, edge_points)
        interior = interior[keep]
    if len(interior):
        interior = interior[_distance_to_polygon(interior, edge_points) > 0.6 * spacing]
    return _Sampled(np.concatenate([edge_points, interior]), len(edge_points), seam_side)


def _triangulate(sampled: _Sampled, spacing: float, name: str) -> npt.NDArray[np.int32]:
    coords = [Vector(p) for p in sampled.points]
    _, _, faces, orig_verts, _, _ = delaunay_2d_cdt(coords, [], [list(range(sampled.boundary))], 1,
                                                    spacing * 1e-4, True)
    to_input = [orig[0] if orig else -1 for orig in orig_verts]
    if -1 in to_input or len(to_input) != len(coords) or len(set(to_input)) != len(to_input):
        raise RuntimeError(f"triangulating panel {name!r} merged or added points; use a smaller edge_length")
    tris = np.array([[to_input[v] for v in face] for face in faces], dtype=np.int32)
    if len(tris) == 0 or tris.shape[1] != 3:
        raise RuntimeError(f"triangulating panel {name!r} gave no triangles")
    return tris


def build_pattern(panels: Sequence[Panel], seams: Sequence[Seam] = (), *, edge_length: float = 0.015,
                  name: str = "Garment", part: str | None = None) -> bpy.types.Object:
    """
    Mesh the panels into one garment object, laid flat in the XY plane (Z = 0), panels side by
    side as ``layout`` places them.

    Each seam's two edges are resampled to the same number of points, evenly spaced along each
    edge, so the seam joins point to point. Interiors are filled with near-equilateral triangles
    of side ``edge_length``.

    The object carries:

    - a vertex group per panel, named after it;
    - UV map ``Pattern``: the flat layout scaled into 0..1 by one factor, so every panel has
      the same texel density and the grain runs as drawn;
    - point attributes ``pattern_co`` (FLOAT2: the point in its panel's pattern space, metres)
      and ``panel`` (INT: the panel's index);
    - custom properties ``agent_seams`` (vertex index pairs, flattened), ``agent_seam_index``
      (the seam each pair belongs to), ``agent_pattern`` (the panels and seams as JSON; see
      ``pattern_of``) and ``agent_pattern_vertices`` (the vertex count the seams index into).

    The object is linked into the active collection, every face in one part (``agent.parts``):
    ``part``, or the garment's name as a part name (``Skirt`` -> ``skirt``; a side ending
    ``_L``/``.L``/``_R``/``.R`` kept as ``_L``/``_R``, for a pair of sleeves), or ``garment`` when
    the name makes none.

    :param edge_length: Target triangle side in metres.
    :param part: The part; None takes it from ``name``.
    :raises ValueError: For a panel with fewer than 3 points, a point that is not finite, no
        area, a clockwise or self-crossing outline, two panels of one name, a seam naming an
        unknown panel, an edge out of range or empty, or a segment used by two seams.
    """
    if not (finite(edge_length) and edge_length > 0.0):
        raise ValueError(f"edge_length must be positive, not {shown(edge_length)}")
    if not panels:
        raise ValueError("no panels")
    own_part = _garment_part(name) if part is None else check_name(part)
    by_name = _check(panels, seams)
    seam_counts = _seam_segments(panels, seams, by_name, edge_length)
    offsets = layout(panels)

    positions: list[Floats] = []
    pattern_co: list[Floats] = []
    panel_ids: list[npt.NDArray[np.int32]] = []
    tris: list[npt.NDArray[np.int32]] = []
    sides: dict[tuple[int, str], list[int]] = {}
    base = 0
    for index, panel in enumerate(panels):
        sampled = _sample_panel(panel, seams, seam_counts, edge_length)
        tris.append(_triangulate(sampled, edge_length, panel.name) + base)
        pattern_co.append(sampled.points)
        positions.append(sampled.points + np.array(offsets[index]))
        panel_ids.append(np.full(len(sampled.points), index, dtype=np.int32))
        for key, indices in sampled.seam_side.items():
            sides[key] = [base + i for i in indices]
        base += len(sampled.points)

    flat = np.concatenate(positions)
    faces = np.concatenate(tris)
    mesh = bpy.data.meshes.new(name)
    obj: bpy.types.Object | None = None
    try:
        verts3 = np.zeros((len(flat), 3), dtype=np.float32)
        verts3[:, :2] = flat
        mesh.vertices.add(len(flat))
        mesh.vertices.foreach_set("co", verts3.ravel())
        mesh.loops.add(len(faces) * 3)
        mesh.loops.foreach_set("vertex_index", faces.ravel())
        mesh.polygons.add(len(faces))
        mesh.polygons.foreach_set("loop_start", np.arange(0, len(faces) * 3, 3, dtype=np.int32))
        mesh.update(calc_edges=True)

        co_attr = mesh.attributes.new("pattern_co", 'FLOAT2', 'POINT')
        assert isinstance(co_attr, bpy.types.Float2Attribute)
        co_attr.data.foreach_set("vector", np.concatenate(pattern_co).astype(np.float32).ravel())
        panel_attr = mesh.attributes.new("panel", 'INT', 'POINT')
        assert isinstance(panel_attr, bpy.types.IntAttribute)
        panel_attr.data.foreach_set("value", np.concatenate(panel_ids))
        scale = 1.0 / max(float(np.ptp(flat[:, 0])), float(np.ptp(flat[:, 1])), 1e-9)
        uv = mesh.uv_layers.new(name=PATTERN_UV)
        assert uv is not None
        uv.data.foreach_set("uv", ((flat - flat.min(axis=0)) * scale)[faces.ravel()].astype(np.float32).ravel())

        obj = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(obj)
        _ = stamp(obj, own_part)
        all_ids = np.concatenate(panel_ids)
        for index, panel in enumerate(panels):
            group = obj.vertex_groups.new(name=panel.name)
            group.add(np.flatnonzero(all_ids == index).tolist(), 1.0, 'REPLACE')

        pairs: list[int] = []
        pair_seam: list[int] = []
        for index, seam in enumerate(seams):
            a, b = sides[(index, "a")], sides[(index, "b")]
            if seam.reverse:
                b = b[::-1]
            for va, vb in zip(a, b, strict=True):
                if va != vb:
                    pairs += [va, vb]
                    pair_seam.append(index)
        obj["agent_seams"] = pairs
        obj["agent_seam_index"] = pair_seam
        obj["agent_pattern_vertices"] = len(mesh.vertices)
        obj["agent_pattern"] = json.dumps({
            "panels": [{"name": p.name, "outline": [list(pt) for pt in p.outline], "grain": p.grain,
                        "fabric": p.fabric} for p in panels],
            "seams": [{"a": s.a, "a_edge": list(s.a_edge), "b": s.b, "b_edge": list(s.b_edge),
                       "reverse": s.reverse} for s in seams],
            "edge_length": edge_length,
        })
    except BaseException:
        if obj is not None:
            bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)
        raise
    return obj


def _garment_part(name: object) -> str:
    """The part a garment named ``name`` is in: its name as a part name, or ``garment``."""
    text = name if isinstance(name, str) else ""
    side = re.search(r"[._ ]([LRlr])$", text)
    stem = text[:side.start()] if side else text
    words = "_".join(re.findall(r"[a-z0-9]+", stem.lower()))
    label = f"{words}_{side.group(1).upper()}" if side and words else words
    return label if re.fullmatch(NAME_PATTERN, label) else "garment"


def pattern_of(obj: bpy.types.Object) -> tuple[list[Panel], list[Seam]]:
    """The panels and seams ``build_pattern`` made ``obj`` from."""
    if "agent_pattern" not in obj:
        raise ValueError(f"{obj.name!r} was not made by agent.garment.build_pattern")
    text = obj["agent_pattern"]
    if not isinstance(text, str):
        raise TypeError(f"{obj.name!r}'s agent_pattern property is a {type(text).__name__}, not JSON text")
    data: dict[str, Any] = json.loads(text)
    panels = [Panel(p["name"], tuple((x, y) for x, y in p["outline"]), p["grain"], p["fabric"])
              for p in data["panels"]]
    seams = [Seam(s["a"], (s["a_edge"][0], s["a_edge"][1]), s["b"], (s["b_edge"][0], s["b_edge"][1]),
                  s["reverse"]) for s in data["seams"]]
    return panels, seams


def require_unchanged(obj: bpy.types.Object) -> None:
    """
    Raise ``ValueError`` if vertices were added to or removed from ``obj`` since
    ``build_pattern`` (or ``weld_seams``) recorded its count: its seam pairs and pattern
    attributes would then name the wrong vertices.
    """
    expected = obj.get("agent_pattern_vertices")
    mesh = obj.data
    if expected is None or not isinstance(mesh, bpy.types.Mesh):
        return
    if len(mesh.vertices) != expected:
        raise ValueError(f"{obj.name!r} has {len(mesh.vertices)} vertices but its pattern was built with {expected}; "
                         "rebuild it with agent.garment.build_pattern instead of editing its vertices")


def seam_pairs(obj: bpy.types.Object) -> npt.NDArray[np.int32]:
    """
    The vertex pairs ``build_pattern`` recorded for ``obj``'s seams, shape (S, 2).

    :raises ValueError: If it has none (it was not made by ``build_pattern``, or its seams were
        welded already), or its vertex count changed since.
    """
    pairs = obj.get("agent_seams")
    if pairs is None:
        why = "its seams were welded already" if obj.get("agent_welded") else "not made by agent.garment.build_pattern"
        raise ValueError(f"{obj.name!r} has no seams recorded ({why})")
    require_unchanged(obj)
    return np.array(list(pairs), dtype=np.int32).reshape(-1, 2)


# --------------------------------------------------------------------------------------------
# Pattern sheet


def to_svg(panels: Sequence[Panel], seams: Sequence[Seam], filepath: str | Path) -> Path:
    """
    Write the pattern as an SVG sheet in millimetres. Panels sit as ``layout`` places them,
    with their names and grain lines; each seam's two edges share a colour and a number.

    :return: The path written.
    :raises ValueError: As ``build_pattern`` does for bad panels or seams.
    """
    by_name = _check(panels, seams)
    offsets = layout(panels)
    mm = 1000.0
    placed = [np.array(p.outline) + np.array(o) for p, o in zip(panels, offsets, strict=True)]
    width = max(float(pts[:, 0].max()) for pts in placed) * mm + 20.0
    height = max(float(pts[:, 1].max()) for pts in placed) * mm + 20.0

    def xy(point: Sequence[float] | Floats) -> tuple[float, float]:
        return float(point[0]) * mm + 10.0, height - (float(point[1]) * mm + 10.0)

    svg = ET.Element("svg", {"xmlns": "http://www.w3.org/2000/svg", "width": f"{width:.1f}mm",
                             "height": f"{height:.1f}mm", "viewBox": f"0 0 {width:.1f} {height:.1f}"})
    for panel, points in zip(panels, placed, strict=True):
        path = "M " + " L ".join(f"{x:.2f},{y:.2f}" for x, y in map(xy, points)) + " Z"
        ET.SubElement(svg, "path", {"d": path, "fill": "#f4efe6", "stroke": "#222", "stroke-width": "0.5",
                                    "data-panel": panel.name})
        centre = points.mean(axis=0)
        cx, cy = xy(centre)
        ET.SubElement(svg, "text", {"x": f"{cx:.1f}", "y": f"{cy:.1f}", "font-size": "8",
                                    "text-anchor": "middle"}).text = panel.name
        span = 0.25 * float(min(np.ptp(points[:, 0]), np.ptp(points[:, 1])))
        direction = np.array([-math.sin(panel.grain), math.cos(panel.grain)]) * span
        (x1, y1), (x2, y2) = xy(centre - direction), xy(centre + direction)
        ET.SubElement(svg, "line", {"x1": f"{x1:.1f}", "y1": f"{y1 + 12:.1f}", "x2": f"{x2:.1f}",
                                    "y2": f"{y2 + 12:.1f}", "stroke": "#888", "stroke-dasharray": "3,2"})
    for index, seam in enumerate(seams):
        hue = (index * 0.618034) % 1.0
        colour = f"hsl({hue * 360:.0f},70%,40%)"
        for name, edge in ((seam.a, seam.a_edge), (seam.b, seam.b_edge)):
            p = by_name[name]
            points = _edge_points(placed[p], edge)
            ET.SubElement(svg, "polyline", {"points": " ".join(f"{x:.2f},{y:.2f}" for x, y in map(xy, points)),
                                            "fill": "none", "stroke": colour, "stroke-width": "1.5"})
            mx, my = xy(points[len(points) // 2])
            ET.SubElement(svg, "text", {"x": f"{mx:.1f}", "y": f"{my:.1f}", "font-size": "7",
                                        "fill": colour}).text = f"S{index + 1}"
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(svg).write(path, encoding="utf-8", xml_declaration=True)
    return path


# --------------------------------------------------------------------------------------------
# Templates

_Named = list[tuple[str, Point]]


def _panel(name: str, named: _Named, **kwargs: Any) -> tuple[Panel, dict[str, int]]:
    index = {label: i for i, (label, _) in enumerate(named) if label}
    return Panel(name, tuple(p for _, p in named), **kwargs), index


def _mirror(named: _Named) -> _Named:
    """Mirrored across x = 0, and reversed so it still runs counter-clockwise."""
    return [(label, (-x, y)) for label, (x, y) in reversed(named)]


def _arc(start: Point, end: Point, control: Point, steps: int) -> list[Point]:
    """Points strictly between ``start`` and ``end`` on a quadratic curve through ``control``."""
    points: list[Point] = []
    for k in range(1, steps):
        t = k / steps
        x = (1 - t) ** 2 * start[0] + 2 * (1 - t) * t * control[0] + t * t * end[0]
        y = (1 - t) ** 2 * start[1] + 2 * (1 - t) * t * control[1] + t * t * end[1]
        points.append((x, y))
    return points


def skirt(waist: float = 0.68, hip: float = 0.92, length: float = 0.45, *, flare: float = 0.3,
          panels: int = 2, hip_depth: float = 0.18, ease: float = 0.04,
          fabric: str = "cotton") -> tuple[list[Panel], list[Seam]]:
    """
    An A-line skirt of ``panels`` equal gores joined at their sides. Measurements are body
    circumferences in metres; ``ease`` is added to them. ``flare`` widens the hem by that share
    of the hip width. With two panels they are named ``front`` and ``back``, otherwise
    ``gore_0``, ``gore_1`` and so on, going round the body.

    :return: ``(panels, seams)`` for ``build_pattern``.
    """
    if panels < 2:
        raise ValueError(f"a skirt needs at least 2 panels, not {panels}")
    if not 0.0 < hip_depth < length:
        raise ValueError(f"hip_depth must be between 0 and length ({length}), not {hip_depth}")
    top = (waist + ease) / panels
    hip_w = (hip + ease) / panels
    hem = hip_w * (1.0 + flare)
    named: _Named = [("hem_l", (-hem / 2, 0.0)), ("hem_r", (hem / 2, 0.0)),
                     ("hip_r", (hip_w / 2, length - hip_depth)), ("waist_r", (top / 2, length)),
                     ("waist_l", (-top / 2, length)), ("hip_l", (-hip_w / 2, length - hip_depth))]
    names = ["front", "back"] if panels == 2 else [f"gore_{k}" for k in range(panels)]
    built = [_panel(n, named, fabric=fabric) for n in names]
    seams = []
    for k in range(panels):
        (a, ia), (b, ib) = built[k], built[(k + 1) % panels]
        seams.append(Seam(a.name, (ia["hem_r"], ia["waist_r"]), b.name, (ib["waist_l"], ib["hem_l"])))
    return [p for p, _ in built], seams


def top(chest: float = 0.86, waist: float = 0.70, length: float = 0.42, *, ease: float = 0.08,
        shoulder: float = 0.36, neck: float = 0.16, front_neck_depth: float = 0.08,
        back_neck_depth: float = 0.02, armhole_depth: float = 0.19, shoulder_slope: float = 0.04,
        hem: float | None = None, hem_drop: float = 0.0, fabric: str = "cotton") -> tuple[list[Panel], list[Seam]]:
    """
    A sleeveless top (bodice): ``front`` and ``back`` panels joined at the sides and
    shoulders, with curved armholes and neckline left open. Measurements in metres:
    ``chest`` and ``waist`` are body circumferences (``ease`` added), ``shoulder`` and ``neck``
    are widths across the back, ``length`` runs from the hem to the base of the neck. ``hem_drop``
    is how far the hem lies below the waist and ``hem`` the body's circumference there (``ease``
    added; None: the waist's): a long top with a hem no wider than the waist rides up.

    :return: ``(panels, seams)`` for ``build_pattern``.
    """
    chest_w = (chest + ease) / 4.0
    waist_w = (waist + ease) / 4.0
    arm_y = length - armhole_depth
    if hem_drop < 0.0 or (hem_drop > 0.0 and hem_drop >= arm_y):
        raise ValueError(f"hem_drop must be at least 0 and leave the waist below the armholes ({arm_y}), not {hem_drop}")
    hem_w = waist_w if hem is None else (hem + ease) / 4.0
    tip = (shoulder / 2.0, length - shoulder_slope)

    def half(neck_depth: float) -> _Named:
        named: _Named = [("bottom_l", (-hem_w, 0.0)), ("bottom_r", (hem_w, 0.0))]
        if hem_drop > 0.0:
            named += [("waist_r", (waist_w, hem_drop))]
        named += [("arm_r", (chest_w, arm_y))]
        named += [("", p) for p in _arc((chest_w, arm_y), tip, (tip[0], arm_y + 0.02), 4)]
        named += [("shoulder_r", tip), ("neck_r", (neck / 2.0, length))]
        named += [("", p) for p in _arc((neck / 2.0, length), (0.0, length - neck_depth),
                                        (neck / 2.0, length - neck_depth), 3)]
        named += [("neck_c", (0.0, length - neck_depth))]
        named += [("", p) for p in _arc((0.0, length - neck_depth), (-neck / 2.0, length),
                                        (-neck / 2.0, length - neck_depth), 3)]
        named += [("neck_l", (-neck / 2.0, length)), ("shoulder_l", (-tip[0], tip[1]))]
        named += [("", p) for p in _arc((-tip[0], tip[1]), (-chest_w, arm_y), (-tip[0], arm_y + 0.02), 4)]
        named += [("arm_l", (-chest_w, arm_y))]
        if hem_drop > 0.0:
            named += [("waist_l", (-waist_w, hem_drop))]
        return named

    front, fi = _panel("front", half(front_neck_depth), fabric=fabric)
    back, bi = _panel("back", half(back_neck_depth), fabric=fabric)
    seams = [
        Seam("front", (fi["bottom_r"], fi["arm_r"]), "back", (bi["arm_l"], bi["bottom_l"])),
        Seam("back", (bi["bottom_r"], bi["arm_r"]), "front", (fi["arm_l"], fi["bottom_l"])),
        Seam("front", (fi["shoulder_r"], fi["neck_r"]), "back", (bi["neck_l"], bi["shoulder_l"])),
        Seam("back", (bi["shoulder_r"], bi["neck_r"]), "front", (fi["neck_l"], fi["shoulder_l"])),
    ]
    return [front, back], seams


def sleeve(upper_arm: float = 0.28, wrist: float = 0.17, length: float = 0.5, *, ease: float = 0.04,
           name: str = "sleeve", fabric: str = "cotton") -> tuple[list[Panel], list[Seam]]:
    """
    A detached sleeve: one tapered panel sewn into a tube along its underarm seam.
    ``upper_arm`` and ``wrist`` are circumferences in metres (``ease`` added).

    :return: ``(panels, seams)`` for ``build_pattern``.
    """
    top_w, bottom_w = upper_arm + ease, wrist + ease
    named: _Named = [("wrist_l", (-bottom_w / 2, 0.0)), ("wrist_r", (bottom_w / 2, 0.0)),
                     ("top_r", (top_w / 2, length)), ("top_l", (-top_w / 2, length))]
    panel, i = _panel(name, named, fabric=fabric)
    return [panel], [Seam(name, (i["wrist_r"], i["top_r"]), name, (i["top_l"], i["wrist_l"]))]


def pants(waist: float = 0.70, hip: float = 0.94, inseam: float = 0.72, outseam: float = 0.98, *,
          hem: float = 0.42, ease: float = 0.06, hip_depth: float = 0.18, crotch_front: float = 0.04,
          crotch_back: float = 0.07, fabric: str = "denim") -> tuple[list[Panel], list[Seam]]:
    """
    Trousers in four panels, ``front_r``, ``front_l``, ``back_r`` and ``back_l`` (``_r`` is
    the wearer's right leg), joined along the outseams, inseams and the centre front and back.
    ``waist``, ``hip`` and ``hem`` are circumferences in metres (``ease`` added to the first
    two); ``inseam`` and ``outseam`` are lengths from the hem.

    :return: ``(panels, seams)`` for ``build_pattern``.
    """
    if not 0.0 < inseam < outseam - hip_depth:
        raise ValueError("inseam must be positive and below the hip line (outseam - hip_depth)")
    hip_w = (hip + ease) / 4.0
    waist_w = (waist + ease) / 4.0
    hip_y = outseam - hip_depth

    def leg(extension: float) -> _Named:
        crotch = (hip_w + extension, inseam)
        centre = (hip_w, hip_y)
        named: _Named = [("hem_out", (0.0, 0.0)), ("hem_in", (hem / 2.0, 0.0)), ("crotch", crotch)]
        named += [("", p) for p in _arc(crotch, centre, (hip_w, inseam), 3)]
        named += [("centre_hip", centre), ("waist_c", (hip_w, outseam)),
                  ("waist_out", (hip_w - waist_w, outseam)), ("hip_out", (0.0, hip_y))]
        return named

    # Inner sides face +X on the base shape: the wearer's right leg seen from the front, and
    # the left leg seen from the back.
    front_r, fr = _panel("front_r", leg(crotch_front), fabric=fabric)
    front_l, fl = _panel("front_l", _mirror(leg(crotch_front)), fabric=fabric)
    back_l, bl = _panel("back_l", leg(crotch_back), fabric=fabric)
    back_r, br = _panel("back_r", _mirror(leg(crotch_back)), fabric=fabric)
    seams = [
        Seam("front_r", (fr["waist_out"], fr["hem_out"]), "back_r", (br["hem_out"], br["waist_out"])),
        Seam("front_r", (fr["hem_in"], fr["crotch"]), "back_r", (br["crotch"], br["hem_in"])),
        Seam("front_l", (fl["hem_out"], fl["waist_out"]), "back_l", (bl["waist_out"], bl["hem_out"])),
        Seam("front_l", (fl["crotch"], fl["hem_in"]), "back_l", (bl["hem_in"], bl["crotch"])),
        Seam("front_r", (fr["crotch"], fr["waist_c"]), "front_l", (fl["waist_c"], fl["crotch"])),
        Seam("back_l", (bl["crotch"], bl["waist_c"]), "back_r", (br["waist_c"], br["crotch"])),
    ]
    return [front_r, front_l, back_r, back_l], seams
