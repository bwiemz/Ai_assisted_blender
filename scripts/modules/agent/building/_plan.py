# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Shared by the building tools: footprints, outlines moved in or out, faces wound to look a given
way, the facade materials and finished objects.
"""

from __future__ import annotations

import functools
import json
import math
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector

from .._uvproject import world_align
from ..shapes.core import points, unrepeated

Floats = npt.NDArray[np.float64]
Colour = tuple[float, float, float, float]

#: The material slots, in order: walls (and reveals), trims (cornices, sills, pilasters, keystones,
#: risers, quoins), glass, frames (window and door frames, mullions, railings) and signs.
SLOTS: tuple[str, ...] = ("wall", "trim", "glass", "frame", "sign")
#: World-aligned UVs: texture pixels per metre, at this texture size.
TEXEL_DENSITY = 512.0
TEXTURE_SIZE = 2048
#: Each slot's material's viewport colour.
SLOT_COLOURS: dict[str, Colour] = {
    "wall": (0.72, 0.62, 0.52, 1.0), "trim": (0.86, 0.84, 0.78, 1.0), "glass": (0.16, 0.24, 0.32, 1.0),
    "frame": (0.18, 0.18, 0.2, 1.0), "sign": (0.55, 0.12, 0.1, 1.0)}
#: The custom property on a building's mesh that says what each of its materials is on.
_SLOTS_HELD = "agent_building_slots"
#: What else a style colours (``styles.COLOURED``): the material it has without one, and that one's colour.
PLAIN: dict[str, tuple[str, Colour]] = {
    "roof": ("AgentRoof", (0.24, 0.25, 0.28, 1.0)), "street": ("AgentCity_asphalt", (0.09, 0.09, 0.1, 1.0)),
    "pavement": ("AgentCity_pavement", (0.55, 0.54, 0.5, 1.0)), "yard": ("AgentCity_yard", (0.16, 0.22, 0.09, 1.0))}
WELD = 1e-5  # metres: vertices this close become one
_MOST_CORNERS = 256
_SHARPEST = math.radians(170.0)  # the most an outline may turn at a corner
_MOST_NAME = 255  # bytes: the most a name holds in this build


def named(prefix: str, suffix: str) -> str:
    """``prefix`` and ``suffix``, ``prefix`` cut (at a character) so the name fits Blender's 255 bytes whole."""
    room = max(_MOST_NAME - len(suffix.encode()), 0)
    return prefix.encode()[:room].decode(errors="ignore") + suffix


def _crossing(corners: Floats, after: Floats) -> tuple[int, int] | None:
    """The first two sides (corner to the one ``after`` it) of an outline that cross; touching ends do not count."""
    first, second = _apart(len(corners))
    a, b, c, d = corners[first].T, after[first].T, corners[second].T, after[second].T

    def side(p: Floats, along: Floats, r: Floats) -> Floats:
        return along[0] * (r[1] - p[1]) - along[1] * (r[0] - p[0])

    ab, cd = b - a, d - c
    crossed = (side(c, cd, a) * side(c, cd, b) < 0.0) & (side(a, ab, c) * side(a, ab, d) < 0.0)
    if not crossed.any():
        return None
    found = int(np.argmax(crossed))
    return int(first[found]), int(second[found])


@functools.lru_cache(maxsize=64)
def _apart(count: int) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """The pairs of an outline's ``count`` sides that share no corner."""
    first, second = np.triu_indices(count, 2)
    keep = second - first < count - 1
    return first[keep], second[keep]


@functools.lru_cache(maxsize=64)
def _around(count: int) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """The indices of an outline's following and preceding corners."""
    return (np.arange(count) + 1) % count, (np.arange(count) - 1) % count


def footprint(value: object, arg: str = "footprint") -> tuple[Floats, float]:
    """
    An outline given as (x, y) points or level (x, y, z) ones: its corners, counter-clockwise
    (N, 2), and its height, else an error naming ``arg``. It must enclose an area, not cross
    itself and not turn back on itself at a corner.
    """
    try:
        dims = len(cast(Sequence[Sequence[object]], value)[0])  # ``points`` names any other shape
    except (TypeError, IndexError, KeyError):
        dims = 2
    array = unrepeated(points(value, arg, 3 if dims == 3 else 2, least=3), 3)
    if len(array) > _MOST_CORNERS:
        raise ValueError(f"{arg} has {len(array)} corners, over the {_MOST_CORNERS} a building takes")
    size = max(float((array[:, :2].max(axis=0) - array[:, :2].min(axis=0)).max()), 1e-9)
    level = 0.0
    if array.shape[1] == 3:
        if float(np.ptp(array[:, 2])) > 1e-6 * max(size, 1.0):
            raise ValueError(f"{arg}: its points must be level (all at one height)")
        level = float(array[0, 2])
    corners = array[:, :2].copy()
    following, preceding = _around(len(corners))
    after = corners[following]
    area = 0.5 * float((corners[:, 0] * after[:, 1] - after[:, 0] * corners[:, 1]).sum())
    if abs(area) < 1e-9 * size * size:
        raise ValueError(f"{arg}: its points enclose no area")
    if area < 0.0:
        corners = corners[::-1].copy()
        after = corners[following]
    edges = after - corners
    lengths = np.sqrt((edges * edges).sum(axis=1))
    if float(lengths.min()) < 1e-6:
        raise ValueError(f"{arg}: two of its points are in the same place")
    count = len(corners)
    if (crossing := _crossing(corners, after)) is not None:
        raise ValueError(f"{arg}: its sides {crossing[0]} and {crossing[1]} cross")
    # A corner (rows) on a side (columns) not its own pinches the outline (no proper crossing).
    away = corners[:, None] - corners
    along = np.minimum(np.maximum((away * edges).sum(axis=2) / lengths**2, 0.0), 1.0)
    short = along[..., None] * edges - away
    gaps = (short * short).sum(axis=2)  # squared
    own = np.arange(count)
    gaps[own, own] = gaps[own, preceding] = np.inf
    if float(gaps.min()) < WELD * WELD:
        k = int(np.flatnonzero(gaps.min(axis=1) < WELD * WELD)[0])
        side = int(np.argmin(gaps[k]))
        raise ValueError(f"{arg}: its corner {k} touches its side {side} (from corner {side} to "
                         f"{(side + 1) % count}): an outline must not pinch")
    unit = edges / lengths[:, None]
    before = unit[preceding]
    turns = np.abs(np.arctan2(before[:, 0] * unit[:, 1] - before[:, 1] * unit[:, 0], (before * unit).sum(axis=1)))
    if float(turns.max()) > _SHARPEST:
        raise ValueError(f"{arg}: it turns back on itself at corner {int(np.flatnonzero(turns > _SHARPEST)[0])}")
    return corners, level


def inset(corners: Floats, d: float) -> Floats:
    """
    A counter-clockwise outline moved ``d`` inward (outward for d < 0), its corners mitred; an
    error naming the footprint when a side would turn back (an outline too narrow, or a side too
    short, for the move).
    """
    edges = np.roll(corners, -1, axis=0) - corners
    unit = edges / np.linalg.norm(edges, axis=1)[:, None]
    inward = np.column_stack([-unit[:, 1], unit[:, 0]])  # left of each side: inside a counter-clockwise outline
    before = np.roll(inward, 1, axis=0)
    moved = corners + d * (before + inward) / (1.0 + np.sum(before * inward, axis=1))[:, None]
    turned = np.flatnonzero(np.sum((np.roll(moved, -1, axis=0) - moved) * edges, axis=1) <= 0.0)
    if len(turned):
        raise ValueError(f"footprint: moved {abs(d):g} m {'in' if d > 0.0 else 'out'}, its side {int(turned[0])} "
                         "turns back: it is too narrow there (or the side too short)")
    return moved


@dataclass(frozen=True)
class Look:
    """
    What a surface looks like: a plain colour, or a material of ``agent.materials``.

    :ivar colour: Linear red, green and blue; None for a material.
    :ivar glow: How brightly it shines in its colour, 0 for not at all.
    :ivar material: A name in ``agent.materials.READY`` or ``KINDS``.
    :ivar settings: The settings to give the material, as (name, value).
    """

    colour: tuple[float, float, float] | None = None
    glow: float = 0.0
    material: str = ""
    settings: tuple[tuple[str, Any], ...] = ()


def slot_materials(created: list[bpy.types.Material], looks: Mapping[str, Look] | None = None
                   ) -> list[bpy.types.Material]:
    """The facades' materials in ``SLOTS`` order: ``AgentFacade_<slot>``, or one of a style's ``looks`` (``look_material``),
    each made when missing (and added to ``created``)."""
    return [look_material(slot, (looks or {}).get(slot), created) for slot in SLOTS]


def look_material(slot: str, look: Look | None, created: list[bpy.types.Material]) -> bpy.types.Material:
    """
    The material of a slot, or of one of ``PLAIN``: the plain one all buildings share, or the one all that
    have this look there share. Its name tells the look, so it is found again, and made when missing
    (and added to ``created``).
    """
    plain, colour = PLAIN[slot] if slot in PLAIN else (f"AgentFacade_{slot}", SLOT_COLOURS[slot])
    if look is None:
        return materials([(plain, colour)], created)[0]
    if look.colour is not None:
        shown = "".join(f"{round(255.0 * encoded(v)):02X}" for v in look.colour)
        name = f"{plain}_{shown}" + (f"_{look.glow:g}" if look.glow > 0.0 else "")
        made = bpy.data.materials.get(name) is None
        found = materials([(name, (*look.colour, 1.0))], created)[0]
        if made and look.glow > 0.0:
            shader = _shader(found)
            shader.inputs["Emission Color"].default_value = (*look.colour, 1.0)
            shader.inputs["Emission Strength"].default_value = look.glow
        return found
    settings = json.dumps(look.settings)
    name = f"{plain}_{look.material}" + (f"_{zlib.crc32(settings.encode()):08X}" if look.settings else "")
    known = bpy.data.materials.get(name)
    if known is None:
        from ..materials import make

        known = bpy.data.materials[make(look.material, dict(look.settings), name=name)["material"]]
        created.append(known)
    return known


def encoded(value: float) -> float:
    """A linear value as a screen has it."""
    return 12.92 * value if value <= 0.0031308 else 1.055 * value ** (1.0 / 2.4) - 0.055


def _slots_by_name(mesh: bpy.types.Mesh) -> list[str]:
    begins = {**{slot: f"AgentFacade_{slot}" for slot in SLOTS}, **{slot: name for slot, (name, _colour) in PLAIN.items()}}
    return [next((slot for slot, begin in begins.items() if material is not None and material.name.startswith(begin)), "")
            for material in mesh.materials]


def mark_slots(mesh: bpy.types.Mesh) -> None:
    """Note what each of a building's materials is on (a slot, or one of ``PLAIN``), told by the names they were just
    given: for when others are put in their place."""
    mesh[_SLOTS_HELD] = json.dumps(_slots_by_name(mesh))


def slots_of(mesh: bpy.types.Mesh) -> list[str]:
    """What each of a building's materials is on, as ``mark_slots`` noted it, else by their names; ``""`` for others."""
    held = mesh.get(_SLOTS_HELD)
    return cast("list[str]", json.loads(held)) if isinstance(held, str) else _slots_by_name(mesh)


def _shader(material: bpy.types.Material) -> Any:  # its sockets' values are not in the stubs
    """A new material's shader."""
    tree = cast(bpy.types.NodeTree, material.node_tree)
    return next(node for node in tree.nodes if node.bl_idname == "ShaderNodeBsdfPrincipled")


def materials(specs: Sequence[tuple[str, Colour]], created: list[bpy.types.Material]) -> list[bpy.types.Material]:
    """The materials named in ``specs``, each made with its colour (in the viewport and rendered) when missing (and
    added to ``created``)."""
    found: list[bpy.types.Material] = []
    for name, colour in specs:
        material = bpy.data.materials.get(name)
        if material is None:
            material = bpy.data.materials.new(name)
            created.append(material)
            material.diffuse_color = colour
            shader = _shader(material)
            shader.inputs["Base Color"].default_value = colour
            shader.inputs["Roughness"].default_value = 0.12 if "_glass" in name else 0.8
        found.append(material)
    return found


class Faces:
    """A bmesh being built: faces wound to look a given way, each with its material index."""

    def __init__(self) -> None:
        self.bm: bmesh.types.BMesh = bmesh.new()
        self._unwound: list[int] = []  # solids' faces, which ``finish`` turns to look out

    def add(self, corners: Sequence[Sequence[float]], material: int, facing: Sequence[float]) -> bmesh.types.BMFace:
        return self._face([self.bm.verts.new(c) for c in corners], material, facing)

    def _face(self, verts: Sequence[bmesh.types.BMVert], material: int, facing: Sequence[float]) -> bmesh.types.BMFace:
        made = self.bm.faces.new(verts)
        made.normal_update()
        if made.normal.dot(Vector(facing)) < 0.0:
            made.normal_flip()
        made.material_index = material
        return made

    def solid(self, points: Sequence[Sequence[float]], polygons: Sequence[Sequence[int]], material: int) -> None:
        """A closed solid: ``points`` shared by its ``polygons`` (welded with nothing else), wound to look out by ``finish``."""
        verts = [self.bm.verts.new(point) for point in points]
        self._unwound += range(len(self.bm.faces), len(self.bm.faces) + len(polygons))
        for polygon in polygons:
            self.bm.faces.new([verts[i] for i in polygon]).material_index = material

    def prism(self, outline: Floats, z0: float, z1: float, material: int, *, hole: Floats | None = None,
              bottom: bool = True, outer: bool = True) -> None:
        """
        A prism on a counter-clockwise outline from ``z0`` up to ``z1``, its faces sharing their
        corners (a closed solid unless left open); with ``hole`` (the outline moved inward, corner
        for corner) a ring round it. ``bottom=False`` leaves it open below, ``outer=False`` a ring
        without its outer sides (a lining).
        """
        count = len(outline)
        made: dict[tuple[int, int, int], bmesh.types.BMVert] = {}

        def vert(ring: int, k: int, level: int) -> bmesh.types.BMVert:
            key = (ring, k % count, level)
            if key not in made:
                point = (outline if ring == 0 else cast(Floats, hole))[k % count]
                made[key] = self.bm.verts.new((float(point[0]), float(point[1]), (z0, z1)[level]))
            return made[key]

        rings = ([(0, 1.0)] if outer or hole is None else []) + ([] if hole is None else [(1, -1.0)])
        for ring, sign in rings:  # the outer sides look out, the hole's look into it
            points = outline if ring == 0 else cast(Floats, hole)
            for k in range(count):
                a, b = points[k], points[(k + 1) % count]
                normal = (sign * float(b[1] - a[1]), -sign * float(b[0] - a[0]), 0.0)
                _ = self._face((vert(ring, k, 0), vert(ring, k + 1, 0), vert(ring, k + 1, 1), vert(ring, k, 1)), material,
                               normal)
        for level, facing, wanted in ((1, 1.0, True), (0, -1.0, bottom)):
            if not wanted:
                continue
            if hole is None:
                _ = self._face([vert(0, k, level) for k in range(count)], material, (0.0, 0.0, facing))
                continue
            for k in range(count):
                corners = (vert(0, k, level), vert(0, k + 1, level), vert(1, k + 1, level), vert(1, k, level))
                _ = self._face(corners, material, (0.0, 0.0, facing))

    def free(self) -> None:
        self.bm.free()

    def finish(self, name: str, slots: Sequence[bpy.types.Material], collection: bpy.types.Collection, *,
               uvs: bool = True, weld: bool = True) -> bpy.types.Object:
        """
        The faces welded (unless ``weld`` is False: each piece is a closed solid of its own, and
        welding would join those that touch), flat, with world-aligned UVs (unless ``uvs`` is
        False: the caller laid its own), as a new object named ``name`` in ``collection``;
        nothing is left behind if that fails. Frees the bmesh.
        """
        try:
            if self._unwound:  # once for all: an operator passes over the whole bmesh, however few faces it is given
                self.bm.faces.ensure_lookup_table()
                _ = bmesh.ops.recalc_face_normals(self.bm, faces=[self.bm.faces[k] for k in self._unwound])
            if weld:
                _ = bmesh.ops.remove_doubles(self.bm, verts=list(self.bm.verts), dist=WELD)
            mesh = bpy.data.meshes.new(name)
            try:
                self.bm.to_mesh(mesh)
                mesh.polygons.foreach_set("use_smooth", np.zeros(len(mesh.polygons), dtype=np.bool_))
                if uvs:
                    world_align(mesh, TEXEL_DENSITY / TEXTURE_SIZE)
                mesh.update()
                for material in slots:
                    mesh.materials.append(material)
                obj = bpy.data.objects.new(name, mesh)
            except BaseException:
                bpy.data.meshes.remove(mesh)
                raise
            try:
                collection.objects.link(obj)
            except BaseException:
                bpy.data.objects.remove(obj)
                bpy.data.meshes.remove(mesh)
                raise
            return obj
        finally:
            self.bm.free()
