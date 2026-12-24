# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""A plain body of a kind of animal, to rig, sculpt and paint: one closed skin of quads, standing square."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise
from typing import Any

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import number, shown, whole
from ..schema import suggest
from .kinds import KINDS, Kind

__all__ = ("body", "kind_of", "standing")

#: How high in the trunk its underside's joints are, 0 at the belly and 1 at the back.
UNDER = 0.27
F32 = npt.NDArray[np.float32]
Floats = npt.NDArray[np.float64]


def kind_of(name: object) -> Kind:
    """
    A kind by name.

    :raises ValueError: For one there is not.
    """
    key = str(name).upper()
    if key not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}, not {shown(name)}{suggest(key, KINDS)}")
    return KINDS[key]


def standing(kind: Kind, scale: float) -> dict[str, tuple[float, float, float]]:
    """Where the joints of ``rig`` lie in a ``body`` (its mesh's ``agent_scale``): it faces -Y, its front feet at y = 0,
    its left side at +X."""
    points: dict[str, tuple[float, float, float]] = {}

    def put(name: str, place: tuple[float, float, float], side: float = 1.0) -> None:
        points[name] = (scale * place[1] * side, -scale * place[0], scale * place[2])

    for name, side in (("l", 1.0), ("r", -1.0)):
        for joint, place in zip(("scapula", "shoulder", "elbow", "carpus", "fore_ball", "fore_toe"), kind.front, strict=True):
            put(f"{joint}_{name}", place, side)
        for joint, place in zip(("hip", "stifle", "hock", "hind_ball", "hind_toe"), kind.hind, strict=True):
            put(f"{joint}_{name}", place, side)
        put(f"ear_{name}", kind.ear[0], side)
        put(f"ear_tip_{name}", kind.ear[1], side)
    for name, at, share in back_line(kind):
        put(name, (at, 0.0, share))
    stations = np.array(kind.trunk)
    for name, at in under(kind):
        top, low = (float(np.interp(at, stations[:, 0], stations[:, k])) for k in (1, 2))
        put(name, (at, 0.0, low + UNDER * (top - low)))
    ahead, up, _ = kind.neck[-1]
    first = kind.neck[0]
    along = np.array([(a, z) for a, z, _ in kind.neck])
    lengths = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(along, axis=0), axis=1))))
    middle = [float(np.interp(0.5 * lengths[-1], lengths, along[:, k])) for k in (0, 1)]
    put("neck_base", (first[0] - 0.01, 0.0, first[1] + 0.35 * first[2]))
    put("neck_mid", (middle[0], 0.0, middle[1] + 0.01))
    put("head_base", (0.5 * (ahead + kind.head[0][0]), 0.0, 0.5 * (up + kind.head[0][1])))
    put("nose", (kind.head[-1][0] + 0.9 * kind.head[-1][2], 0.0, kind.head[-1][1]))
    for i, (at, z, _) in enumerate(kind.tail):
        put(f"tail_{i}", (at, 0.0, z))
    points["ground"] = (0.0, scale * 0.5 * (-kind.hind[3][0]), 0.0)
    return points


def back_line(kind: Kind) -> list[tuple[str, float, float]]:
    """The backbone's joints: a name, how far ahead, how high."""
    ahead = np.array([station[0] for station in kind.trunk])
    height = np.array([0.8 * station[1] + 0.2 * station[2] for station in kind.trunk])
    start, end = kind.hind[0][0] + 0.02, kind.front[0][0] + 0.05
    out: list[tuple[str, float, float]] = []
    for name, share in (("pelvis", 0.0), ("spine_1", 0.22), ("spine_2", 0.52), ("spine_3", 0.8)):
        at = start + (end - start) * share
        out.append((name, at, float(np.interp(at, ahead, height))))
    return out


def under(kind: Kind) -> list[tuple[str, float]]:
    """The joints along its underside, from under the loins to between the shoulders: a name, how far ahead."""
    start, end = kind.hind[0][0] + 0.2 * (kind.front[0][0] - kind.hind[0][0]), kind.front[0][0] + 0.12
    return [(f"belly_{k}", start + (end - start) * share) for k, share in enumerate((0.0, 0.36, 0.7, 1.0))]


class _Clay:
    """A solid put together on a grid of distances from its surface, under 0 inside."""

    def __init__(self, low: Floats, high: Floats, cell: float) -> None:
        self.low: Floats = low
        self.cell: float = cell
        self.field: F32 = np.full(tuple((np.ceil((high - low) / cell) + 1).astype(int)), np.float32(1e3), dtype=np.float32)

    def add(self, a: Sequence[float], b: Sequence[float], thick: tuple[float, float], wide: tuple[float, float] = (1.0, 1.0),
            blend: float = 0.0) -> None:
        """A rounded cone from ``a`` to ``b`` (x to the side), ``thick`` at each and ``wide`` times that
        across, melted into what is there within ``blend``."""
        ends = np.array((a, b), dtype=np.float64)
        reach = max(thick[0] * max(wide[0], 1.0), thick[1] * max(wide[1], 1.0)) + blend + 2.0 * self.cell
        first = np.maximum(np.floor((ends.min(axis=0) - reach - self.low) / self.cell), 0).astype(int)
        last = np.minimum(np.ceil((ends.max(axis=0) + reach - self.low) / self.cell) + 1, self.field.shape).astype(int)
        block = tuple(slice(int(i), int(j)) for i, j in zip(first, last, strict=True))
        x, y, z = (np.float32(self.low[k]) + np.arange(first[k], last[k], dtype=np.float32) * np.float32(self.cell) for k in range(3))
        x, y, z = x[:, None, None], y[None, :, None], z[None, None, :]
        run = ends[1] - ends[0]
        flat = float(run[1] ** 2 + run[2] ** 2)
        t: Any = np.float32(0.0)
        if flat > 0.25 * float(run[0]) ** 2:
            t = np.clip(((y - np.float32(a[1])) * np.float32(run[1]) + (z - np.float32(a[2])) * np.float32(run[2])) / np.float32(flat), 0.0, 1.0)
        else:
            t = np.clip(((x - np.float32(a[0])) * np.float32(run[0]) + (y - np.float32(a[1])) * np.float32(run[1])
                         + (z - np.float32(a[2])) * np.float32(run[2])) / np.float32(max(float(run @ run), 1e-12)), 0.0, 1.0)
        across = wide[0] + (wide[1] - wide[0]) * t
        half = thick[0] + (thick[1] - thick[0]) * t
        away = np.sqrt(((x - np.float32(a[0]) - np.float32(run[0]) * t) / across) ** 2
                       + (y - np.float32(a[1]) - np.float32(run[1]) * t) ** 2 + (z - np.float32(a[2]) - np.float32(run[2]) * t) ** 2)
        new = ((away - half) * np.minimum(across, 1.0)).astype(np.float32)
        old = self.field[block]
        if blend > 0.0:
            near = np.maximum(np.float32(blend) - np.abs(old - new), 0.0) / np.float32(blend)
            new = np.minimum(old, new) - near * near * np.float32(0.25 * blend)
        else:
            new = np.minimum(old, new)
        self.field[block] = new

    def skin(self) -> tuple[Floats, npt.NDArray[np.int32]]:
        """Its surface: positions and quads."""
        import openvdb  # pyright: ignore[reportMissingImports]  # Blender's own

        grid: Any = openvdb.FloatGrid(1e3)
        grid.copyFromArray(self.field)
        points, quads = grid.convertToQuads(isovalue=0.0)
        co, faces = np.asarray(points, dtype=np.float64) * self.cell, np.asarray(quads, dtype=np.int32)
        a, b, c = (co[faces[:, k]] for k in range(3))
        if float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) < 0.0:  # facing outwards
            faces = faces[:, ::-1].copy()
        return self.low + co, faces


def _shaped(kind: Kind, cell: float) -> tuple[Floats, npt.NDArray[np.int32]]:
    """The skin of a kind one metre high at the withers."""
    places = [*((x, z, r) for x, z, r in (*kind.neck, *kind.head, *kind.tail)), *((s[0], s[1], s[3]) for s in kind.trunk)]
    ahead = max(x + r for x, _, r in places) + 0.06
    behind = min(x - r for x, _, r in places) - 0.06
    top = max(*(z + r for _, z, r in places), kind.ear[1][2]) + 0.06
    side = max(*(s[3] for s in kind.trunk), kind.ear[1][1], *(p[1] + r for p, r in zip(kind.front, kind.front_thick, strict=True)),
               *(p[1] + r for p, r in zip(kind.hind, kind.hind_thick, strict=True))) + 0.05
    # The grid's middle plane is the body's: it comes out the same left and right.
    half = math.ceil(side / cell)
    clay = _Clay(np.array((-half * cell, -ahead, -0.04)), np.array((half * cell, -behind, top)), cell)

    def at(place: Sequence[float], sign: float = 1.0) -> tuple[float, float, float]:
        return (place[1] * sign, -place[0], place[2]) if len(place) == 3 else (0.0, -place[0], place[1])

    for a, b in pairwise(kind.trunk):
        # Round sections: a thick line along the middle, as wide as the trunk is.
        tall = [0.5 * (s[1] - s[2]) for s in (a, b)]
        clay.add((0.0, -a[0], 0.5 * (a[1] + a[2])), (0.0, -b[0], 0.5 * (b[1] + b[2])), (tall[0], tall[1]),
                 (a[3] / tall[0], b[3] / tall[1]), blend=0.05)
    for line, wide, blend in ((kind.neck, 0.72, 0.09), (kind.head, 0.88, 0.05), (kind.tail, 1.0, 0.05)):
        for (a0, a1, a2), (b0, b1, b2) in pairwise(line):
            clay.add(at((a0, a1)), at((b0, b1)), (a2, b2), (wide, wide), blend=blend)
    for sign in (1.0, -1.0):
        for joints, thick, blends in ((kind.front, kind.front_thick, (0.1, 0.1, 0.05, 0.03, 0.03)),
                                      (kind.hind, kind.hind_thick, (0.1, 0.05, 0.03, 0.03))):
            for i, (a, b) in enumerate(pairwise(joints)):
                low = i == len(joints) - 2  # the foot: broad and low
                clay.add(at(a, sign), at(b, sign), (thick[i], thick[i + 1]),
                         (0.7 if i < 2 else 1.0, 0.8 if i < 1 else 1.35 if low else 1.0), blend=blends[i])
        root, tip = kind.ear
        length = math.dist(root, tip)
        clay.add(at(root, sign), at(tip, sign), (0.3 * length, 0.07 * length), (0.75, 0.6), blend=0.03)
        clay.add(at(kind.eye, sign), at(kind.eye, sign), (0.016, 0.016), blend=0.004)
    # Flat soles, on the ground.
    under_ground = -(clay.low[2] + np.arange(clay.field.shape[2]) * cell)
    clay.field = np.maximum(clay.field, under_ground.astype(np.float32))
    return clay.skin()


def _painted(kind: Kind, co: Floats) -> F32:
    """Each place's colour: the back's, the belly's, dark feet and nose, bright dark eyes."""
    x, y, z = co.T
    ahead = -y
    trunk = np.array(kind.trunk)
    top, low = (np.interp(ahead, trunk[:, 0], trunk[:, k]) for k in (1, 2))
    share = np.clip((z - low) / np.maximum(top - low, 1e-6), 0.0, 1.0)
    ripple = 0.05 * np.sin(23.0 * ahead + 5.0 * np.sin(17.0 * z)) * np.sin(19.0 * z + 3.0 * np.abs(x))
    back = np.clip((share + ripple - 0.16) / 0.22, 0.0, 1.0)[:, None]
    colour = np.array(kind.belly) * (1.0 - back) + np.array(kind.coat) * back
    # The front of the neck, the muzzle and the insides of the legs are the belly's.
    for joints, thick in ((kind.front, kind.front_thick), (kind.hind, kind.hind_thick)):
        ball, toe = np.array(joints[-2]), np.array(joints[-1])
        limit = 0.55 * ball[2] if kind.hoofed else 0.8 * thick[-1]
        dark = np.clip((limit - z) / 0.012 + 0.5, 0.0, 1.0) * (np.abs(ahead - toe[0]) < 0.25)
        colour = colour * (1.0 - dark[:, None]) + np.array(kind.points) * dark[:, None]
    nose = np.array((kind.head[-1][0] + 0.75 * kind.head[-1][2], kind.head[-1][1] + 0.35 * kind.head[-1][2]))
    dark = np.clip(1.5 - np.hypot(ahead - nose[0], z - nose[1]) / (0.42 * kind.head[-1][2]), 0.0, 1.0)[:, None]
    colour = colour * (1.0 - dark) + np.array(kind.points) * dark
    eye = np.array(kind.eye)
    near = np.sqrt((ahead - eye[0]) ** 2 + (np.abs(x) - eye[1]) ** 2 + (z - eye[2]) ** 2) < 0.0195
    colour[near] = (0.008, 0.006, 0.005)
    return np.column_stack((colour, np.where(near, 0.0, 1.0))).astype(np.float32)  # alpha: how rough


def _coat() -> bpy.types.Material:
    """The material of every animal: its colours are on its skin."""
    found = bpy.data.materials.get("Animal Coat")
    if found is not None and found.library is None:
        return found
    look = bpy.data.materials.new("Animal Coat")
    tree: Any = look.node_tree
    shader = next(node for node in tree.nodes if node.bl_idname == "ShaderNodeBsdfPrincipled")
    colour = tree.nodes.new("ShaderNodeVertexColor")
    colour.layer_name, colour.location = "coat", (-400.0, 200.0)
    rough = tree.nodes.new("ShaderNodeMapRange")
    rough.location = (-200.0, 0.0)
    rough.inputs["To Min"].default_value, rough.inputs["To Max"].default_value = 0.08, 0.75
    _ = tree.links.new(colour.outputs["Color"], shader.inputs["Base Color"])
    _ = tree.links.new(colour.outputs["Alpha"], rough.inputs["Value"])
    _ = tree.links.new(rough.outputs["Result"], shader.inputs["Roughness"])
    return look


def body(kind: str = "DOG", *, height: float | None = None, detail: int = 90, name: str | None = None,
         colour: Sequence[float] | None = None) -> bpy.types.Object:
    """
    Make a plain body of a kind of animal: one closed skin of quads, the same left and right, standing square
    on the ground with its front feet at the scene's origin, facing -Y. A start to sculpt from, with ``coat``
    colours, eyes and ears; ``rig`` puts a skeleton in it.

    :param kind: DOG, CAT, HORSE, COW, DEER or BEAR.
    :param height: Metres at the withers; by default what is usual for the kind.
    :param detail: Quads to its height at the withers, 40 to 300.
    :param name: The object's name; by default the kind's.
    :param colour: The coat's colour, linear; the belly's goes with it.
    :raises ValueError: For an unknown kind or a number out of range.
    """
    built = kind_of(kind)
    tall = built.height if height is None else number(height, "height", low=0.0, above=True, high=1000.0)
    cell = 1.0 / whole(detail, "detail", low=40, high=300)
    co, quads = _shaped(built, cell)
    paint = _painted(built, co)
    withers = co[(np.abs(co[:, 0]) < 0.06) & (np.abs(co[:, 1] + built.front[0][0]) < 0.06), 2].max()
    scale = tall / float(withers)  # the shoulders stand out a little over the back
    if colour is not None:
        if len(colour) < 3:
            raise ValueError(f"colour must be three numbers, not {shown(colour)}")
        asked = np.array([number(c, "colour", low=0.0, high=1.0) for c in colour[:3]])
        # The coat becomes the colour asked for; lighter and darker places stay so.
        light = paint[:, :3].mean(axis=1, keepdims=True) / max(float(np.mean(built.coat)), 1e-6)
        kept = paint[:, 3] < 0.5
        dark = np.linalg.norm(paint[:, :3] - np.array(built.points), axis=1) < 0.02
        new = np.clip(asked * light ** 0.7, 0.0, 1.0)
        paint[:, :3] = np.where((kept | dark)[:, None], paint[:, :3], new)
    label = kind.upper().title() if name is None else name
    mesh = bpy.data.meshes.new(label)
    mesh.vertices.add(len(co))
    mesh.vertices.foreach_set("co", (co * scale).astype(np.float32).ravel())
    mesh.loops.add(quads.size)
    mesh.loops.foreach_set("vertex_index", quads.ravel())
    mesh.polygons.add(len(quads))
    mesh.polygons.foreach_set("loop_start", np.arange(0, quads.size, 4, dtype=np.int32))
    mesh.update(calc_edges=True)
    mesh.shade_smooth()
    layer: Any = mesh.attributes.new("coat", 'FLOAT_COLOR', 'POINT')
    layer.data.foreach_set("color", paint.ravel())
    mesh.materials.append(_coat())
    mesh["agent_scale"] = scale
    mesh["agent_kind"] = kind.upper()
    obj = bpy.data.objects.new(label, mesh)
    scene = bpy.context.scene
    if scene is None:
        raise RuntimeError("there is no scene to put it in")
    (bpy.context.collection or scene.collection).objects.link(obj)
    return obj
