# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Making a rock formation: which there are, the mesh of one, and what grows on it."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, cast

import bpy
import numpy as np

from .._numbers import number, shown, whole
from .._result import returns
from ..landscape._make import all_or_nothing, set_attribute
from ..landscape.ground import COLOUR
from ..landscape.seasons import WARMTH
from ..parts import stamp
from ..schema import suggest
from ._columns import columns
from ._forms import (
    Build,
    Wear,
    arch,
    butte,
    hogback,
    hoodoos,
    mesa,
    mushroom,
    pinnacles,
    stack,
    tor,
)
from ._growing import grow
from ._rock import F32, Floats, Rock, Skin
from .stones import LAND, STONES, colours, look, of_land

__all__ = ("KINDS", "STANDING", "Formation", "Under", "build", "gather", "kind_of", "make", "stone_of", "top_of")


@dataclass(frozen=True)
class Formation:
    """
    A kind of rock formation.

    :ivar note: What it is, and how it came about.
    :ivar wide, deep, tall: How far it reaches from its middle to each side, front and back, and how high it is, metres.
    :ivar root: How far it goes on below the ground, metres: as uneven as that may be under it.
    :ivar stone: What it is usually of, one of ``STONES``.
    :ivar likes: Where it is found: ``RIDGE``, ``SLOPE``, ``OPEN``, ``LOW``, ``HEIGHT``, ``SHORE`` or ``SEA``.
    :ivar form: Shapes it in a volume; None for columns, which are not made of one.
    """

    note: str
    wide: float
    deep: float
    tall: float
    root: float
    stone: str
    likes: str
    form: Build | None


#: Every formation there is, by name.
KINDS: dict[str, Formation] = {
    "ARCH": Formation("A natural arch: a fin of rock the weather broke through", 15.5, 6.5, 14.5, 2.5, "SANDSTONE", "RIDGE",
                      arch),
    "HOODOOS": Formation("Spires in rows, each with a harder rock on its top", 12.5, 8.5, 13.0, 3.0, "SANDSTONE", "SLOPE",
                         hoodoos),
    "BUTTE": Formation("What is left of a plateau: cliffs on a slope of fallen rock", 62.0, 58.0, 47.0, 9.0, "SANDSTONE", "OPEN",
                       butte),
    "MESA": Formation("A wide table of rock, cliffs all round", 104.0, 88.0, 41.0, 11.0, "SANDSTONE", "OPEN", mesa),
    "PINNACLES": Formation("Fluted towers of limestone", 19.0, 19.0, 45.0, 4.0, "LIMESTONE", "LOW", pinnacles),
    "COLUMNS": Formation("Six-sided columns of lava, stepping down like stairs", 10.0, 8.0, 12.0, 2.5, "BASALT", "SHORE", None),
    "STACK": Formation("What the sea left standing off a cliff", 12.0, 12.0, 26.0, 7.0, "CHALK", "SEA", stack),
    "TOR": Formation("Granite blocks piled as they came apart, rounded", 8.0, 7.5, 11.5, 2.0, "GRANITE", "HEIGHT", tor),
    "HOGBACK": Formation("Beds tilted on end, standing up as a row of plates", 17.5, 11.0, 13.0, 3.0, "SLATE", "SLOPE",
                         hogback),
    "MUSHROOM_ROCK": Formation("A rock cut away at the foot by blown sand", 5.0, 5.0, 6.8, 1.0, "YELLOW_SANDSTONE", "OPEN",
                          mushroom),
}

#: The places in a volume at detail 1.
_USUAL = 1_700_000
#: The mean temperature a formation by itself stands in, degrees Celsius: too mild for snow to lie long.
MILD = 12.0
_GREEN = np.array((0.055, 0.085, 0.022))
_SNOW = np.array((0.78, 0.82, 0.88))


def snowy(ground: Floats) -> float:
    """How much of some ground, by its colours, is under snow, 0 to 1."""
    return float(np.clip((ground.min(axis=1) - 0.4) / 0.25, 0.0, 1.0).mean()) if len(ground) else 0.0


def kind_of(kind: object) -> str:
    """The name of a kind in ``KINDS``, checked."""
    label = str(kind).upper()
    if label not in KINDS:
        raise ValueError(f"unknown formation {shown(kind)}{suggest(label, KINDS)}; kinds: {', '.join(KINDS)}")
    return label


def stone_of(stone: object, kind: str) -> str:
    """The name of a stone in ``STONES``, or ``LAND``, checked; the kind's usual one for None and AUTO."""
    label = "AUTO" if stone is None else str(stone).upper()
    if label == "AUTO":
        return KINDS[kind].stone
    if label != LAND and label not in STONES:
        raise ValueError(f"unknown stone {shown(stone)}{suggest(label, (*STONES, LAND))}; stones: {', '.join(STONES)}, or {LAND}, the "
                         "landscape's own rock")
    return label


@dataclass(frozen=True)
class Under:
    """
    The ground a formation comes out of, in its own frame.

    :ivar height: The ground's height at places (x, y), metres.
    :ivar colour: Its colour there, linear.
    :ivar warmth: The mean temperature there, for the snow.
    :ivar rock: The colour of the land's bare rock, linear.
    """

    height: Callable[[Floats], Floats]
    colour: Callable[[Floats], Floats]
    warmth: float
    rock: tuple[float, float, float] | None = None


#: The ground of the formation that is being made in a landscape, while it is.
STANDING: ContextVar[Under | None] = ContextVar("standing", default=None)


def _shaped(kind: str, size: float, old: float, detail: float, seed: int, under: Under | None) -> tuple[Skin, Rock | None]:
    """A formation's surface, and the volume it is of."""
    entry = KINDS[kind]
    wear = Wear(size, old)
    rng = np.random.default_rng((seed, 41))
    if entry.form is None:
        return columns(rng, wear, detail, None if under is None else under.height), None
    # The same box whatever ground it stands in: the same seed is the same rock.
    low = np.array((-entry.wide, -entry.deep, -entry.root)) * size
    high = np.array((entry.wide, entry.deep, entry.tall)) * size
    voxel = (float(np.prod(high - low)) / (_USUAL * detail ** 1.5)) ** (1.0 / 3.0)
    rock = Rock(low.tolist(), high.tolist(), voxel, rng)
    entry.form(rock, wear)
    floor: F32 | float = -1.0 * rock.voxel
    if under is not None:
        x, y, _ = rock.axes()
        grid = np.stack(np.broadcast_arrays(x[:, :, 0], y[:, :, 0]), axis=-1).reshape(-1, 2).astype(np.float64)
        floor = (under.height(grid) - 1.5 * rock.voxel).astype(np.float32).reshape(rock.body.shape[:2])
        rock.reach_down(float(floor[rock.body[:, :, 0] < 0.0].min(initial=np.inf)))
    return rock.skin(floor), rock


def build(kind: str, *, size: float = 1.0, stone: str | None = None, weathered: float = 0.5, grown: float = 0.0,
          detail: float = 1.0, seed: int = 0, name: str = "Rock Formation", under: Under | None = None) -> bpy.types.Mesh:
    """
    The mesh of a formation, standing on the origin, its front to -Y. The settings are ``make``'s.

    :param under: The ground it comes out of; by default it stands on height 0.
    """
    label = kind_of(kind)
    times, old = number(size, "size", low=0.1, high=10.0), number(weathered, "weathered", low=0.0, high=1.0)
    fine, start = number(detail, "detail", low=0.1, high=4.0), whole(seed, "seed", low=0)
    green = number(grown, "grown", low=0.0, high=1.0)
    called = stone_of(stone, label)
    if called == LAND:
        called = LAND if under is not None and under.rock is not None else KINDS[label].stone
    of = STONES[called] if called != LAND else of_land(cast(Any, under).rock)
    skin, rock = _shaped(label, times, old, fine, start, under)
    mesh = _mesh(name, skin)
    try:
        found = np.empty(3 * len(mesh.vertices), dtype=np.float32)
        mesh.vertex_normals.foreach_get("vector", found)
        normals, places = found.reshape(-1, 3).astype(np.float64), skin.positions[:, :2]
        colour, patches = colours(rock, skin, of, normals, start)
        bare = np.ones(len(colour))
        ground = None if under is None else under.colour(places)
        white = 0.0 if ground is None else snowy(ground)
        if green > 0.0 and white < 0.5:
            part = np.clip((normals[:, 2] - 0.5) / 0.3, 0.0, 1.0) * np.clip(2.2 * green - 0.45 + 0.7 * patches, 0.0, 1.0)
            colour += ((_GREEN if ground is None else ground) - colour) * (0.92 * part)[:, None]
            bare -= part
        if ground is not None and white > 0.0:
            # Where the land is under snow, it lies on the rock too.
            part = np.clip((normals[:, 2] - 0.42 + 0.12 * patches) / 0.2, 0.0, 1.0) * min(1.0, 1.4 * white)
            colour += (_SNOW - colour) * part[:, None]
            bare = np.minimum(bare, 1.0 - part)
        if under is not None and ground is not None:
            # Earth and dust lie against its foot.
            above = skin.positions[:, 2] - under.height(places)
            near = np.clip(1.0 - above / (0.055 * KINDS[label].tall * times), 0.0, 1.0) ** 1.5
            near *= np.clip(0.45 + normals[:, 2], 0.0, 1.0)
            colour += (ground - colour) * (0.9 * near)[:, None]
            bare *= 1.0 - near
        set_attribute(mesh, WARMTH, np.full(len(colour), MILD if under is None else under.warmth))
        set_attribute(mesh, COLOUR, np.concatenate((colour, bare[:, None]), axis=1))
        mesh.color_attributes.active_color_name = COLOUR
        mesh.materials.append(look(called, of))
    except BaseException:
        bpy.data.meshes.remove(mesh)
        raise
    return mesh


def gather(kind: str, name: str, *, size: float, stone: str | None, weathered: float, grown: float, detail: float, seed: int,
           under: Under | None = None) -> bpy.types.Collection:
    """A formation on the origin with what grows on it, its children, in a new collection that is in no other yet."""
    with all_or_nothing():
        home = bpy.data.collections.new(name)
        mesh = build(kind, size=size, stone=stone, weathered=weathered, grown=grown, detail=detail, seed=seed, name=name,
                     under=under)
        obj = bpy.data.objects.new(name, mesh)
        home.objects.link(obj)
        _ = stamp(obj, "rock")
        bare = under is not None and snowy(under.colour(np.zeros((1, 2)))) > 0.3
        for each in grow(mesh, name, 0.0 if bare else grown, 0.16 * KINDS[kind_of(kind)].tall * size, MILD if under is None else under.warmth,
                         seed, home):
            each.parent = obj
    return home


@returns("object", "kind", "size", "height", "faces", "seconds")
def make(kind: str, *, at: Sequence[float] | None = None, turn: float = 0.0, size: float = 1.0, stone: str | None = None,
         weathered: float = 0.5, grown: float = 0.0, detail: float = 1.0, seed: int = 0, name: str | None = None
         ) -> dict[str, Any]:
    """
    Make a rock formation. ``agent.create.change`` changes its settings later.

    :param kind: One of ``KINDS``: ARCH, HOODOOS, BUTTE, MESA, PINNACLES, COLUMNS, STACK, TOR, HOGBACK or MUSHROOM_ROCK.
    :param at: Where it stands; by default at the 3D cursor.
    :param turn: Which way its front looks, degrees: 0 is to -Y, 90 to +X.
    :param size: Times its own size (``KINDS`` has how wide and tall each is).
    :param stone: One of ``STONES``; by default what its kind is usually of.
    :param weathered: How far the weather has got, 0 to 1: soft beds worn back, joints open, edges round.
    :param grown: How much of its tops and ledges is grown over, 0 to 1.
    :param detail: How fine it is, 0.1 to 4: at 2 it has near twice the faces.
    :param seed: Another number, another one of the kind.
    :param name: The object's name.
    :return: The ``object``, its ``height`` (metres) and how many ``faces`` it has.
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For an unknown kind or stone, or a number out of range. Nothing is made then.
    """
    from ..create import make as create  # which loads this package

    label = kind_of(kind)
    heading = number(turn, "turn")
    made = create("FORMATION", {"kind": label, "size": size, "stone": "AUTO" if stone is None else stone_of(stone, label),
                                "weathered": weathered, "grown": grown, "detail": detail, "seed": seed}, at=at, name=name)
    obj = bpy.data.objects[made["object"]]
    obj.rotation_euler.z = math.radians(heading)
    bpy.context.view_layer.update()
    return {"object": obj.name, "kind": label, "size": made["settings"]["size"], "height": round(top_of(obj), 2),
            "faces": len(cast(bpy.types.Mesh, obj.data).polygons), "seconds": made["seconds"]}


def top_of(obj: bpy.types.Object) -> float:
    """How high a formation reaches over its foot, metres."""
    return max((corner[2] for corner in obj.bound_box), default=0.0)


def _mesh(name: str, skin: Skin) -> bpy.types.Mesh:
    """A skin as a mesh; a face whose last vertex is -1 has three."""
    mesh = bpy.data.meshes.new(name)
    try:
        four = skin.quads[:, 3] >= 0
        corners = skin.quads.ravel()[skin.quads.ravel() >= 0]
        mesh.vertices.add(len(skin.positions))
        mesh.vertices.foreach_set("co", skin.positions.astype(np.float32).ravel())
        mesh.loops.add(len(corners))
        mesh.loops.foreach_set("vertex_index", corners.astype(np.int32))
        mesh.polygons.add(len(four))
        starts = np.concatenate(([0], np.cumsum(np.where(four, 4, 3))[:-1]))
        mesh.polygons.foreach_set("loop_start", starts.astype(np.int32))
        mesh.update(calc_edges=True)
        mesh.shade_smooth()
    except BaseException:
        bpy.data.meshes.remove(mesh)
        raise
    return mesh
