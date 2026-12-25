# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportPrivateUsage=false
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Layers of a landscape's ground, as an image editor has them: each a hill, a valley or terraces laid over the
ground there is, or what you sculpt, to turn off, weaken, rename or take away later.

``layer`` lays one. With all of them off the ground is what it was, to the last bit. They add up, so their order
does not matter. The plants follow the ground up and down. The waters, the caves, the roads and the houses do not
move, so a layer that ``layer`` shapes leaves the ground they lie on alone, as it does what is locked (``regions.lock``).

What is sculpted by hand goes into the layer that is active, and into the ground under all of them if none is. Only
heights are in layers: what a brush moves sideways stays moved.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import number, shown, whole
from .._result import returns
from ..schema import suggest
from ..terrain import Heightfield, _smoothstep, terrace
from ._make import LANDSCAPE
from ._own import LAYERS, kept_list, meant
from ._stack import Stack, follow
from ._there import (
    _away,
    _covered,
    _free,
    _Land,
    _terrain,
    biomes_there,
    read_floats,
    read_land,
    standing,
)
from .assemble import shape_of
from .biomes import cover
from .regions import (
    _FEWEST,
    _SHAPES,
    Area,
    _built_with,
    _ground,
    _inside,
    _mixed,
    _risen,
    _shapes,
    locks,
)
from .roads import mean_about

__all__ = (
    "KINDS",
    "change_layer",
    "layer",
    "layers",
    "remove_layer",
)

F32 = npt.NDArray[np.float32]
Mask = npt.NDArray[np.bool_]
Which = str | bpy.types.Collection | bpy.types.Object | None

#: What a layer can be: a shape of land laid over what is there, or the ground there raised, lowered, smoothed or cut
#: into terraces, or made level.
KINDS = (*_SHAPES, "RAISE", "LOWER", "SMOOTH", "TERRACES", "LEVEL")
#: The most a layer is laid at, times itself.
_STRONGEST = 3.0


def layers(landscape: Which = None) -> list[dict[str, Any]]:
    """The layers of a landscape's ground, the first laid first: each one's ``name``, ``what`` it is (SCULPTED if it is
    by hand), whether it is ``on`` and ``active``, its ``strength``, and how far it raises (``highest``) and lowers
    (``lowest``) the ground at its full strength, metres."""
    home = meant(landscape)
    return _told(Stack.read(home, _terrain(home))) if kept_list(home, LAYERS) else []


def _told(stack: Stack) -> list[dict[str, Any]]:
    return [{**{key: each[key] for key in ("name", "what", "on", "active", "strength")},
             "highest": round(max(0.0, float(stack.deltas[each["id"]].max(initial=0.0))), 3),
             "lowest": round(min(0.0, float(stack.deltas[each["id"]].min(initial=0.0))), 3)} for each in stack.layers]


@returns("collection", "layer", "layers", "moved", "notes", "seconds", nested={"layers": (
    "name", "what", "on", "active", "strength", "highest", "lowest")})
def layer(
    name: str | None = None,
    what: str | None = None,
    area: Area | None = None,
    *,
    height: float | None = None,
    strength: float = 1.0,
    edge: float | None = None,
    seed: int | None = None,
    landscape: Which = None,
) -> dict[str, Any]:
    """
    Lay a layer over a landscape's ground, or make the one of that name again: other numbers, another seed.

    :param name: What to call it; by default after what it is.
    :param what: One of ``KINDS``: MOUNTAINS, HILLS, PLAINS or PLATEAU (that kind of land there, on the lie of the land
        round it), RAISE, LOWER, SMOOTH, TERRACES or LEVEL. By default an empty layer, active: what you sculpt goes into it.
    :param area: Where, as ``regions.regenerate`` takes it; by default where the layer of that name was, or else the
        whole land. What is locked is left out.
    :param height: How far MOUNTAINS, HILLS and a PLATEAU rise, how far to RAISE or LOWER, how high each of the
        TERRACES is, or where LEVEL ground lies, metres; by default what suits the size of the area, and for LEVEL the mean
        height there.
    :param strength: How much of it to lay, 0 to 3 times.
    :param edge: How far in from the edge of the area, and from the waters, roads and houses in it, it is eased in, metres;
        by default a third of the way to the middle.
    :param seed: Another number, another shape.
    :param landscape: Its collection, its name or an object of it; by default the only one there is.
    :return: The ``collection``, the ``layer``'s name, all the ``layers`` as ``layers`` tells them, how far the ground
        ``moved`` at most (metres), and ``notes``.
    :raises ValueError: For a kind there is not, an area with too little free land in it, or ground that is being
        edited. On an error nothing is changed.
    """
    began = time.perf_counter()
    home = meant(landscape)
    kind = None if what is None else _kind(what)
    called = " ".join(str(name).split()) if name is not None else None
    if called == "":
        raise ValueError("name must not be empty")
    stack, land, stood, clean = _open(home)
    old = next((each for each in stack.layers if each["name"] == called), None)
    if kind is None:
        if old is not None:
            raise ValueError(f"there is a layer {called!r}: change_layer(active=True) sculpts in it; give what to shape it anew")
        if area is not None or height is not None or edge is not None:
            raise ValueError(f"an empty layer takes no area, height or edge: give what as well ({', '.join(KINDS)})")
    laid = number(strength, "strength", low=0.0, high=_STRONGEST)
    if kind is None and laid < 0.01:
        raise ValueError("a layer to sculpt in needs a strength")
    if old is not None:
        _unlocked(stack, land, old)
    number_ = 1 + max((int(each["id"]) for each in stack.layers), default=0) if old is None else int(old["id"])
    start = (0 if old is None else int(old["seed"]) + 1) if seed is None else whole(seed, "seed", low=0)
    shapes = ([] if old is None else old["shapes"]) if area is None else _shapes(area, land.terrain)
    if kind is None:
        delta = np.zeros(len(stack.z), np.float32)
    else:
        ground = (stack.base + stack.rise([number_])).astype(np.float32)
        under = replace(land, hf=Heightfield(stack.on_grid(ground, land.hf), land.hf.cell_size))
        delta = _shape(under, kind, shapes, height, edge, start)[land.cells(_places(stack))]
    label = called or _unused(stack, (kind or "Sculpted").capitalize())
    record: dict[str, Any] = {"id": number_, "name": label, "what": kind or "SCULPTED",
              "on": True, "active": kind is None or (old is not None and old["active"]), "strength": laid, "shapes": shapes,
              "seed": start}
    if old is None:
        for each in stack.layers:
            each["active"] = each["active"] and kind is not None
        stack.layers.append(record)
    else:
        old.update(record)
    stack.deltas[number_] = delta
    return _show(stack, land, stood, clean, label, began)


@returns("collection", "layer", "layers", "moved", "notes", "seconds", nested={"layers": (
    "name", "what", "on", "active", "strength", "highest", "lowest")})
def change_layer(
    name: str,
    *,
    on: bool | None = None,
    strength: float | None = None,
    active: bool | None = None,
    rename: str | None = None,
    landscape: Which = None,
) -> dict[str, Any]:
    """
    Turn a layer on or off, lay more or less of it, or call it something else.

    :param strength: 0 to 3 times what it was made as.
    :param active: Whether what is sculpted from now on goes into this layer; only one is active.
    :return: As ``layer`` does.
    :raises ValueError: For a layer there is not, or one that reaches into what is locked: its ground would move.
    """
    began = time.perf_counter()
    home = meant(landscape)
    stack, land, stood, clean = _open(home)
    each = stack.named(name)
    laid = each["strength"] if strength is None else number(strength, "strength", low=0.0, high=_STRONGEST)
    lit = each["on"] if on is None else bool(on)
    if (laid if lit else 0.0) != (each["strength"] if each["on"] else 0.0):
        _unlocked(stack, land, each)
    if rename is not None:
        called = " ".join(str(rename).split())
        if not called or any(other["name"] == called for other in stack.layers if other is not each):
            raise ValueError(f"rename must be a name no other layer has, not {shown(rename)}")
        each["name"] = called
    each["strength"], each["on"] = laid, lit
    if active is not None:
        for other in stack.layers:
            other["active"] = bool(active) if other is each else other["active"] and not active
    return _show(stack, land, stood, clean, each["name"], began)


@returns("collection", "layer", "layers", "moved", "notes", "seconds", nested={"layers": (
    "name", "what", "on", "active", "strength", "highest", "lowest")})
def remove_layer(name: str, *, keep: bool = False, landscape: Which = None) -> dict[str, Any]:
    """
    Take a layer away.

    :param keep: Leave the ground as the layer has it: it becomes part of the ground under the others.
    :return: As ``layer`` does.
    :raises ValueError: For a layer there is not, or one that reaches into what is locked, unless with ``keep``.
    """
    began = time.perf_counter()
    home = meant(landscape)
    stack, land, stood, clean = _open(home)
    gone = stack.named(name)
    lies = gone["on"] and gone["strength"] > 0.0
    if lies and not keep:
        _unlocked(stack, land, gone)
    looks: dict[str, F32] | None = None
    if lies and keep:
        delta = float(gone["strength"]) * stack.deltas[gone["id"]].astype(np.float64)
        stack.base = (stack.base + delta).astype(np.float32)
        stood = stood - delta
        looks = stack.looks()
        for key, values in looks.items():  # as it looks now
            there = delta != 0.0
            values[there] = _now(stack, key)[there]
    stack.layers.remove(gone)
    return _show(stack, land, stood, clean and not (lies and keep), name, began, looks)


def _now(stack: Stack, key: str) -> F32:
    """The colour or the warmth the ground shows."""
    found = read_floats(stack.mesh, key)
    assert found is not None
    return found


# -- How a layer is shaped ------------------------------------------------------------------------


def _kind(what: object) -> str:
    kind = str(what).upper()
    if kind not in KINDS:
        raise ValueError(f"unknown kind of layer {shown(what)}{suggest(kind, KINDS)}; kinds: {', '.join(KINDS)}")
    return kind


def _unused(stack: Stack, name: str) -> str:
    there = {each["name"] for each in stack.layers}
    return next(each for each in (name, *(f"{name} {k}" for k in range(2, len(there) + 3))) if each not in there)


def _places(stack: Stack) -> npt.NDArray[np.float64]:
    co = np.empty(3 * len(stack.z), dtype=np.float32)
    stack.mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3).astype(np.float64)


def _shape(land: _Land, kind: str, shapes: Sequence[Mapping[str, Any]], height: float | None, edge: float | None, seed: int
           ) -> F32:
    """How far a layer of a kind moves each cell of the ground it is laid on."""
    old, cell = land.hf, land.hf.cell_size
    free = _free(shapes, [each for area in locks(land.home) for each in area["shapes"]], old) & ~land.shared
    if int(free.sum()) < _FEWEST:
        raise ValueError(f"only {int(free.sum())} of the ground's vertices are in the area and not locked, too few to make "
                         "anything of: places are metres from the land's middle")
    if height is not None and kind == "SMOOTH":
        raise ValueError("SMOOTH takes no height: strength says how much of it is laid")
    lies = kind == "LEVEL"
    high = None if height is None else number(height, "height", low=-5000.0 if lies else 0.0, above=not lies, high=5000.0)
    inside = _inside(free)
    deep = float(inside.max())
    ease = max(3, round(0.35 * deep)) if edge is None else max(1, round(number(edge, "edge", low=0.0) / cell))
    ease = min(ease, max(3, round(0.5 * deep)))
    held = land.held | standing(land, [], 0).clear
    for points in land.bridges.values():
        held = held | land.over(points, 2.0 * cell)
    if kind in _SHAPES:
        settings = _built_with(land.home, land.terrain, {})
        made, _ = _ground(land, str(settings["kind"]).upper(), kind, free, held, ease, high, float(settings["erosion"]),
                          float(settings["crags"]), seed)
        return (made.data - old.data).astype(np.float32)
    weight = _smoothstep(0.0, 1.0, inside / np.float32(ease)) * _smoothstep(0.0, 1.0, _away(held, ease) / np.float32(ease))
    weight = np.where(free & ~held, weight, 0.0)
    if kind in ("RAISE", "LOWER"):
        moved = np.full(old.data.shape, (0.24 * deep * cell if high is None else high) * (1.0 if kind == "RAISE" else -1.0))
    elif kind == "SMOOTH":
        reach = max(1, round(0.12 * deep))
        moved = mean_about(mean_about(old.data, reach), reach) - old.data
    elif kind == "LEVEL":
        usual = free & ~held if (free & ~held).any() else free
        moved = (float(old.data[usual].mean()) if high is None else high) - old.data
    else:
        low, top = float(old.data[free].min()), float(old.data[free].max())
        steps = max(2, min(1024, 5 if high is None else round((top - low) / high)))
        there = Heightfield(np.clip(old.data, low, top), cell)
        moved = terrace(there, steps=steps, sharpness=0.9).data - there.data
    made = old.data + moved * weight
    if land.waters.sea_level is not None:  # what was dry stays dry
        made = np.where(weight > 0.0, np.maximum(made, land.waters.sea_level + 0.04 * cell), made)
    return np.where(weight > 0.0, made - old.data, 0.0).astype(np.float32)


# -- In the file ----------------------------------------------------------------------------------


def _open(home: bpy.types.Collection) -> tuple[Stack, _Land, npt.NDArray[np.float64], bool]:
    """A landscape with its ground's layers, what was sculpted since taken in; how far the plants have risen with them
    so far; and whether nothing of the ground under them was changed by hand."""
    terrain = _terrain(home)
    _ = _built_with(home, terrain, {})
    layer = bpy.context.view_layer
    if layer is not None:
        layer.update()
    land = read_land(home)
    stack, stood, clean = Stack.open(home, terrain)
    return stack, land, stood, clean


def _unlocked(stack: Stack, land: _Land, each: Mapping[str, Any]) -> None:
    """Refuse to change a layer that lies on locked ground."""
    there = stack.deltas[each["id"]] != 0.0
    at = land.cells(_places(stack))
    held = [area["name"] for area in locks(land.home) if (there & _covered(area["shapes"], land.hf)[at]).any()]
    if held:
        raise ValueError(f"layer {each['name']!r} reaches into what is locked ({', '.join(held)}): unlock it first")


def _looks(stack: Stack, land: _Land, hf: Heightfield, looks: Mapping[str, F32], share: F32) -> dict[str, F32]:
    """The colour and the warmth of the ground with its layers: rock where they are steep, snow where they are high."""
    if len(land.home[LANDSCAPE].get("missing", ())):
        return {}
    settings = _built_with(land.home, land.terrain, {})
    first = int(settings["seed"])
    climate = settings["climate"]
    found = biomes_there(land, first, None)
    laid = cover(hf, land.waters, climate=climate if isinstance(climate, str) else (float(climate[0]), float(climate[1])),
                 biomes=settings["biomes"], regions=found or None, worn=standing(land, [], first).worn, seed=first)
    return _mixed(looks, laid, land.cells(_places(stack)), share)


def _show(stack: Stack, land: _Land, stood: npt.NDArray[np.float64], clean: bool, name: str, began: float,
          looks: dict[str, F32] | None = None) -> dict[str, Any]:
    """Put the ground where its layers have it now, and what stands on it with it. ``stood``: how far the plants had
    risen with the layers."""
    home, terrain, hf = land.home, land.terrain, land.hf
    notes: list[str] = []
    before = {key: _now(stack, key) for key in stack.looks()}
    under = stack.looks() if looks is None else looks
    rise, z = stack.rise(), stack.shown()
    if not np.isfinite(z).all():
        raise ValueError("the layers add up to no height at all")
    was, now = _risen(stood), _risen(rise)
    shapes = Heightfield(stack.on_grid(z, hf), hf.cell_size)
    made = _looks(stack, land, shapes, under, now) if now.any() else dict(under)
    if now.any() and not made:
        notes.append("the ground keeps its colours: it was built with biomes of its own, which it does not keep")
    risen = stack.on_grid(rise - stood, hf)
    # Nothing can fail from here on.
    if stack.mesh.users > 1:
        terrain.data = stack.mesh.copy()
    mesh = stack.mesh
    moved = np.abs(z.astype(np.float64) - stack.z)
    if moved.any():
        co = _places(stack).astype(np.float32)
        co[:, 2] = z
        mesh.vertices.foreach_set("co", co.ravel())
    touched = (was > 0.0) | (now > 0.0)
    for key, values in made.items():
        if touched.any() and key in before:
            shown_ = before[key]
            shown_[touched] = values[touched]
            attribute: Any = mesh.attributes[key]
            attribute.data.foreach_set("color" if shown_.ndim == 2 else "value", shown_.ravel())
    stack.write(under)
    mesh.update()
    if risen.any():
        follow(land.plants, hf, risen)
    home[LANDSCAPE]["shape"] = shape_of(terrain) if clean else ""  # that of no ground, so it counts as changed by hand
    grid = stack.on_grid(moved, hf)
    stands = [(called, x, y) for called, x, y in land.others]
    stands += [(obj.name, house.at[0], house.at[1]) for obj, house in land.houses.items()]
    lies = [called for called, x, y in stands if grid[land.cells(np.array([[x, y, 0.0]]))][0] > 0.05]
    if lies:
        notes.append(f"the ground moved under {', '.join(lies[:8])}" + (f" and {len(lies) - 8} more" if len(lies) > 8 else ""))
    return {"collection": home.name, "layer": name, "layers": _told(stack), "moved": round(float(moved.max(initial=0.0)), 4),
            "notes": notes, "seconds": round(time.perf_counter() - began, 2)}
