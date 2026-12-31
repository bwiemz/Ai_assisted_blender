# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Working by hand: look at a picture of the scene, and sculpt, draw, cut and paint at its pixels.

An AI model that can see works as an artist does: it looks, puts a stroke where it wants one, and looks again.
``look`` gives a picture with pixel numbers along its edges and keeps the view; ``do`` takes a list of steps whose
places are pixels of that picture, and gives the same view back with the work done::

    from agent import hand
    seen = hand.look(view="front", at=[0, 0, 0.8], across=1.8)            # an empty canvas, 1.8 m wide
    hand.do([
        {"do": "form", "outline": [[330, 90], [384, 60], [438, 90], [450, 170], [384, 250], [318, 170]], "name": "Head"},
        {"do": "draw", "path": [[384, 240], [384, 300]], "width": [44, 60], "name": "Neck"},
        {"do": "sculpt", "path": [[350, 160], [370, 164]], "brush": "CREASE", "width": 14, "on": "Head", "mirror": "X"},
        {"do": "paint", "all": True, "on": "Head", "colour": "#f7d9c8"},
    ])
    hand.undo()                                                            # all of it, as if it had not been

Pixels are [x, y] from the top left. Lengths (``width``, ``thick``, ``by``, ``lift``, ``nearer``) are pixels of the
same picture, so nothing has to be worked out in metres. A call of ``do`` is all or nothing: when a step cannot be
done, those before it are put back and the error names it. ``verbs()`` lists the steps and what each takes, and
``guide()`` says how to go about a character, a prop or a landscape.
"""

from __future__ import annotations

__all__ = ("BLENDS", "MODES", "VERBS", "do", "film", "guide", "look", "pixels_at", "places_at", "undo", "verbs")

import dataclasses
import inspect
import re
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import _agent
import bpy
import numpy as np
from bpy.app.handlers import persistent

from .. import image, snapshot
from .._eye import by_part, see
from .._memory_left import memory_left
from .._numbers import number, shown, whole
from .._result import returns
from ..schema import suggest
from . import _eyes, _faces, _form, _make, _paint, _place
from ._bank import bank
from ._camera import camera
from ._cel import toon
from ._clear import clear
from ._cliff import cliff
from ._cloth import band, cloth
from ._cloud import cloud
from ._coat import coat
from ._compare import Reference, gaps, laid, over, reference_arg
from ._eyes import Held
from ._fall import fall
from ._film import film as drawn_film
from ._film import reduced
from ._finish import finish
from ._fir import fir
from ._hair import hair
from ._hang import hang
from ._joint import joint
from ._land import land
from ._light import light, mist
from ._limb import limb
from ._lit import beside_falls, halved, lit
from ._live import idle, sway, wind
from ._meadow import meadow
from ._paint import BLENDS, keep_painted
from ._picture import (
    MODES,
    draw,
    is_simple_toon,
    line,
    rulers,
    seen_colours,
    skin,
    whole_skin,
)
from ._pleat import pleat
from ._pose import pose
from ._ready import figure
from ._reshape import reshape
from ._river import river
from ._rock import rock
from ._settle import settle
from ._sky import behind, sky
from ._tread import tread
from ._tree import tree
from ._trim import trim
from ._water import in_world, on_level, water
from ._work import (
    Journal,
    Missed,
    Work,
    history,
    path_arg,
    point_arg,
    resampled,
    smoothed,
    symmetry,
)

_KEPT = 8  # calls of ``do`` that can be undone
_ALSO = 4  # views beside the first in one picture
_TOLD, _TOLD_AFTER = 40, 12  # things told of in ``shows``: after a look, and after steps
_SMOOTH = 2048  # pixels: a LIT picture up to so large is drawn twice as large first
_FINER = (2.0, 1.5, 1.0)  # or less, where there is not the memory for it
_EACH_TAKES = 460  # bytes: what drawing one pixel of a LIT picture takes at most
_GROUPED = 4  # copies of a thing named together in ``shows``

#: Each step ``do`` takes, by the name to give as "do".
VERBS: dict[str, Callable[..., dict[str, Any]]] = {
    "sculpt": _form.sculpt, "move": _form.move, "bend": _form.bend, "outline": _form.outline, "reshape": reshape, "detail": _form.detail, "clear": clear,
    "tread": tread,
    "draw": _make.draw, "hair": hair, "form": _make.form, "block": _make.block, "revolve": _make.revolve, "add": _make.add,
    "poly": _make.poly, "band": band, "cloth": cloth, "pleat": pleat, "settle": settle, "trim": trim, "ridge": _make.ridge, "land": land, "rock": rock, "cliff": cliff, "water": water, "bank": bank, "river": river, "fall": fall,
    "faces": _faces.faces, "edges": _faces.edges, "slice": _faces.slice_, "surface": _faces.surface, "merge": _faces.merge,
    "paint": _paint.paint, "gradient": _paint.gradient, "sky": sky, "cloud": cloud, "light": light, "mist": mist, "toon": toon, "finish": finish,
    "place": _place.place, "pose": pose, "limb": limb, "joint": joint, "hang": hang, "fir": fir, "tree": tree, "meadow": meadow, "figure": figure, "scatter": _place.scatter, "coat": coat, "remove": _place.remove,
    "wind": wind, "sway": sway, "idle": idle, "camera": camera,
}
#: Steps done to each of several things when ``on`` names more than one.
_EACH = frozenset({"paint", "gradient", "surface", "detail", "slice", "band", "sway"})
#: Names a step may use for an argument that cannot, or need not, be spelled so in Python.
_ALIASES = {"all": "everything", "from": "start", "with": "with_", "open": "open_", "color": "colour", "colors": "colours"}


# -- Looking --------------------------------------------------------------------------------------


def _size(value: object, *, square: bool) -> tuple[int, int]:
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError("size must be one number, or [width, height]")
        width, height = (whole(v, "size", low=64, high=2048) for v in value)
        if square and width != height:
            raise ValueError("size: a view without perspective is square; give one number")
        return width, height
    longer = whole(value, "size", low=64, high=2048)
    return (longer, longer) if square else (longer, max(64, round(longer * 9 / 16)))


def _place_arg(value: object, arg: str) -> Any:
    """A place in the world: [x, y, z], or the middle of the object of that name."""
    if isinstance(value, str):
        obj = bpy.data.objects.get(value)
        if obj is None:
            raise ValueError(f"{arg}: there is no object {value!r}{suggest(value, bpy.data.objects.keys())}")
        bounds = _eyes.scene_bounds([obj])
        return np.array(obj.matrix_world.translation[:]) if bounds is None else 0.5 * (bounds[0] + bounds[1])
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 3:
        raise TypeError(f"{arg} must be a place, [x, y, z] in metres, or an object's name, not {shown(value)}")
    return np.array([number(v, arg) for v in value])


def _listed(value: object, arg: str) -> tuple[str, ...]:
    """Names given alone or in a list, as they were given."""
    names = () if value is None else [value] if isinstance(value, (str, bpy.types.Object)) else value
    if not isinstance(names, (list, tuple)):
        raise TypeError(f"{arg} must be names of objects, not {shown(value)}")
    return tuple(name.name if isinstance(name, bpy.types.Object) else str(name) for name in cast("Sequence[object]", names))


def _view_of(chosen: list[bpy.types.Object] | None, view: object, at: object, across: object, stand: object, toward: object,
             lens: float, size: object) -> Held:
    """A new view, or the one kept under a name."""
    only = None if chosen is None else {obj.session_uid for obj in chosen}
    everything = _eyes.visible()
    centre = None if at is None else _place_arg(at, "at")
    wide = None if across is None else number(across, "across", low=1e-6)
    if stand is not None or toward is not None:
        if stand is None:
            raise ValueError("toward needs 'stand', where to look from")
        eye = _place_arg(stand, "stand")
        middle, _radius, _reach = _eyes.framed(chosen or everything, centre, wide)
        target = middle if toward is None else _place_arg(toward, "toward")
        width, height = _size(size, square=False)
        return _eyes.hold(_eyes.free(eye, target, number(lens, "lens", low=1.0, high=1000.0), width, height), only, target)
    if not isinstance(view, str):
        raise TypeError(f"view must be a view's name, not {shown(view)}")
    if re.fullmatch(r"az-?\d+(\.\d+)?", view):  # level with it
        view += "el0"
    if view.upper() in {"CAMERA", "PERSON"}:
        seen = _eyes.through(view.upper(), max(_size(size, square=False)))
        bounds = _eyes.scene_bounds(chosen or everything)
        away = 5.0 if bounds is None else max(float(np.linalg.norm(0.5 * (bounds[0] + bounds[1]) - seen.eye)), 0.1)
        return _eyes.hold(seen, only, seen.eye + seen.direction * away)
    name = snapshot._check_view(view, "look")  # pyright: ignore[reportPrivateUsage]
    towards = np.array(snapshot.view_vectors(name)[0][:])
    middle, radius, reach = _eyes.framed(chosen or everything, centre, wide)
    return _eyes.hold(_eyes.direct(towards, middle, radius, _size(size, square=True)[0], reach=reach), only, middle, (middle, radius))


@returns("view", "size", "metres_across", "shows", "notes", "picture", optional=("reference", "also"),
         nested={"shows": ("name", "box", "share", "copies?"), "reference": ("overlap", "mean_px", "largest"), "also": ("view", "box")})
def look(objects: str | Sequence[str] | None = None, view: str = "three_quarter", *, without: str | Sequence[str] | None = None, at: Sequence[float] | str | None = None,
         across: float | None = None, box: Sequence[float] | None = None, stand: Sequence[float] | None = None,
         toward: Sequence[float] | str | None = None, lens: float = 50.0, size: int | Sequence[int] = 768, mode: str = "COLOUR",
         wire: bool = False, grid: bool = True, light: Sequence[float] | None = None,
         reference: str | Mapping[str, Any] | None = None, also: str | Sequence[str] | None = None, picture: str | None = None) -> dict[str, Any]:
    """
    A picture to work in: its view is kept, so that ``do`` knows what its pixels are.

    :param objects: Show just these; the rest is hidden from this view only. ``"Hair*"`` is all whose names begin so, those made
        later too. None: all that is visible.
    :param without: Leave these out of the view, named likewise.
    :param view: ``"front"``, ``"back"``, ``"left"``, ``"right"``, ``"top"``, ``"bottom"``, ``"three_quarter"`` or
        ``"az30el20"`` (degrees round from the front, and up; ``"az30"`` is level), all without perspective, so that a pixel is as long
        everywhere; ``"camera"``, the scene's; ``"person"``, what the person at Blender sees; or the name of a view had
        before (``"v3"``), to look from there again.
    :param at: The middle of the view: a place [x, y, z] or an object's name. Default: the middle of what shows.
    :param across: How many metres the picture is wide. With ``at``, an empty scene gives an empty canvas.
    :param box: Look closer at a part of the view: [left, top, right, bottom], its pixels. A new view, for fine work.
    :param stand: Look with perspective from this place (for landscapes, rooms and a camera's-eye check) ...
    :param toward: ... to this one, or an object; default the middle of what shows.
    :param size: Pixels, one number or (with perspective) [width, height]; 64 to 2048.
    :param mode: ``"COLOUR"`` (materials' own colours, softly lit), ``"CLAY"`` (form alone), ``"FLAT"`` (colours alone, for
        painting), ``"TOON"`` (as ``agent.toon`` shades it), ``"LIT"`` (as a game shows it, in the scene's own light, which the step ``light``
        sets: sun and shadows, air, water that mirrors, glow; drawn here, without a graphics card), ``"NORMAL"`` or ``"SILHOUETTE"``.
    :param wire: Draw the mesh's faces.
    :param grid: Pixel numbers along the edges and a small cross every 100 pixels.
    :param light: Toward the light, in the world, for ``"CLAY"`` and ``"COLOUR"``: turn it to read a form.
    :param reference: A picture to work from: its path, or {"path", "how": ``"OVER"`` | ``"OUTLINE"`` | ``"BESIDE"``,
        "fit": ``"FRAME"`` (the picture fills the view) | ``"SUBJECT"`` (its figure is brought over what is modelled),
        "opacity", "crop"}. The answer then says how well the two outlines agree and where they are furthest apart.
    :param also: Up to four more views to draw beside it, half as large: ``"left"``, ``"back"``, ``"az45el20"`` of the same place
        and width, or views had before. Each has a name of its own to work in.
    :param picture: Where to write the PNG; default a temporary file.
    :return: ``view``, the name for ``do``; ``size``; ``metres_across``; ``shows``, what is in the picture with the ``box``
        it takes up and its ``share`` of the picture (``copies``: how many copies of it are counted together); ``notes``;
        ``picture``; ``reference``; ``also``, each view beside it with the ``box`` of the picture it is drawn in.
    """
    asked, hidden = _listed(objects, "objects"), _listed(without, "without")
    if objects is not None and not asked:
        raise ValueError("objects is empty: name some, or leave it out for all that shows")
    left_out = set() if not hidden else {obj.session_uid for obj in _eyes.things(list(hidden), "without")}
    chosen = _eyes.things(list(asked), "objects") if asked else _eyes.visible() if left_out else None
    if chosen is not None:
        chosen = [obj for obj in chosen if obj.session_uid not in left_out]
    if isinstance(cast(object, view), str) and view in _eyes.names():
        held = _eyes.held(view)
        if any(entry is not None for entry in (at, across, stand, toward)):
            raise ValueError(f"view {view!r} is kept as it is: leave out at, across, stand and toward, or name another view")
        if chosen is not None:
            held.only, held.asked, held.without = frozenset(obj.session_uid for obj in chosen), asked, hidden
    else:
        held = _view_of(chosen, view, at, across, stand, toward, lens, size)
        held.asked, held.without = asked, hidden
    if box is not None:
        if isinstance(box, str) or not isinstance(cast(object, box), (Sequence, np.ndarray)) or len(box) != 4:
            raise TypeError(f"box must be [left, top, right, bottom], not {shown(box)}")
        left, top, right, bottom = (number(v, "box", low=-1e4, high=1e4) for v in box)
        if right - left < 4.0 or bottom - top < 4.0:
            raise ValueError("box must be at least 4 pixels wide and high, [left, top, right, bottom]")
        closer = _eyes.inner(held.view, (left, top, right, bottom), max(_size(size, square=False)))
        focus = _eyes.place_at(held.view, np.array([[0.5 * (left + right), 0.5 * (top + bottom)]]), held.focus_depth)[0]
        wide = held
        held = _eyes.hold(closer, held.only, focus)
        held.asked, held.without = wide.asked, wide.without
    held.drawn = {"mode": _mode(mode), "wire": bool(wire), "grid": bool(grid), "light": None if light is None else _place_arg(light, "light"),
                  "reference": reference_arg(reference)}
    return _drawn(held, picture, [], others=_beside(held, also))


def places_at(pixels: Sequence[Sequence[float]], view: str | None = None, *, on: str | None = None, level: float | None = None) -> list[list[float] | None]:
    """
    The places in the world that show at pixels of a picture: to put there what you build yourself, with ``bpy`` or another module.

    :param pixels: [[x, y], ...] of the picture.
    :param view: The picture's view, as ``look`` named it; the latest by default.
    :param on: On this object, whatever stands before it. Default: what shows there.
    :param level: On a level so many metres high instead, whether anything is there or not: over water, or beyond a ground's edge.
    :return: For each pixel [x, y, z] in metres, or None where nothing is there.
    """
    held = _eyes.held(view)
    spots = path_arg(pixels, "pixels", least=1)[:, :2]
    if level is not None:
        found = on_level(held.view, spots, number(level, "level", low=-1e6, high=1e6))
    elif on is not None:
        near, far = (_eyes.place_at(held.view, spots, depth) for depth in (1.0, 2.0))
        way = (far - near) / np.linalg.norm(far - near, axis=1, keepdims=True)
        hit, away = in_world(Work(held, Journal(held.name)).named(on)).cast(near, way)
        found = np.where((hit >= 0)[:, None], near + np.where(hit >= 0, away, 0.0)[:, None] * way, np.nan)
    else:
        found, _normals = Work(held, Journal(held.name)).places(spots, None, snap=False)
    return [[round(float(v), 4) for v in place] if np.isfinite(place).all() else None for place in found]


def pixels_at(places: Sequence[Sequence[float]], view: str | None = None) -> list[list[float] | None]:
    """
    The pixels of a picture where places of the world show, whatever stands before them: to aim a step at something you know the place of.

    :param places: [[x, y, z], ...] in metres.
    :param view: The picture's view, as ``look`` named it; the latest by default.
    :return: For each place [x, y], also beyond the picture's edges, or None for one behind the eye.
    """
    there = np.array([_place_arg(place, "places") for place in places], dtype=np.float64).reshape(-1, 3)
    spots, depths = _eyes.held(view).view.project(there)
    return [[round(float(v), 1) for v in spot] if depth > 0.0 and np.isfinite(spot).all() else None for spot, depth in zip(spots, depths, strict=True)]


def _mode(value: object) -> str:
    if not isinstance(value, str) or value.upper() not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}, not {shown(value)}{suggest(str(value).upper(), MODES)}")
    return value.upper()


def _named(sight: Any) -> tuple[dict[int, str], dict[str, int]]:
    """What each part that shows is called: many copies of one mesh, such as tufts of grass, by the first one's name; and how
    many of them there are."""
    showing = [int(k) for k in np.unique(sight.part[sight.part >= 0])]
    owners: dict[int, bpy.types.Object] = {k: sight.parts[k].owner for k in showing}
    same: dict[int, set[str]] = {}
    for owner in owners.values():
        if owner.data is not None:
            same.setdefault(owner.data.session_uid, set()).add(owner.name)
    first = {uid: min(names, key=lambda name: (len(name), name)) for uid, names in same.items() if len(names) >= _GROUPED}
    out = {k: owner.name if owner.data is None else first.get(owner.data.session_uid, owner.name) for k, owner in owners.items()}
    return out, {name: len(same[uid]) for uid, name in first.items()}


def _beside(held: Held, also: object) -> list[Held]:
    """The views to draw beside one: those had before by their names, others of the same place, as wide."""
    if also is None:
        return []
    names = [also] if isinstance(also, str) else also
    if not isinstance(names, (list, tuple)) or not 1 <= len(names) <= _ALSO:
        raise ValueError(f"also must be one to {_ALSO} names of views, such as ['left', 'back'], not {shown(also)}")
    half = max(64, (max(held.view.width, held.view.height) - 4) // 2)
    only = held.only
    out: list[Held] = []
    kept = held.drawn.setdefault("beside", {})
    for name in names:
        if isinstance(name, str) and kept.get(name) in _eyes.names():
            other = _eyes.held(kept[name])
        elif isinstance(name, str) and name in _eyes.names():
            had = _eyes.held(name)  # that view stays as it is: this is another, of the same place
            tall, broad = had.view.height, had.view.width
            other = _eyes.hold(_eyes.inner(had.view, (0.0, 0.0, broad, tall), min(half, max(broad, tall))), only, had.focus, had.sphere)
        else:
            chosen = None if only is None else [obj for obj in bpy.context.scene.objects if obj.session_uid in only]
            wide = held.view.pixel_size(held.focus_depth) * held.view.width
            other = _view_of(chosen, name, held.focus.tolist(), wide, None, None, 50.0, half)
        kept[name] = other.name
        other.drawn = {**held.drawn, "reference": None, "beside": {}}
        other.asked, other.without = held.asked, held.without
        out.append(other)
    _ = _eyes.held(held.name)  # the latest is still the one worked in
    return out


def _with_beside(top: Any, others: Sequence[Held]) -> tuple[Any, list[dict[str, Any]]]:
    """A picture with others at its right, two over each other, and where each of them is in it."""
    tall = top.shape[0]
    pictures = [_seen(other, see(other.view, only=other.only, extra=skin)) for other in others]
    pictures = [rulers(small) if other.drawn.get("grid", True) else small for small, other in zip(pictures, others, strict=True)]
    out, told, left = [top], list[dict[str, Any]](), top.shape[1] + 4
    for start in range(0, len(pictures), 2):
        pair = pictures[start:start + 2]
        wide = max(small.shape[1] for small in pair)
        column = np.empty((max(tall, sum(small.shape[0] + 4 for small in pair) - 4), 4 + wide, 4), dtype=top.dtype)
        column[...] = (0.08, 0.08, 0.09, 1.0)
        y = 0
        for other, small in zip(others[start:start + 2], pair, strict=True):
            column[y:y + small.shape[0], 4:4 + small.shape[1]] = small
            told.append({"view": other.name, "box": [left, y, left + small.shape[1], y + small.shape[0]]})
            y += small.shape[0] + 4
        out.append(column)
        left += wide + 4
    lowest = max(part.shape[0] for part in out)
    padded = []
    for part in out:
        full = np.zeros((lowest, part.shape[1], 4), dtype=top.dtype)
        full[..., 3] = 1.0
        full[:part.shape[0]] = part
        padded.append(full)
    return np.concatenate(padded, axis=1), told


def _seen(held: Held, sight: Any, notes: list[str] | None = None) -> Any:
    """A view's picture alone, its sky behind it."""
    how = held.drawn
    mode, covered = how.get("mode", "COLOUR"), sight.part >= 0
    if mode == "LIT":
        return _lit_picture(held, notes)
    top = _toon(held, covered) if mode == "TOON" and _has_toon(sight) else draw(sight, mode, wire=how.get("wire", False), light=how.get("light"))
    if mode in {"COLOUR", "FLAT", "TOON"}:
        behind(top, held.view, covered)
    return top


def _lit_picture(held: Held, notes: list[str] | None = None) -> Any:
    """A view as a game shows it, drawn twice as large and made smaller, so that its edges are smooth."""
    view = held.view
    times = _how_fine(view.width, view.height, [] if notes is None else notes)
    large = dataclasses.replace(view, width=round(times * view.width), height=round(times * view.height))
    top = lit(see(large, only=beside_falls(held.only), extra=whole_skin), held.only, light=held.drawn.get("light"))
    return halved(top) if times == 2.0 else reduced(top, view.width, view.height) if times > 1.0 else top


def _how_fine(wide: int, tall: int, notes: list[str]) -> float:
    """How many times as large a LIT picture is drawn before it is made smaller. Of too large a one nobody hears again: the system ends the program."""
    if max(wide, tall) > _SMOOTH:
        return 1.0
    left = memory_left()
    if left is None:
        return _FINER[0]
    needed = wide * tall * _EACH_TAKES
    times = next((entry for entry in _FINER if needed * entry ** 2 < 0.85 * left), _FINER[-1])
    if times < _FINER[0]:
        notes.append(f"LIT is drawn {times:g} times as fine here and not {_FINER[0]:g} times, so its edges are rougher: {left / 1e9:.1f} GB of memory are free, and that takes "
                     f"{needed * _FINER[0] ** 2 / 1e9:.1f}. End other programs, or ask for a smaller size")
    return times


def _drawn(held: Held, picture: str | None, notes: list[str], marks: Sequence[Any] = (), others: Sequence[Held] = (),
           changed: Sequence[str] | None = None) -> dict[str, Any]:
    """Draw a view as it was asked for, and say what is in it (``changed``: these before the rest, of which only the largest)."""
    view, how = held.view, held.drawn
    sight = see(view, only=held.only, extra=skin)
    covered = sight.part >= 0
    notes = [*notes]
    top = _seen(held, sight, notes)
    found: dict[str, Any] = {"view": held.name, "size": [view.width, view.height],
                             "metres_across": float(f"{view.pixel_size(held.focus_depth) * view.width:.4g}")}
    shows: dict[str, list[Any]] = {}
    named, copies = _named(sight)
    for k, here in by_part(sight.part.reshape(-1)):
        rows, columns = here // view.width, here % view.width
        name = named[k]
        box = [int(columns.min()), int(rows[0]), int(columns.max()) + 1, int(rows[-1]) + 1]
        old = shows.get(name)
        shows[name] = [box, len(here)] if old is None else [
            [min(old[0][0], box[0]), min(old[0][1], box[1]), max(old[0][2], box[2]), max(old[0][3], box[3])], old[1] + len(here)]
    order = sorted(shows, key=lambda name: (changed is not None and name not in changed, -shows[name][1]))
    most = _TOLD if changed is None else max(_TOLD_AFTER, min(sum(name in shows for name in changed) + 4, _TOLD))
    found["shows"] = [{"name": name, "box": shows[name][0], "share": round(shows[name][1] / covered.size, 4),
                       **({"copies": copies[name]} if name in copies else {})} for name in order[:most]]
    if len(order) > most:
        notes = [*notes, f"{len(order) - most} smaller things show too"]
    if not order:
        notes = [*notes, "nothing shows in this view: it is an empty canvas to draw on"]
    if sight.left_out:
        notes = [*notes, f"{sight.left_out} things, the smallest here, were left out: there are too many faces to draw. Give what stands far off fewer"]
    reference = cast("Reference | None", how.get("reference"))
    if reference is not None:
        other, mask = laid(reference, covered, view.width, view.height)
        top = over(top, reference, other, mask)
        compared = gaps(covered, mask)
        if compared is not None:
            found["reference"] = compared
    for mark in marks:
        line(top, mark, 1.5, (1.0, 0.55, 0.1), 0.7)
    if how.get("grid", True):
        top = rulers(top, every=100 if max(view.width, view.height) <= 1200 else 200)
    if others:
        for other in others:
            other.only = held.only
        top, found["also"] = _with_beside(top, others)
    path = Path(picture) if picture is not None else _folder() / f"{held.name}.png"
    _ = image.write(path, top, origin="TOP")
    found["notes"], found["picture"] = notes, str(path)
    return found


_temporary: tempfile.TemporaryDirectory[str] | None = None


def _folder() -> Path:
    global _temporary
    if _temporary is None:
        _temporary = tempfile.TemporaryDirectory(prefix="agent_hand_")
    return Path(_temporary.name)


def _has_toon(sight: Any) -> bool:
    """Whether anything in the view has a toon look that only ``agent.toon`` can draw."""
    from .. import toon

    settings = ((part.owner, toon.settings_of(part.owner)) for part in sight.parts)
    return any(own is not None and not is_simple_toon(own, obj) for obj, own in settings)


def _toon(held: Held, covered: Any) -> Any:
    """The view as the toon materials set up on what is in it show it: drawn on a square that holds it."""
    from mathutils import Matrix

    from .. import toon

    view = held.view
    size = max(view.width, view.height)
    clip = view.to_clip.copy()
    clip[0] *= view.width / size
    clip[1] *= view.height / size
    objects = [obj for obj in _eyes.visible() if obj.type in {'MESH', 'CURVE', 'SURFACE', 'META', 'FONT'}
               and (held.only is None or obj.session_uid in held.only)]
    top = np.empty((view.height, view.width, 4), dtype=np.float32)
    top[...] = (0.23, 0.24, 0.26, 1.0)
    if not objects or not covered.any():
        return top
    buffer = snapshot._draw_gbuffer(  # pyright: ignore[reportPrivateUsage]
        objects, bpy.context.evaluated_depsgraph_get(), Matrix(view.world_to_view.tolist()), Matrix(clip.tolist()), size,
        toon.gbuffer_attributes(objects))
    pixels = toon.shade(buffer)[::-1].astype(np.float32) / 255.0
    left, low = (size - view.width) // 2, (size - view.height) // 2
    return pixels[low:low + view.height, left:left + view.width].copy()


# -- Doing ----------------------------------------------------------------------------------------


def _picked(work: Work, value: Any, seen: list[Any]) -> Any:
    """Colours given as ``{"at": [x, y]}``, what a thing is painted at a pixel, in the place of which they stand; ``seen``: the
    look they are read from, once there is one."""
    if isinstance(value, Mapping):
        if set(cast("Mapping[str, Any]", value)) != {"at"}:
            raise ValueError(f"a colour is '#rrggbb', [r, g, b] or {{'at': [x, y]}}, the colour at a pixel, not {shown(value)}")
        spot = point_arg(cast("Mapping[str, Any]", value)["at"], "colour at")
        if not seen:
            seen.append(see(work.view, only=work.held.only, extra=skin))
        found = seen_colours(seen[0], spot[None])[0]
        if np.isnan(found).any():
            raise ValueError(f"colour: nothing shows at the pixel [{spot[0]:g}, {spot[1]:g}] to take a colour from")
        return found.tolist()
    if isinstance(value, (list, tuple)):
        return [_picked(work, entry, seen) for entry in cast("Sequence[Any]", value)]
    return value


def _arguments(work: Work, verb: str, step: Mapping[str, Any]) -> dict[str, Any]:
    """A step's arguments as its function takes them; ValueError for one it does not know."""
    seen: list[Any] = []
    known = list(inspect.signature(VERBS[verb]).parameters)[1:]
    out: dict[str, Any] = {}
    for key, value in step.items():
        if key == "do":
            continue
        name = _ALIASES.get(key, key)
        if name not in known:
            names = [_spelled(entry) for entry in known]
            raise ValueError(f"{verb} has no {key!r}{suggest(str(key), names)}; it takes {', '.join(names)}")
        if name in out:
            raise ValueError(f"{key!r} is given twice")
        if name == "colours" and isinstance(value, Mapping) and "at" not in value:  # each with a name of its own
            out[name] = {role: _picked(work, entry, seen) for role, entry in cast("Mapping[str, Any]", value).items()}
        else:
            out[name] = _picked(work, value, seen) if name in {"colour", "colours"} else value
    return out


def _step(work: Work, verb: str, step: Mapping[str, Any]) -> dict[str, Any]:
    """Do one step, to each thing when ``on`` names several."""
    on: object = step.get("on", work.on)
    if verb not in _EACH or on is None or (isinstance(on, str) and "*" not in on):
        return VERBS[verb](work, **_arguments(work, verb, step))
    found = _eyes.things(on, "on")
    given = _arguments(work, verb, step)
    told: list[dict[str, Any]] = []
    missed: list[str] = []
    for obj in found:
        if verb in {"paint", "gradient"} and not _is_under(work, obj, given):
            missed.append(obj.name)
            continue
        work.alone = None
        try:
            told.append(VERBS[verb](work, **{**given, "on": obj.name}))
        except Missed:
            missed.append(obj.name)
    if not told:
        raise ValueError(f"on: none of these {len(found)} things is there")
    if missed:
        work.note(f"{verb}: {len(missed)} of {len(found)} things were not under it: {', '.join(missed[:6])}{' ...' if len(missed) > 6 else ''}")
    if len(told) == 1:
        return told[0]
    added = {key: sum(entry[key] for entry in told) for key in ("texels", "vertices", "faces") if all(key in entry for entry in told)}
    names = [name for name in (entry.get("on", entry.get("made")) for entry in told) if name is not None]
    return {"on" if "on" in told[0] else "made": names, **added}


def _is_under(work: Work, obj: bpy.types.Object, given: Mapping[str, Any]) -> bool:
    """Whether a stroke or an area lies on any of a thing, seen alone."""
    if given.get("path") is None and given.get("area") is None:
        return True
    from .._strokes import inside

    if obj.type != 'MESH':
        return False
    work.alone = obj
    rows, columns = np.nonzero(work.parts_of(obj))
    if not len(rows):
        return False
    pixels = np.column_stack([columns, rows]).astype(np.float64) + 0.5
    if given.get("area") is not None:
        outline = path_arg(given["area"], "area", least=3)
        near = ((pixels >= outline.min(axis=0)) & (pixels <= outline.max(axis=0))).all(axis=1)
        return bool(inside(pixels[near], outline).any())
    line, _along = resampled(smoothed(path_arg(given["path"], "path")), 4.0)
    width = given.get("width", 30)
    reach = 0.5 * float(np.max(cast(Any, width))) if isinstance(width, (int, float, list, tuple)) else 15.0
    near = ((pixels >= line.min(axis=0) - reach) & (pixels <= line.max(axis=0) + reach)).all(axis=1)
    return any(bool((np.abs(pixels[near] - spot).max(axis=1) < max(reach, 1.0)).any()) for spot in line)


def _spelled(name: str) -> str:
    return {"everything": "all", "with_": "with", "open_": "open"}.get(name, name)


@returns("view", "size", "metres_across", "shows", "notes", "picture", "steps", "changed", "undoable", optional=("reference", "also"),
         nested={"shows": ("name", "box", "share", "copies?"), "reference": ("overlap", "mean_px", "largest"), "also": ("view", "box")})
def do(steps: Sequence[Mapping[str, Any]] | Mapping[str, Any], view: str | None = None, *, on: str | Sequence[str] | None = None,
       mirror: str | None = None, marks: bool = False, also: str | Sequence[str] | None = None, draw: bool = True,
       picture: str | None = None) -> dict[str, Any]:
    """
    Do steps at the pixels of a view, in order, and look again from there. All or nothing: when one cannot be done, what
    was done before it is put back.

    :param steps: A list of ``{"do": verb, ...}``; ``verbs()`` lists the verbs and what each takes.
    :param view: The view the pixels are of (``look``'s ``view``); default the latest.
    :param on: The object to work on where a step does not say; default what is under its first pixel. ``"Hair*"``, or a list: each
        of several, for the steps that take that.
    :param mirror: Do each step on the other side too, across these axes of the object (``"X"``); a step may say its own.
    :param marks: Draw the lines the steps followed on the new picture.
    :param also: As for ``look``: other views to draw beside the new picture, to see the form from all round at once.
    :param draw: False: no new picture (``picture`` is then ``""``).
    :return: As ``look``, with ``steps`` (what each did), ``changed`` (the names of what is new or different) and
        ``undoable`` (how many calls ``undo`` can take back).
    :raises ValueError: Naming the step that could not be done; nothing is changed then.
    """
    if isinstance(steps, Mapping):
        steps = [steps]
    if isinstance(steps, str) or not isinstance(cast(object, steps), Sequence) or not steps:
        raise TypeError(f"steps must be a list of {{'do': ...}}, not {shown(steps)}")
    held = _eyes.held(view)
    journal = Journal(held.name)
    work = Work(held, journal, on, symmetry(mirror))
    only = held.only
    told: list[dict[str, Any]] = []
    if bpy.context.mode not in {'OBJECT', 'SCULPT'}:
        raise ValueError("Blender is in " + bpy.context.mode.replace("_", " ").title() + " Mode: switch to Object Mode first")
    others = _beside(held, also)
    history.append(journal)
    for index, step in enumerate(steps):
        verb: Any = step.get("do") if isinstance(cast(object, step), Mapping) else None
        try:
            if not isinstance(verb, str) or verb not in VERBS:
                raise ValueError(f"'do' must be one of {', '.join(VERBS)}, not {shown(verb)}{suggest(str(verb), VERBS)}")
            journal.steps.append(verb)
            work.alone = None
            told.append({"do": verb, **_step(work, verb, step)})
        except Exception as ex:
            history.remove(journal)
            _ = journal.put_back()
            held.only = only
            called = step.get("name") if isinstance(cast(object, step), Mapping) else None
            what = f"{verb} {called!r}" if isinstance(called, str) else str(verb)  # of eighty forms, which
            where = f"step {index + 1} of {len(steps)} ({what})" if len(steps) > 1 else str(verb)
            kind = ex if isinstance(ex, (ValueError, TypeError, RuntimeError)) else None
            if kind is None:
                raise
            text = f"{where}: {ex}" + ("; nothing was changed" if len(steps) > 1 else "")
            raise (TypeError if isinstance(ex, TypeError) else ValueError)(text) from ex
    for mesh, _was, name in journal.meshes:
        journal.left[name] = _agent.attribute_hashes(mesh)
    while len(history) > _KEPT:
        history.pop(0).let_go()
    if draw:
        found = _drawn(held, picture, work.notes, work.marks if marks else (), others, work.changed)
    else:
        found = {"view": held.name, "size": [held.view.width, held.view.height],
                 "metres_across": float(f"{held.view.pixel_size(held.focus_depth) * held.view.width:.4g}"), "shows": [],
                 "notes": work.notes, "picture": ""}
    return {**found, "steps": told, "changed": work.changed, "undoable": len(history)}


@returns("undone", "left", "notes")
def undo(count: int = 1, *, force: bool = False) -> dict[str, Any]:
    """
    Take back the last calls of ``do``, as if they had not been.

    :param count: How many; the last 8 can be taken back.
    :param force: Also when something else changed one of the meshes since (that change is lost too).
    :return: ``undone``, the verbs of the steps taken back, by call; ``left``, how many calls can still be; ``notes``.
    """
    many = whole(count, "count", low=1, high=_KEPT)
    if not history:
        raise ValueError("there is nothing to undo")
    if many > len(history):
        raise ValueError(f"count: only {len(history)} calls of do can be undone")
    undone: list[list[str]] = []
    notes: list[str] = []
    for _round in range(many):
        journal = history[-1]
        if not force:
            for mesh, _was, name in journal.meshes:
                try:
                    same = _agent.attribute_hashes(mesh) == journal.left.get(name)
                except ReferenceError:
                    same = True
                if not same:
                    raise ValueError(f"mesh {name!r} was changed by something else since; force=True takes that back too"
                                     + (f" ({len(undone)} calls were undone)" if undone else ""))
        _ = history.pop()
        lost = journal.put_back()
        notes += [f"could not be put back: {what}" for what in lost]
        undone.append(journal.steps)
    bpy.context.view_layer.update()
    return {"undone": undone, "left": len(history), "notes": notes}


# -- Films ----------------------------------------------------------------------------------------


@returns("pictures", "drawn", "left", "each", "folder", "film", "picture", "notes")
def film(way: Sequence[Mapping[str, Any]], folder: str, *, size: Sequence[int] = (1280, 720), fps: float = 24.0, finer: float = 1.5,
         focus: Sequence[float] | str | None = None, stop: float = 4.0, until: float | None = None, share: Sequence[int] = (0, 1),
         seconds: float | None = None) -> dict[str, Any]:
    """
    A film of the scene as mode LIT shows it, along a camera's way. Water flows in it, falls fall, clouds and mist go with the wind, and
    what the steps ``wind``, ``sway`` and ``idle`` were done to moves. The scene stays as it is.

    It takes seconds for each picture, and there are hundreds: give ``seconds``, and call it again with the same arguments, as often
    as ``left`` is not 0; pictures that are there are not drawn again. Look at a small one of few pictures first (``size`` [640, 360],
    ``fps`` 6). After a change in the scene take another folder.

    :param way: Where the camera is at which second, in their order, the first at 0: ``[{"at": 0, "stand": [x, y, z], "toward": [x, y, z],
        "lens": 28}, {"at": 6, ...}]``. Between them it goes on a smooth line, and it is at rest at both ends. Places may be objects' names. A lens
        that is left out is the one before. Two with the same place give a camera that stands still.
    :param folder: Where its pictures go, one folder for one film; ``film.mp4`` is made of them there when all are drawn (with ffmpeg, if
        the machine has it).
    :param size: [width, height] in pixels, both even.
    :param finer: How many times as fine it is drawn before it is made smaller: 1 is quick and has steps along its edges, 1.5 or 2 has none.
    :param focus: A place, or an object's name, that the lens is focused on: what lies well behind it is blurred, the more the nearer the camera is
        to it. None: all is sharp.
    :param stop: The lens's f-number: 2 blurs much, 8 little.
    :param until: Only the pictures before this second.
    :param share: [which, of how many]: for several Blenders with the same scene that draw one film into one folder together, [0, 3], [1, 3] and [2, 3].
        One that is done with its part goes on with what the others have not begun. As many as fit into the memory; each uses a little more than one core.
    :param seconds: Stop after about so long. None: when all is drawn.
    :return: ``pictures``, how many the film has; ``drawn``, how many were drawn now, and ``left``, how many are still missing; ``each``, seconds
        for one; ``film``, the film's path once it is whole, else None; ``picture``, a sheet of a dozen of its pictures, the first at the top left.
    """
    return drawn_film(way, folder, size=size, fps=fps, finer=finer, focus=focus, stop=stop, until=until, share=share, seconds=seconds)


# -- Words ----------------------------------------------------------------------------------------


def verbs(name: str | None = None) -> str:
    """The steps ``do`` takes: all in short, or one in full."""
    text = (Path(__file__).parent / "verbs.md").read_text(encoding="utf-8")
    if name is None:
        return text
    if name not in VERBS:
        raise ValueError(f"there is no step {name!r}{suggest(str(name), VERBS)}; steps: {', '.join(VERBS)}")
    parts = text.split("\n## ")
    return next(part for part in parts if part.split("\n", 1)[0].split()[0].strip("`") == name)


def guide(topic: str | None = None) -> str:
    """How to work by hand and get it to look right: how to go about it, in what order and what to check, or one topic; "all" is all of them."""
    text = (Path(__file__).parent / "guide.md").read_text(encoding="utf-8")
    if topic is not None and isinstance(cast(object, topic), str) and topic.lower() == "all":
        return text
    if topic is None:
        return "\n".join((text.split("\n## ", 1)[0], guide("order"), guide("judging")))
    parts = {part.split("\n", 1)[0].strip().lower(): "## " + part for part in text.split("\n## ")[1:]}
    if not isinstance(cast(object, topic), str) or topic.lower() not in parts:
        raise ValueError(f"there is no topic {shown(topic)}{suggest(str(topic).lower(), parts)}; topics: {', '.join(parts)}")
    return parts[topic.lower()]


# -- With the file --------------------------------------------------------------------------------


@persistent
def _forget(*_unused: object) -> None:
    """Another file, or Blender's own undo, replaces every data-block: what was kept is no longer about them."""
    history.clear()
    _eyes.forget()


@persistent
def _forget_history(*_unused: object) -> None:
    history.clear()


for _handlers, _handler in ((bpy.app.handlers.load_post, _forget), (bpy.app.handlers.undo_post, _forget_history),
                            (bpy.app.handlers.redo_post, _forget_history), (bpy.app.handlers.save_pre, keep_painted)):
    if _handler not in _handlers:
        _handlers.append(_handler)
