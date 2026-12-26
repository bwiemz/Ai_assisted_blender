# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""The step of ``agent.hand.do`` that gives things the toon look for good: in the file, in a render and for a game engine."""

from __future__ import annotations

__all__ = ("one_picture", "toon")

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import bpy
import numpy as np

from .._numbers import number, whole
from ._carry import carried
from ._eyes import things
from ._layout import lay_out
from ._paint import new_image, picture_size
from ._picture import Paints, paints_of
from ._work import LAID_OUT, Work, check_colour, linear

if TYPE_CHECKING:
    from ..toon import ToonSettings

LINE = 0.002  # metres: the outline of a person-sized thing
_MOST = 800_000  # faces that are laid out in a picture


def toon(work: Work, *, on: object, width: float | None = None, line: object = None, shadow: object = None, soft: float | None = None,
         rim: float | None = None, off: bool = False, texture: int | None = None) -> dict[str, Any]:
    """Two bands of light and an outline, as materials and a modifier of the things themselves (``agent.toon.setup``)."""
    from .. import toon as _toon

    found = things(on, "on")
    size = None if texture is None else whole(texture, "texture", low=64, high=8192)
    given: dict[str, Any] = {}
    if soft is not None:
        given["shadow_softness"] = 0.5 * number(soft, "soft", low=0.0, high=1.0)
    if rim is not None:
        given["rim"] = number(rim, "rim", low=0.0, high=1.0)
    for field, value, arg in (("shadow_tint", shadow, "shadow"), ("outline_color", line, "line")):
        if value is not None:
            given[field] = (*(float(v) for v in linear(check_colour(value, arg))), 1.0)
    thick = None if width is None else number(width, "width", low=0.0, high=200.0)
    done: list[str] = []
    for obj in found:
        if obj.type != 'MESH':
            raise TypeError(f"on: {obj.name!r} is a {obj.type.lower()}, not a mesh")
        before = _toon.settings_of(obj)
        if off:
            if before is not None:
                _toon.remove(obj)
                work.journal.ways.append(look_again(obj, before))
                work.touch(obj)
                done.append(obj.name)
            continue
        mesh = work.editable(obj)
        if mesh.users > 1:
            raise ValueError(f"on: {mesh.users} things share {obj.name!r}'s mesh, whose materials would change too: "
                             "JOIN them, or make their meshes their own")
        settings = {} if before is None else before.to_dict()
        if before is None:
            looks = [paints_of(slot.material) for slot in obj.material_slots]
            if any(look.attribute is not None for look in looks) or len({(look.image, tuple(look.colour)) for look in looks}) > 1:
                settings["base_color"] = one_picture(work, obj, mesh, size)
        if thick is not None:
            middle = work.view.project(_middle(obj))[1]
            settings["outline_width"] = thick * work.view.pixel_size(float(middle[0]))
        elif before is None:
            settings["outline_width"] = min(LINE, 0.004 * max(obj.dimensions[:]))
        # Without a colour of its own, setup takes the one of the thing's material.
        _ = _toon.setup(obj, {**settings, **given} if "base_color" in settings else None, **({} if "base_color" in settings else {**settings, **given}))
        work.journal.ways.append(look_again(obj, before))
        work.touch(obj)
        done.append(obj.name)
    if not done:
        raise ValueError("on: none of these has the toon look")
    scene = bpy.context.scene
    if not off and scene is not None and not any(entry.type == 'LIGHT' for entry in scene.objects):
        work.note("the scene has no light: in a render everything is in shadow until there is a sun")
    return {"on": done, "outline_mm": round(1000.0 * max((settings.outline_width for settings in map(_toon.settings_of, found)
                                                          if settings is not None), default=0.0), 2)}


def one_picture(work: Work, obj: bpy.types.Object, mesh: bpy.types.Mesh, size: int | None) -> str:
    """A picture with all of a thing's colours, of its materials, pictures and vertices: its name. It is the one that it has,
    or a new one, for which the thing is laid out anew where it must be."""
    if len(mesh.polygons) > _MOST:
        raise ValueError(f"on: {obj.name!r} has {len(mesh.polygons):,} faces in several colours, too many to lay out in a picture: "
                         "'surface' REDUCE it first")
    if size is None and not any(paints_of(slot.material).image is not None for slot in obj.material_slots):
        size = picture_size(work, obj)
    looks = [paints_of(slot.material) for slot in obj.material_slots] or [Paints()]
    if all(look.attribute is None for look in looks) and len({(look.image, look.uv_map, tuple(look.colour)) for look in looks}) == 1:
        if looks[0].image is not None and len(mesh.uv_layers):
            return looks[0].image.name
        if looks[0].image is None:  # one plain colour: nothing to carry over
            if not len(mesh.uv_layers) or mesh.get(LAID_OUT) != len(mesh.polygons):
                _ = lay_out(obj, size or picture_size(work, obj))
                mesh = cast(bpy.types.Mesh, obj.data)
                mesh[LAID_OUT] = len(mesh.polygons)
            return new_image(work, obj, size or picture_size(work, obj), looks[0].colour).name
    before, told = cast(bpy.types.Mesh, mesh.copy()), len(work.notes)
    try:
        carried(work, obj, before, size)
    finally:
        bpy.data.meshes.remove(before)
        del work.notes[told:]  # of materials that the toon look takes the place of
    image = paints_of(obj.material_slots[0].material).image
    assert image is not None
    return image.name


def _middle(obj: bpy.types.Object) -> Any:
    corners = np.array([corner[:] for corner in obj.bound_box])
    matrix = np.array(cast(Any, obj.matrix_world))
    return (corners.mean(axis=0) @ matrix[:3, :3].T + matrix[:3, 3])[None]


def look_again(obj: bpy.types.Object, before: ToonSettings | None) -> Callable[[], None]:
    """What puts an object's toon look back to how it was."""
    from .. import toon as _toon

    def back() -> None:
        if before is None:
            _toon.remove(obj)
        else:
            _ = _toon.setup(obj, before)

    return back

