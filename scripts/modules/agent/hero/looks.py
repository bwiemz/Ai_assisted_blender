# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false

"""
How a drawn character is coloured: what its skin, hair, clothes and eyes look like in the light, in shadow and at their edge.

``agent.toon`` shades one surface from numbers it is given. Here they come from the surface's colour and from what it is
(:data:`ROLES`), as they are picked by hand for cel shading:

- the shadow is not the colour made darker. Skin's is redder and richer, hair's and cloth's lean to blue, and white cloth
  has a pale blue one;
- the outline is the surface's own colour, very dark, not black: brown round skin, the hair's own round hair;
- skin has the softest edge between light and shadow, hair a sharp one, metal a wide shine;
- hair has a ring of light round the head, and is shaded as one round shape, not lock by lock;
- the fringe throws its shadow on the forehead.

:func:`look` gives the numbers for one surface, :func:`hair` and :func:`fringe_shadow` do one head of hair, and
:func:`shade` does a whole character.
"""

from __future__ import annotations

__all__ = ("ROLES", "fringe_shadow", "hair", "look", "shade")

from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .. import hair as hair_tools
from .._images import data_image, keep
from .._numbers import number, shown
from .._outline import outline_off
from .._result import returns
from ..eyes import of as eyes_of
from ..hairstyle import WIDTH
from ..image import (  # the colour transfer curves
    _from_srgb,  # pyright: ignore[reportPrivateUsage]
    _to_srgb,  # pyright: ignore[reportPrivateUsage]
)
from ..normals import (
    _corner_normals,  # pyright: ignore[reportPrivateUsage]
    _corner_verts,  # pyright: ignore[reportPrivateUsage]
    _positions,  # pyright: ignore[reportPrivateUsage]
    _set_custom_normals,  # pyright: ignore[reportPrivateUsage]
    _slerp,  # pyright: ignore[reportPrivateUsage]
)
from ..style import (  # sRGB to CIELAB and back
    _lab,  # pyright: ignore[reportPrivateUsage]
    _srgb,  # pyright: ignore[reportPrivateUsage]
)
from ..toon import HAIR_ATTRIBUTE, settings_of
from ..toon import setup as _toon_setup
from .base import (
    _landmarks_of,  # pyright: ignore[reportPrivateUsage]  (the one landmark reader)
)
from .fit import (
    _at_rest,  # pyright: ignore[reportPrivateUsage]  (the pose a character was built in)
)
from .fit import (
    _positions as _shown,  # pyright: ignore[reportPrivateUsage]
)

Floats = npt.NDArray[np.float64]


@dataclass(frozen=True)
class _Role:
    """
    How a kind of surface is shaded. Colours change in CIELAB: lightness is multiplied, the hue's two axes are multiplied
    and then moved (up ``a`` is redder, down ``b`` is bluer).
    """

    shadow: tuple[float, float, float, float]  #: lightness ×, colourfulness ×, then + a, + b
    line: tuple[float, float, float, float]  #: the outline's, likewise
    softness: float
    rim: float
    specular: float
    width: float  #: the outline's, in metres on a person 1.65 m tall


_ROLES = {
    "SKIN": _Role((0.83, 1.20, 7.0, 1.0), (0.34, 0.90, 9.0, 3.0), 0.030, 0.06, 0.05, 0.0007),
    "HAIR": _Role((0.66, 1.05, 3.0, -7.0), (0.36, 0.80, 2.0, -3.0), 0.012, 0.22, 0.06, 0.0008),
    "CLOTH": _Role((0.74, 1.08, 2.0, -9.0), (0.34, 0.80, 2.0, -5.0), 0.018, 0.10, 0.05, 0.0009),
    "METAL": _Role((0.50, 1.10, 1.0, -8.0), (0.28, 0.80, 0.0, -4.0), 0.060, 0.45, 0.16, 0.0008),
    "EYES": _Role((0.88, 1.00, 1.0, -5.0), (0.20, 1.00, 0.0, 0.0), 0.030, 0.0, 0.05, 0.0),
}
#: What a surface can be.
ROLES: tuple[str, ...] = tuple(_ROLES)
_DARKEST = 24.0  # no outline is lighter than this (CIELAB's lightness, 0 to 100)
_TALL = 1.65
_RING = (0.27, 0.052)  # the ring of light: how far under the crown and how thick, in heads
_RING_TILT = 0.16  # its front hangs lower than its back
_RING_SIZE = 1024
_SHADOW_SIZE = 768
_SHADOW_LIGHT = (0.12, -1.0, 0.62)  # where the fringe's shadow falls from
_LINE = "OutlineNormal"  # ``agent.toon``'s usual ``outline_attribute``: its alpha scales the outline
_FULL_LINE = 0.05  # locks this wide or wider (in heads) have the whole outline, finer ones a finer one
_LEAST_LINE = 0.2
_ROUND = 0.65  # how much of a lock's own shading gives way to the hair's as a whole


def _colour(value: object, arg: str) -> tuple[float, float, float]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) not in (3, 4):
        raise TypeError(f"{arg} must be a linear colour (r, g, b), not {shown(value)}")
    red, green, blue = (number(part, arg, low=0.0, high=1.0) for part in value[:3])
    return red, green, blue


def _turned(colour: Sequence[float], by: tuple[float, float, float, float]) -> Floats:
    """``colour`` (linear) with its lightness and hue changed by a role's numbers, still linear."""
    lab = np.asarray(_lab(_to_srgb(np.array(colour[:3], dtype=np.float32))), dtype=np.float64)
    changed = np.array([lab[0] * by[0], lab[1] * by[1] + by[2] * lab[0] / 100.0, lab[2] * by[1] + by[3] * lab[0] / 100.0])
    return np.asarray(_from_srgb(np.clip(_srgb(changed), 0.0, 1.0).astype(np.float32)), dtype=np.float64)


@returns("base_color", "shadow_tint", "outline_color", "outline_width", "shadow_softness", "rim", "specular_size")
def look(role: str, color: Sequence[float], *, height: float = _TALL) -> dict[str, Any]:
    """
    The shading of a surface: ``agent.toon.setup(obj, **look("CLOTH", (0.1, 0.2, 0.5)))``.

    :param role: What it is, one of :data:`ROLES`.
    :param color: Its colour in the light, linear RGB.
    :param height: How tall the character is, in metres: outlines are as thick on a small one as they look on a big one.
    :return: ``base_color``, ``shadow_tint``, ``outline_color``, ``outline_width``, ``shadow_softness``, ``rim`` and
        ``specular_size``, as ``agent.toon.ToonSettings`` takes them.
    :raises TypeError: For a colour that is not three numbers, or a height that is not a number.
    :raises ValueError: For an unknown role, or a colour or height out of range.
    """
    own = _ROLES.get(role) if isinstance(cast(object, role), str) else None
    if own is None:
        raise ValueError(f"role must be one of {', '.join(ROLES)}, not {shown(role)}")
    base = _colour(color, "color")
    tall = number(height, "height", low=0.0, above=True)
    # A shadow multiplies the colour, so none of its parts can be brighter than the colour's own.
    tint = np.clip(_turned(base, own.shadow) / np.maximum(base, 1e-3), 0.0, 1.0)
    line = _turned(base, own.line)
    lightness = float(_lab(_to_srgb(line.astype(np.float32)))[0])
    if lightness > _DARKEST:
        line = _turned(line.tolist(), (_DARKEST / lightness, 1.0, 0.0, 0.0))
    return {
        "base_color": (*base, 1.0),
        "shadow_tint": (*tint.tolist(), 1.0),
        "outline_color": (*line.tolist(), 1.0),
        "outline_width": min(1.0, own.width * tall / _TALL),
        "shadow_softness": own.softness,
        "rim": own.rim,
        "specular_size": own.specular,
    }


def _flat_colour(obj: bpy.types.Object) -> tuple[float, float, float] | None:
    """The one colour ``obj`` has in its toon look, or its first material's; None for a painted one."""
    known = settings_of(obj)
    if known is not None:
        base = known.base_color
        return None if isinstance(base, str) else base[:3]
    materials = [m for m in cast(bpy.types.Mesh, obj.data).materials if m is not None]
    return cast(tuple[float, float, float], tuple(materials[0].diffuse_color)[:3]) if materials else (0.8, 0.8, 0.8)


def _recolour(obj: bpy.types.Object, role: str, colour: Sequence[float] | None, height: float, **extra: Any) -> None:
    """Give ``obj`` its role's look, keeping what else it is set up with (its maps, groups and images)."""
    own = colour if colour is not None else _flat_colour(obj)
    fields = look(role, (0.5, 0.5, 0.5) if own is None else own, height=height)
    if own is None:
        del fields["base_color"]  # painted: it keeps its picture
    _ = _toon_setup(obj, settings_of(obj), **fields, **extra)
    if own is not None:
        for material in cast(bpy.types.Mesh, obj.data).materials:
            if material is not None and material.name.startswith("AgentToon"):  # what a Solid view shows
                material.diffuse_color = (*own, 1.0)


def _rounded(hair: bpy.types.Object, centre: Floats, below: float) -> None:
    """
    Turn the hair's shading normals towards those of one round shape: a ball about ``centre``, and under it a post down to
    the height ``below``. Light then falls across the hair as a whole, with the locks still showing in it.
    """
    mesh = cast(bpy.types.Mesh, hair.data)
    mesh.normals_split_custom_set([(0.0, 0.0, 0.0)] * len(mesh.loops))  # (0, 0, 0) is the mesh's own: start from those
    world = np.array(hair.matrix_world, dtype=np.float64)
    points = _positions(mesh)[_corner_verts(mesh)] @ world[:3, :3].T + world[:3, 3]
    middle = np.tile(centre, (len(points), 1))
    middle[:, 2] = np.clip(points[:, 2], below, centre[2])
    away = (points - middle) @ world[:3, :3]
    away /= np.maximum(np.linalg.norm(away, axis=1), 1e-9)[:, None]
    _set_custom_normals(mesh, _slerp(_corner_normals(mesh), away, np.full(len(away), _ROUND)))


def _line_weight(hair: bpy.types.Object, tall: float) -> str | None:
    """The outline thinner towards a lock's tip and round a wisp, where a full one would be all there is to see."""
    mesh = cast(bpy.types.Mesh, hair.data)
    if WIDTH not in mesh.attributes:
        return None
    wide = np.empty(len(mesh.vertices), dtype=np.float32)
    cast(bpy.types.FloatAttribute, mesh.attributes[WIDTH]).data.foreach_get("value", wide)
    found = mesh.color_attributes.get(_LINE)
    if found is not None:
        mesh.color_attributes.remove(found)
    rgba = np.tile(np.array((0.5, 0.5, 1.0, 1.0), dtype=np.float32), (len(mesh.loops), 1))
    rgba[:, 3] = np.clip(wide / (_FULL_LINE * tall), _LEAST_LINE, 1.0)[_corner_verts(mesh)]
    made = mesh.color_attributes.new(_LINE, 'FLOAT_COLOR', 'CORNER')
    cast(bpy.types.FloatColorAttribute, made).data.foreach_set("color", rgba.ravel())
    return _LINE


def _lit_ring(hair: bpy.types.Object, crown: Floats, chin: Floats, centre: Floats, shine: float) -> dict[str, Any]:
    """The ring of light round the hair: its map, its picture, and the settings that show it."""
    own = _flat_colour(hair) or (0.5, 0.5, 0.5)
    glow = shine * (0.22 + 0.45 * float(np.dot(own, (0.2126, 0.7152, 0.0722))))  # as much light would look grey on dark hair
    tall = float(crown[2] - chin[2])
    up = np.array((0.0, -_RING_TILT, 1.0)) / np.hypot(_RING_TILT, 1.0)
    uv = hair_tools.highlight_uvs(hair, center=centre.tolist(), up=up.tolist())
    world = np.array(hair.matrix_world, dtype=np.float64)
    heights = (_positions(cast(bpy.types.Mesh, hair.data)) @ world[:3, :3].T + world[:3, 3]) @ up
    low, span = float(heights.min()), float(np.ptp(heights))
    at = (float((centre + (0.0, 0.0, crown[2] - centre[2] - _RING[0] * tall)) @ up) - low) / span
    half = 0.5 * _RING[1] * tall / span
    band = (min(max(at - half, 0.0), 0.98), min(max(at + half, 0.02), 1.0))
    pixels = hair_tools.highlight_texture(_RING_SIZE, band=band, softness=0.2, breakup=0.9)
    pixels[..., :3] *= glow
    image = data_image(f"{hair.name}_Ring", _RING_SIZE, _RING_SIZE)
    cast(Any, image.pixels).foreach_set(pixels.ravel())
    _ = keep(image)
    return {"highlight": image.name, "highlight_uv": uv}


def _fringe_shadow(body: bpy.types.Object, hair: list[bpy.types.Object]) -> str | None:
    """The hair's shadow on the face, in the map its face shading uses; None without such a map."""
    known = settings_of(body)
    if known is None or known.face_group is None or known.uv_map is None or not hair:
        return None
    name = f"{body.name}_HairShadow"
    masks: list[npt.NDArray[np.float32]] = []
    for k, obj in enumerate(hair):
        image = hair_tools.shadow_mask(body, obj, size=_SHADOW_SIZE, light=_SHADOW_LIGHT, uv_map=known.uv_map,
                                       image_name=name if k == len(hair) - 1 else f"{name}_{k}")
        pixels = np.empty(4 * _SHADOW_SIZE * _SHADOW_SIZE, dtype=np.float32)
        cast(Any, image.pixels).foreach_get(pixels)
        masks.append(pixels)
        if k < len(hair) - 1:
            bpy.data.images.remove(image)
    if len(masks) > 1:
        image = bpy.data.images[name]
        cast(Any, image.pixels).foreach_set(np.minimum.reduce(masks))
        _ = keep(image)
    return name


def _measured(body: bpy.types.Object, cleanup: ExitStack) -> tuple[Floats, Floats, float]:
    """The crown, the chin and the height of ``body``, in world space; it stands at rest until ``cleanup`` closes."""
    marks = _landmarks_of(body, ("crown", "chin"), "body")
    _ = outline_off(body, cleanup)
    _at_rest(body, cleanup)
    co = _shown(body)
    return co[marks["crown"]], co[marks["chin"]], float(np.ptp(co[:, 2]))


def _hair_on(body: bpy.types.Object) -> list[bpy.types.Object]:
    """The hair a character has on: the meshes with strands on its skeleton (or, without one, on the body)."""
    holder = body.parent if body.parent is not None else body
    return [obj for obj in holder.children if obj.users_scene and isinstance(obj.data, bpy.types.Mesh)
            and len(obj.data.polygons) and HAIR_ATTRIBUTE in obj.data.attributes]


def hair(hair_obj: bpy.types.Object, body: bpy.types.Object, *, color: Sequence[float] | None = None,
         shine: float = 0.5) -> None:
    """
    Shade one hair mesh: as :func:`look` says for hair, its light and shadow falling across it as a whole, a ring of light
    round the head, and its outline thinning out towards the locks' tips (for hair of ``agent.hairstyle``).

    :param hair_obj: Hair with strands (``hair_strand``), as ``agent.hairstyle.build`` and ``agent.hair.strands`` make it.
    :param body: The character's body, with ``agent_landmarks``.
    :param color: The hair's colour, linear RGB; None keeps the one it has.
    :param shine: How bright the ring of light is, 0 (none) to 1.
    :raises TypeError: For an object that is not a mesh, or a value of the wrong type.
    :raises ValueError: For hair without strands, a body without landmarks, or a value out of range.
    """
    if not isinstance(cast(object, hair_obj), bpy.types.Object) or not isinstance(hair_obj.data, bpy.types.Mesh):
        raise TypeError(f"hair_obj must be a mesh object, not {shown(hair_obj)}")
    if HAIR_ATTRIBUTE not in hair_obj.data.attributes or not len(hair_obj.data.polygons):
        raise ValueError(f"hair_obj: {hair_obj.name!r} has no strands (face attribute {HAIR_ATTRIBUTE!r}); make it with "
                         "agent.hairstyle.build")
    colour = None if color is None else _colour(color, "color")
    bright = number(shine, "shine", low=0.0, high=1.0)
    with ExitStack() as cleanup:
        crown, chin, tall = _measured(body, cleanup)
        _ = outline_off(hair_obj, cleanup)
        head = float(crown[2] - chin[2])
        centre = 0.5 * (crown + chin) + (0.0, 0.0, 0.12 * head)
        _rounded(hair_obj, centre, float(chin[2]) - 0.5 * tall)
        _recolour(hair_obj, "HAIR", colour, tall, outline_attribute=_line_weight(hair_obj, head))
        ring = _lit_ring(hair_obj, crown, chin, centre, bright) if bright > 0.0 else {"highlight": None}
        _ = _toon_setup(hair_obj, settings_of(hair_obj), **ring)


def fringe_shadow(body: bpy.types.Object, on: bool = True) -> str | None:
    """
    Throw the shadow of the hair a character has on (all of it) on its face, or, with ``on`` False or no hair, take the
    shadow away. It falls from above in front, and does not follow the light. Call it again after the hair has changed.

    :return: The shadow's image; None when there is none, as on a body without face shading (``hero.base_character``'s).
    :raises TypeError: For a ``body`` that is not a mesh, or an ``on`` that is not true or false.
    :raises ValueError: For a body without landmarks.
    """
    if not isinstance(cast(object, on), bool):
        raise TypeError(f"on must be true or false, not {shown(on)}")
    with ExitStack() as cleanup:
        _ = _measured(body, cleanup)
        locks = _hair_on(body) if on else []
        for obj in locks:
            _ = outline_off(obj, cleanup)
        image = _fringe_shadow(body, locks)
    known = settings_of(body)
    if known is not None and known.hair_shadow != image:
        _ = _toon_setup(body, known, hair_shadow=image)
    return image


@returns("skin", "hair", "cloth", "eyes", "hair_shadow")
def shade(body: bpy.types.Object, *, skin: Sequence[float] | None = None, hair_color: Sequence[float] | None = None,
          shine: float = 0.5, shadow: bool = True) -> dict[str, Any]:
    """
    Shade a character, each of its meshes by what it is: the body as skin, what has strands as :func:`hair`, its eyes as
    eyes, and all else on its skeleton as cloth. What a mesh is painted with stays; only how light falls on it changes.

    :param body: The character's body: a mesh with ``agent_landmarks``, as ``hero.base_character`` makes it.
    :param skin: The skin's colour, linear RGB; None keeps the one it has.
    :param hair_color: The hair's; None keeps it.
    :param shine: How bright the ring of light round the hair is, 0 (none) to 1.
    :param shadow: Whether the hair throws a shadow on the face (:func:`fringe_shadow`).
    :return: The names of the objects shaded as ``skin``, ``hair``, ``cloth`` and ``eyes``, and ``hair_shadow``, the
        shadow's image or None.
    :raises TypeError: For a ``body`` that is not a mesh, or a value of the wrong type.
    :raises ValueError: For a body without landmarks, or a value out of range.
    """
    own = None if skin is None else _colour(skin, "skin")
    locks_colour = None if hair_color is None else _colour(hair_color, "hair_color")
    bright = number(shine, "shine", low=0.0, high=1.0)
    with ExitStack() as cleanup:
        _crown, _chin, tall = _measured(body, cleanup)
    eyes = eyes_of(body)
    locks = _hair_on(body)
    cloth = [obj for obj in (body.parent.children if body.parent is not None else body.children)
             if obj != body and obj not in eyes and obj not in locks and obj.users_scene
             and isinstance(obj.data, bpy.types.Mesh) and len(obj.data.polygons)]
    _recolour(body, "SKIN", own, tall)
    for obj in locks:
        hair(obj, body, color=locks_colour, shine=bright)
    for obj in cloth:
        _recolour(obj, "CLOTH", None, tall)
    for obj in eyes:
        _recolour(obj, "EYES", None, tall)
    return {"skin": body.name, "hair": [obj.name for obj in locks], "cloth": [obj.name for obj in cloth],
            "eyes": [obj.name for obj in eyes], "hair_shadow": fringe_shadow(body, shadow)}
