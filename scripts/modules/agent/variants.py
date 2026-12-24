# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The bpy stubs type foreach_get / foreach_set and temp_override with numpy arrays of unknown dtype,
# so every bulk read or write would be reported; the values passed are typed here.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Character variants on one shared skeleton, for crowds: outfit parts by slot (``outfit_set``),
recoloured materials (``palette_variants``), body morph shape keys (``body_morphs``), and
combinations of parts as collections, joined into one skinned mesh if asked (``generate``); for
the crowd's far ranks, LOD chains that keep the shape keys (``crowd_lods``) and vertex animation
textures holding every clip one after another (``vat_crowd``).

Every part of an outfit is a mesh skinned to the same armature (an Armature modifier on it, and
no vertex group but the armature's bones), so any combination plays the same animations.
"""

from __future__ import annotations

import colorsys
import json
import math
import shutil
import tempfile
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector

from . import _weights
from ._numbers import number, shown, whole
from ._result import returns
from ._staged import missing_folders as _missing_folders
from ._staged import move_in as _move_in
from .checkpoint import RolledBack, transaction
from .export import lod_record, make_lods
from .image import read as read_image
from .mocap import _pose
from .parts import GROUP_PREFIX
from .parts import join as join_parts
from .rig import markers_from_mesh
from .style import _TO_XYZ, _WHITE, Guide  # pyright: ignore[reportPrivateUsage] (the package's colour science)
from .style import _lab as _style_lab  # pyright: ignore[reportPrivateUsage]
from .style import _srgb as _style_srgb  # pyright: ignore[reportPrivateUsage]
from .vfx import export_vat

__all__ = ("BODY_SHAPES", "REGIONS", "SLOTS", "body_morphs", "crowd_lods", "generate", "outfit_set", "palette_variants",
           "vat_crowd")

#: The outfit slots, in the order variants list them.
SLOTS: tuple[str, ...] = ("body", "hair", "top", "bottom", "shoes", "accessory")
#: ``body_morphs``' shapes.
BODY_SHAPES: tuple[str, ...] = ("height", "weight", "muscle", "shoulders", "hips")
#: ``palette_variants``' regions: whole materials, or a ``bake_groups`` ID map's materials.
REGIONS: tuple[str, ...] = ("MATERIAL", "ID")

_FORMAT = "AGENT_OUTFITS"
_RECORD = "agent_variant"
_MOST_INFLUENCES = 8  # bone influences a vertex keeps in a joined variant (engines' usual limit)
_MOST_VARIANTS = 1000
_MOST_PALETTES = 64
_MOST_TEXELS = 16_777_216  # an image recoloured: 4096 x 4096
_ID_DISTANCE = 0.2  # an ID map texel farther than this (RGB) from every ID's colour is in no region

_CHUNK = 1 << 16  # colours recoloured at a time

F64 = npt.NDArray[np.float64]
#: A picture's values: float32 as an 8-bit image is read, float64 where they were converted.
Texels = npt.NDArray[np.float32] | npt.NDArray[np.float64]
Distinct = tuple[F64, npt.NDArray[np.int32]]


# ---------------------------------------------------------------------------------------------
# Outfits


def _armature(value: object, arg: str) -> bpy.types.Object:
    if not isinstance(value, bpy.types.Object) or value.type != 'ARMATURE':
        raise TypeError(f"{arg} must be an armature object, not {shown(value)}")
    return value


def _check_part(obj: object, rig: bpy.types.Object, bones: set[str], where: str) -> bpy.types.Object:
    """``obj`` as a part: a mesh skinned to ``rig`` whose vertex groups are all ``rig``'s bones (or
    ``agent.parts``' ``part:<name>`` groups, which deform nothing)."""
    if not isinstance(obj, bpy.types.Object) or obj.type != 'MESH':
        raise TypeError(f"{where} must be a mesh object, not {shown(obj)}")
    if not any(isinstance(m, bpy.types.ArmatureModifier) and m.object == rig for m in obj.modifiers):
        raise ValueError(f"{where}: {obj.name!r} is not skinned to {rig.name!r} (it needs an Armature modifier on it)")
    foreign = sorted(g.name for g in obj.vertex_groups if g.name not in bones and not g.name.startswith(GROUP_PREFIX))
    if foreign:
        raise ValueError(f"{where}: {obj.name!r} has vertex groups that are not bones of {rig.name!r}: "
                         f"{', '.join(foreign)}")
    return obj


def _bones(rig: bpy.types.Object) -> set[str]:
    armature = rig.data
    assert isinstance(armature, bpy.types.Armature)
    return {b.name for b in armature.bones}


@returns("format", "armature", "slots", "combinations")
def outfit_set(armature: bpy.types.Object, parts: Mapping[str, Sequence[bpy.types.Object]]) -> dict[str, Any]:
    """
    An outfit set: parts for each slot (``SLOTS``: ``body``, ``hair``, ``top``, ``bottom``,
    ``shoes``, ``accessory``), every one a mesh skinned to ``armature`` (an Armature modifier on
    it) whose vertex groups are all bones of ``armature``. A variant takes one part from each slot
    given (``generate``).

    :param parts: Slot name to its parts (a slot may be left out).
    :return: ``format`` (``AGENT_OUTFITS``), ``armature`` (its name), ``slots`` (slot to its
        parts' names, in ``SLOTS`` order) and ``combinations`` (how many variants differ).
    :raises TypeError: For an armature that is not one, parts not a dict, a slot's parts not a
        list, or a part that is not a mesh object (naming it).
    :raises ValueError: For no slots, an unknown or empty slot, a part listed twice, or a part not
        skinned to the armature or with vertex groups that are not its bones (naming the part
        and the groups).
    """
    rig = _armature(armature, "armature")
    given = cast(object, parts)
    if not isinstance(given, Mapping):
        raise TypeError(f"parts must map slots to lists of parts, not {shown(given)}")
    entries = cast(Mapping[object, object], given)
    if not entries:
        raise ValueError(f"parts must name a slot or more of {', '.join(SLOTS)}")
    bones = _bones(rig)
    slots: dict[str, list[str]] = {}
    for slot, items in entries.items():
        if slot not in SLOTS:
            raise ValueError(f"parts: unknown slot {shown(slot)} (slots: {', '.join(SLOTS)})")
        assert isinstance(slot, str)
        if isinstance(items, (str, bytes)) or not isinstance(items, Sequence):
            raise TypeError(f"parts[{slot!r}] must be a list of mesh objects, not {shown(items)}")
        listed = list(items)
        if not listed:
            raise ValueError(f"parts[{slot!r}] is empty: leave the slot out instead")
        names = [_check_part(obj, rig, bones, f"parts[{slot!r}][{k}]").name for k, obj in enumerate(listed)]
        twice = sorted({n for n in names if names.count(n) > 1})
        if twice:
            raise ValueError(f"parts[{slot!r}] lists {', '.join(map(repr, twice))} more than once")
        slots[slot] = names
    ordered = {slot: slots[slot] for slot in SLOTS if slot in slots}
    return {"format": _FORMAT, "armature": rig.name, "slots": ordered,
            "combinations": math.prod(len(names) for names in ordered.values())}


def _outfits(value: object) -> tuple[bpy.types.Object, dict[str, list[bpy.types.Object]]]:
    """``outfit_set``'s result, checked again against the file: the armature and each slot's parts."""
    if not isinstance(value, Mapping):
        raise TypeError(f"outfits must be outfit_set's result, not {shown(value)}")
    data = cast(Mapping[str, Any], value)
    rig = bpy.data.objects.get(str(data.get("armature")))
    slots = data.get("slots")
    if data.get("format") != _FORMAT or rig is None or rig.type != 'ARMATURE' or not isinstance(slots, Mapping) \
            or not slots:
        raise ValueError("outfits must be agent.variants.outfit_set's result (format AGENT_OUTFITS, an armature "
                         "of this file and its slots)")
    parts: dict[str, list[bpy.types.Object]] = {}
    for slot, names in cast(Mapping[object, object], slots).items():
        if isinstance(names, (str, bytes)) or not isinstance(names, Sequence):
            raise TypeError(f"outfits' slots[{shown(slot)}] must be a list of part names, not {shown(names)}")
        found = [bpy.data.objects.get(n) if isinstance(n, str) else None for n in names]
        missing = [shown(n) for n, obj in zip(names, found, strict=True) if obj is None]
        if missing:
            raise ValueError(f"outfits' slots[{shown(slot)}]: no object {', '.join(missing)} in this file")
        parts[str(slot)] = [obj for obj in found if obj is not None]
    checked = outfit_set(rig, parts)  # the same checks as when it was made
    return rig, {slot: parts[slot] for slot in checked["slots"]}


def _picks(rng: np.random.Generator, sizes: Sequence[int], count: int) -> list[tuple[int, ...]]:
    """``count`` combinations (an index a slot), none twice until every one has come."""
    total = math.prod(sizes)
    seen: set[tuple[int, ...]] = set()
    picks: list[tuple[int, ...]] = []
    while len(picks) < count:
        if len(seen) == total:
            seen.clear()  # every combination has come: another round
        choice = tuple(int(rng.integers(size)) for size in sizes)
        if choice not in seen:
            seen.add(choice)
            picks.append(choice)
    return picks


def _limit_influences(obj: bpy.types.Object, most: int) -> None:
    """Each vertex's ``most`` heaviest bone groups, their weights summing to 1 (``agent.parts``'
    groups, no bone's, are left alone)."""
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    groups = [g for g in obj.vertex_groups if not g.name.startswith(GROUP_PREFIX)]
    weights = _weights.matrix(mesh, {g.index: k for k, g in enumerate(groups)}, len(groups))
    np.put_along_axis(weights, np.argsort(-weights, axis=1, kind="stable")[:, most:], 0.0, axis=1)
    total = weights.sum(axis=1, keepdims=True)
    _weights.assign(obj, groups, np.divide(weights, total, out=np.zeros_like(weights), where=total > 0.0))


def _joined(copies: list[bpy.types.Object], name: str) -> bpy.types.Object:
    """``copies`` (in the scene) joined into the first: shape keys by name (each with the value and
    slider range it had on the first part that has it), vertex groups by name."""
    first = copies[0]
    held: dict[str, tuple[float, float, float]] = {}
    for obj in copies:
        own_keys = cast(bpy.types.Mesh, obj.data).shape_keys
        if own_keys is not None:
            for block in own_keys.key_blocks:
                if block != own_keys.reference_key:
                    _ = held.setdefault(block.name, (block.value, block.slider_min, block.slider_max))
    for obj in copies:
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        obj.data = mesh.copy()  # the join changes the first's mesh: never the parts' own
        own = obj.data
        assert isinstance(own, bpy.types.Mesh)
        for index, slot in enumerate(obj.material_slots):
            if slot.link == 'OBJECT':  # a recoloured material: onto the mesh, which the join carries
                own.materials[index] = slot.material
                slot.link = 'DATA'
    keys = [n for obj in copies for n in _key_names(obj)]
    if keys:
        if not _key_names(first) and cast(bpy.types.Mesh, first.data).shape_keys is None:
            _ = first.shape_key_add(name="Basis", from_mix=False)
        for key in dict.fromkeys(keys):
            if key not in _key_names(first):
                _ = first.shape_key_add(name=key, from_mix=False)  # the others' keys survive the join
    if len(copies) > 1:
        _ = join_parts(copies, name=name)  # Blender's join, keeping each part's agent.parts apart
    joined_keys = cast(bpy.types.Mesh, first.data).shape_keys
    if joined_keys is not None:  # the join takes the first part's values: each key gets its own back
        for key, (value, low, high) in held.items():
            block = joined_keys.key_blocks.get(key)
            if block is None:
                continue
            if low < block.slider_max:  # in an order the range always allows
                block.slider_min, block.slider_max = low, high
            else:
                block.slider_max, block.slider_min = high, low
            block.value = value
    first.name = name
    _limit_influences(first, _MOST_INFLUENCES)
    return first


def _key_names(obj: bpy.types.Object) -> list[str]:
    """Shape key names but the reference key's."""
    mesh = obj.data
    keys = mesh.shape_keys if isinstance(mesh, bpy.types.Mesh) else None
    return [] if keys is None else [k.name for k in keys.key_blocks if k != keys.reference_key]


_GOLDEN_ANGLE = 137.50776405003785  # degrees: each variant's hue turn is this far from the one before


class _GuideColours:
    """
    ``generate``'s recolouring inside a guide: variant ``index`` turns every part's base colours
    about the L* axis by one angle (golden-angle steps from a seeded start, so neighbouring variants
    differ), each then taken to the guide's nearest colour in a* and b* (``palette_variants``'
    way); a material recoloured to a colour once is shared by every variant that comes to it.
    """

    def __init__(self, guide: Guide, seed: int) -> None:
        self.allowed: F64 = _lab(np.array(guide.palette))
        self.start: float = float(np.random.default_rng([seed, 1]).uniform(0.0, 360.0))
        self.bases: dict[str, tuple[_Base, Texels, F64] | None] = {}  # source name: base, texels, mean Lab
        self.made: dict[tuple[str, tuple[float, ...]], bpy.types.Material] = {}

    def material(self, source: bpy.types.Material, index: int) -> bpy.types.Material | None:
        """``source`` recoloured for variant ``index`` (None when it has no base colour to change)."""
        if source.name not in self.bases:
            base = _Base(source)
            pixels = base.texels() if base.usable else None
            self.bases[source.name] = None if pixels is None else (base, pixels, _mean_texel(pixels))
        entry = self.bases[source.name]
        if entry is None:
            return None
        base, pixels, mean = entry
        target = _turned({source.name: mean}, self.start + index * _GOLDEN_ANGLE, self.allowed)[source.name]
        key = (source.name, tuple(round(float(c), 3) for c in target))
        if key not in self.made:
            count = sum(1 for name, _ in self.made if name == source.name)
            made = _apply(base, pixels, {source.name: target}, None, None, count)
            assert made is not None
            self.made[key] = made
        return self.made[key]


def _variant(index: int, rig: bpy.types.Object, parts: dict[str, bpy.types.Object], seed: int, join: bool,
             guide: Guide | None, colours: _GuideColours | None) -> bpy.types.Collection:
    collection = bpy.data.collections.new(f"{rig.name}_Variant")
    bpy.context.scene.collection.children.link(collection)
    copies: list[bpy.types.Object] = []
    for part in parts.values():
        copy = cast(bpy.types.Object, part.copy())  # shares the part's mesh
        collection.objects.link(copy)
        copies.append(copy)
        if colours is not None:
            for slot in copy.material_slots:
                source = slot.material
                made = colours.material(source, index) if source is not None else None
                if made is not None:
                    slot.link = 'OBJECT'
                    slot.material = made
    if join:
        _ = _joined(copies, collection.name)
    collection[_RECORD] = json.dumps({"index": index, "seed": seed, "armature": rig.name, "joined": join,
                                      "guide": guide.name if guide is not None else None,
                                      "parts": {slot: part.name for slot, part in parts.items()}})
    return collection


def generate(n: int, outfits: Mapping[str, Any], *, seed: int = 0, join: bool = False,
             guide: Guide | None = None) -> list[bpy.types.Collection]:
    """
    ``n`` variants of ``outfits`` (``outfit_set``'s result), each a collection holding one part of
    every slot (a copy, sharing the part's mesh, skinned to the same armature), none twice until
    every combination has come; the same ``seed`` makes the same variants. A collection's
    ``agent_variant`` property records its parts by slot (JSON).

    :param join: Join each variant's parts into one mesh (named after its collection) on the same
        armature: vertex groups and shape keys merged by name, each vertex keeping its 8 heaviest
        bone influences, normalised. The parts stay as they are.
    :param guide: Recolour each variant's parts inside the guide: all of a variant's base colours
        turned about the L* axis by one hue angle (golden-angle steps from a start ``seed``
        picks, so neighbouring variants differ), each then taken to the guide's nearest colour in
        a* and b*, as ``palette_variants`` recolours (L* kept per texel); the copies' material
        slots are linked to the object and hold them. A material recoloured to a colour once is
        shared by every variant that comes to the same colour.
    :return: The collections, in the scene.
    :raises TypeError: For n or seed not whole numbers, join not a bool or guide not a Guide.
    :raises ValueError: For n under 1 or over 1000, a negative seed, or outfits that are not
        ``outfit_set``'s result or whose parts no longer pass its checks. Nothing is made then.
    """
    count = whole(n, "n", low=1, high=_MOST_VARIANTS)
    chance = whole(seed, "seed", low=0)
    if not isinstance(cast(object, join), bool):
        raise TypeError(f"join must be True or False, not {shown(join)}")
    if guide is not None and not isinstance(cast(object, guide), Guide):
        raise TypeError(f"guide must be an agent.style.Guide, not {shown(guide)}")
    rig, slots = _outfits(outfits)
    names = list(slots)
    picks = _picks(np.random.default_rng(chance), [len(slots[s]) for s in names], count)
    made: list[bpy.types.Collection] = []
    try:
        with transaction():
            colours = _GuideColours(guide, chance) if guide is not None else None
            for index, choice in enumerate(picks):
                parts = {slot: slots[slot][i] for slot, i in zip(names, choice, strict=True)}
                made.append(_variant(index, rig, parts, chance, join, guide, colours))
    except RolledBack as rolled:
        raise rolled.original from None
    return made


# ---------------------------------------------------------------------------------------------
# Palettes


def _encode(linear: F64) -> F64:
    c = np.clip(linear, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1.0 / 2.4) - 0.055)


def _decode(encoded: F64) -> F64:
    c = np.clip(encoded, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _lab(srgb: npt.ArrayLike) -> F64:
    return _style_lab(srgb)


def _srgb(lab: F64) -> F64:
    return _style_srgb(lab)


def _in_gamut(lab: F64) -> npt.NDArray[np.bool_]:
    """Whether each Lab colour is inside sRGB (before ``style._srgb`` would clip it)."""
    fy = (lab[..., 0] + 16.0) / 116.0
    f = np.stack((fy + lab[..., 1] / 500.0, fy, fy - lab[..., 2] / 200.0), axis=-1)
    delta = 6.0 / 29.0
    t = np.where(f > delta, f ** 3, 3.0 * delta ** 2 * (f - 4.0 / 29.0))
    linear = (t * _WHITE) @ np.linalg.inv(_TO_XYZ).T
    return np.all((linear >= -1e-6) & (linear <= 1.0 + 1e-6), axis=-1)


def _fit(lab: F64) -> F64:
    """``lab`` with its chroma (a*, b*) scaled down, never its L*, as far as it takes to be inside sRGB."""
    inside = _in_gamut(lab)
    if inside.all():
        return lab
    low = np.zeros(len(lab))
    high = np.ones(len(lab))
    out = ~inside
    for _ in range(24):
        middle = (low + high) / 2.0
        trial = lab[out].copy()
        trial[:, 1:] *= middle[out][:, None]
        fits = _in_gamut(trial)
        low[out] = np.where(fits, middle[out], low[out])
        high[out] = np.where(fits, high[out], middle[out])
    fitted = lab.copy()
    fitted[out, 1:] *= low[out][:, None]
    return fitted


def _mean(lab: F64, alpha: F64) -> F64:
    """The mean of ``lab`` colours (n, 3), each weighted by its ``alpha``: a texel not drawn (an
    atlas's transparent padding) counts for nothing; a plain mean when none is drawn."""
    total = float(alpha.sum())
    return lab.mean(axis=0) if total <= 0.0 else (lab * alpha[:, None]).sum(axis=0) / total


def _distinct(srgb: Texels) -> Distinct | None:
    """The different colours among ``srgb`` (n, 3) and which of them each is, when they are an 8-bit
    image's as they were read: a texture of millions of texels has a few thousand. None otherwise."""
    if srgb.dtype != np.float32:
        return None
    packed = np.zeros(len(srgb), dtype=np.uint32)
    for channel in range(3):
        level = np.rint(srgb[:, channel] * np.float32(255.0))
        if not np.array_equal(level * np.float32(1.0 / 255.0), srgb[:, channel]):
            return None
        packed |= level.astype(np.uint32) << np.uint32(8 * channel)
    there = np.zeros(1 << 24, dtype=bool)
    there[packed] = True
    colours = np.flatnonzero(there).astype(np.uint32)
    place = np.empty(1 << 24, dtype=np.int32)
    place[colours] = np.arange(len(colours), dtype=np.int32)
    levels = np.stack([(colours >> np.uint32(8 * channel)) & np.uint32(255) for channel in range(3)], axis=1)
    return (levels.astype(np.float32) * np.float32(1.0 / 255.0)).astype(np.float64), place[packed]


def _mean_of(srgb: Texels, alpha: Texels, found: Distinct | None) -> F64:
    """The mean Lab colour (``_mean``) of ``srgb`` colours (n, 3), ``found`` their ``_distinct``."""
    if found is None:
        return _mean(_lab(srgb), alpha.astype(np.float64))
    colours, which = found
    weights = np.bincount(which, alpha, minlength=len(colours))
    return _mean(_lab(colours), weights if weights.sum() > 0.0 else np.bincount(which, minlength=len(colours)).astype(np.float64))


def _mean_texel(pixels: Texels) -> F64:
    """The mean Lab colour of a picture (..., 4)."""
    flat = pixels.reshape(-1, 4)
    return _mean_of(flat[:, :3], flat[:, 3], _distinct(flat[:, :3]))


def _recolour(srgb: Texels, target: F64, alpha: Texels) -> npt.NDArray[np.float32]:
    """``srgb`` colours (n, 3) moved in a* and b* so their mean (weighted by ``alpha``, ``_mean``)
    is ``target``'s, keeping each one's L*."""
    found = _distinct(srgb)
    step = target[1:] - _mean_of(srgb, alpha, found)[1:]
    colours = srgb if found is None else found[0]
    out = np.empty((len(colours), 3), dtype=np.float32)
    for start in range(0, len(colours), _CHUNK):  # in pieces, as each colour takes some thirty numbers on its way
        lab = _lab(colours[start:start + _CHUNK])
        lab[:, 1:] += step
        out[start:start + _CHUNK] = _srgb(_fit(lab))
    return out if found is None else out[found[1]]


#: Byte images' colour spaces whose values are linear (Blender keeps a byte image's values as the
#: file has them; a float image's are scene-linear).
_LINEAR_BYTES = frozenset({"Linear Rec.709", "scene_linear", "Non-Color"})


def _linear(image: bpy.types.Image) -> bool:
    """Whether ``image``'s pixels hold linear values (a float image, or a byte image in a linear
    space), not sRGB-encoded ones; an error naming any other colour space."""
    if image.is_float:
        return True
    settings = image.colorspace_settings
    space = "sRGB" if settings is None else str(settings.name)
    if space == "sRGB":
        return False
    if space in _LINEAR_BYTES:
        return True
    raise ValueError(f"image {image.name!r} is in {space!r}: recolouring reads byte images in sRGB, Linear "
                     "Rec.709 or Non-Color")


class _Base:
    """A material's base colour: the ``Base Color`` input of its first node that has one, fed by
    an image texture (``image``) or holding a value."""

    material: bpy.types.Material
    node: bpy.types.Node | None
    image: bpy.types.Image | None
    value: tuple[float, float, float] | None

    def __init__(self, material: bpy.types.Material) -> None:
        self.material = material
        self.node = None
        self.image = None
        self.value = None
        tree = material.node_tree
        nodes = sorted((n for n in tree.nodes if n.inputs.get("Base Color") is not None), key=lambda n: n.name) \
            if tree is not None else []
        if not nodes:
            return
        self.node = nodes[0]
        socket = self.node.inputs["Base Color"]
        if socket.is_linked:
            source = _feeding(socket)
            if isinstance(source, bpy.types.ShaderNodeTexImage) and source.image is not None:
                self.image = source.image
        else:
            colour = cast(Any, socket).default_value
            self.value = (float(colour[0]), float(colour[1]), float(colour[2]))

    @property
    def usable(self) -> bool:
        return self.image is not None or self.value is not None

    def texels(self) -> Texels:
        """The base colour, sRGB-encoded, (rows, columns, 4): the image's (float32 as an 8-bit one has it, for
        ``_distinct``), or the value as one texel."""
        if self.value is not None:
            return np.array([[[*_encode(np.array(self.value)), 1.0]]])
        image = self.image
        assert image is not None
        width, height = _size(image)
        if width * height > _MOST_TEXELS:
            raise ValueError(f"{self.material.name!r}'s base colour image {image.name!r} is {width} x {height}: at "
                             f"most {_MOST_TEXELS} texels")
        try:
            linear = _linear(image)
            pixels = read_image(image, origin="BOTTOM")
        except ValueError as ex:
            raise ValueError(f"{self.material.name!r}'s base colour: {ex}") from None
        if linear:
            exact = pixels.astype(np.float64)
            exact[..., :3] = _encode(exact[..., :3])
            return exact
        return pixels


def _feeding(socket: bpy.types.NodeSocket) -> bpy.types.Node | None:
    """The node linked into ``socket`` (None when nothing is)."""
    links = socket.links
    return links[0].from_node if links else None


def _size(image: bpy.types.Image) -> tuple[int, int]:
    """``image``'s width and height (loading its pixels if they are not yet)."""
    size = np.zeros(2, dtype=np.int32)
    image.size.foreach_get(size)
    return int(size[0]), int(size[1])


def _materials(obj: bpy.types.Object) -> list[bpy.types.Material]:
    return list(dict.fromkeys(s.material for s in obj.material_slots if s.material is not None))


def _colour(value: object, where: str) -> F64:
    """An sRGB colour (3 numbers, 0-1) as Lab."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 3:
        raise ValueError(f"{where} must be an sRGB colour (3 numbers, 0-1), not {shown(value)}")
    return _lab(np.array([number(c, where, low=0.0, high=1.0) for c in value]))


def _id_regions(id_map: object) -> tuple[dict[str, int], F64]:
    """An ID map's material IDs by name, and its pixels (rows, columns, 3)."""
    image = bpy.data.images.get(id_map) if isinstance(id_map, str) else id_map
    if isinstance(id_map, str) and image is None:
        raise ValueError(f"id_map: no image {id_map!r} in this file")
    if not isinstance(image, bpy.types.Image):
        raise TypeError(f"id_map must be a bake_groups ID map (an image or its name), not {shown(id_map)}")
    record = image.get("agent_mesh_map")
    info: object = record.to_dict() if hasattr(record, "to_dict") else record
    ids = cast(Mapping[str, object], info).get("ids") if isinstance(info, Mapping) else None
    if not isinstance(ids, Mapping) or cast(Mapping[str, object], info).get("map") != "ID":
        raise ValueError(f"id_map: {image.name!r} is not a bake_groups ID map (its agent_mesh_map has no ids)")
    width, height = _size(image)
    if width * height > _MOST_TEXELS:
        raise ValueError(f"id_map: {image.name!r} is {width} x {height}: at most {_MOST_TEXELS} texels")
    try:
        pixels = read_image(image, origin="BOTTOM")
    except ValueError as ex:
        raise ValueError(f"id_map: {ex}") from None
    return ({str(k): int(v) for k, v in cast(Mapping[object, Any], ids).items()}, pixels[..., :3].astype(np.float64))


def _id_labels(ids: Mapping[str, int], pixels: F64, rows: int, columns: int) -> npt.NDArray[np.int64]:
    """Each texel's ID (-1 for none), the ID map read at a ``rows`` x ``columns`` image's texels."""
    picked = pixels[(np.arange(rows) * pixels.shape[0]) // rows][:, (np.arange(columns) * pixels.shape[1]) // columns]
    best = np.full((rows, columns), np.inf)
    labels = np.full((rows, columns), -1, dtype=np.int64)
    for region in sorted(set(ids.values())):  # one ID at a time: memory for one image, not one an ID
        colour = np.array(colorsys.hsv_to_rgb((region * 0.618034) % 1.0, 0.7, 0.95))
        distance = np.linalg.norm(picked - colour, axis=-1)
        closer = distance < best
        best[closer] = distance[closer]
        labels[closer] = region
    return np.where(best <= _ID_DISTANCE, labels, -1)


def _palettes(value: object, names: Sequence[str]) -> list[dict[str, F64]] | int:
    """Given palettes as Lab colours by region, or how many to generate."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"palettes must be a list of colours by region, or how many to make, not {shown(value)}")
    if isinstance(value, (int, np.integer)):
        return whole(value, "palettes", low=1, high=_MOST_PALETTES)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"palettes must be a list of colours by region, or how many to make, not {shown(value)}")
    listed = list(value)
    if not listed or len(listed) > _MOST_PALETTES:
        raise ValueError(f"palettes must hold 1 to {_MOST_PALETTES} palettes, not {len(listed)}")
    found: list[dict[str, F64]] = []
    for k, palette in enumerate(listed):
        if not isinstance(palette, Mapping):
            raise TypeError(f"palettes[{k}] must map regions to sRGB colours, not {shown(palette)}")
        entries = cast(Mapping[object, object], palette)
        unknown = [shown(key) for key in entries if key not in names]
        if unknown:
            raise ValueError(f"palettes[{k}]: no region {', '.join(unknown)} (regions: {', '.join(names) or 'none'})")
        found.append({str(key): _colour(colour, f"palettes[{k}][{key!r}]") for key, colour in entries.items()})
    return found


def _generated(count: int, means: Mapping[str, F64], guide: Guide | None, seed: int) -> list[dict[str, F64]]:
    """``count`` palettes: every region's mean colour turned about the L* axis by one angle (a hue
    rotation keeps the colours' relations), the angles spread round the circle; each colour then
    taken to the guide's nearest in a* and b* with one."""
    rng = np.random.default_rng(seed)
    allowed = _lab(np.array(guide.palette)) if guide is not None else None
    return [_turned(means, 360.0 * (k + 1) / (count + 1) + float(rng.uniform(-15.0, 15.0)), allowed)
            for k in range(count)]


def _turned(means: Mapping[str, F64], degrees: float, allowed: F64 | None) -> dict[str, F64]:
    """Each Lab colour turned ``degrees`` about the L* axis, then taken to the nearest of
    ``allowed`` (Lab) in a* and b* when given."""
    angle = math.radians(degrees)
    turn = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    palette: dict[str, F64] = {}
    for name, mean in means.items():
        colour = mean.copy()
        colour[1:] = turn @ mean[1:]
        if allowed is not None:
            colour[1:] = allowed[int(np.linalg.norm(allowed[:, 1:] - colour[1:], axis=1).argmin()), 1:]
        palette[name] = colour
    return palette


def _store(base: _Base, pixels: Texels, name: str) -> bpy.types.Image:
    """A new image like ``base``'s of sRGB-encoded ``pixels`` (which it may change), packed into the file."""
    image = base.image
    assert image is not None
    height, width = pixels.shape[:2]
    made = bpy.data.images.new(name, width, height, alpha=True, float_buffer=image.is_float)
    source, settings = image.colorspace_settings, made.colorspace_settings
    assert source is not None and settings is not None
    settings.name = source.name
    made.alpha_mode = image.alpha_mode
    if _linear(image):
        pixels[..., :3] = _decode(pixels[..., :3].astype(np.float64))
    made.pixels.foreach_set(cast(Sequence[float], cast(object, pixels.astype(np.float32, copy=False).ravel())))
    made.pack()
    return made


def _apply(base: _Base, pixels: Texels, palette: Mapping[str, F64], labels: npt.NDArray[np.int64] | None,
           ids: Mapping[str, int] | None, index: int) -> bpy.types.Material | None:
    """A copy of ``base``'s material, its base colour ``pixels`` (``_Base.texels``) recoloured by
    ``palette`` (None when it names none of it)."""
    flat = pixels[..., :3].reshape(-1, 3)
    alpha = pixels[..., 3].ravel()
    recoloured = pixels.copy()
    out = recoloured.reshape(-1, 4)
    changed = False
    if labels is None:
        target = palette.get(base.material.name)
        if target is not None:
            out[:, :3] = _recolour(flat, target, alpha)
            changed = True
    else:
        assert ids is not None
        for name, target in palette.items():
            chosen = labels.ravel() == ids[name]
            if chosen.any():
                out[chosen, :3] = _recolour(flat[chosen], target, alpha[chosen])
                changed = True
    if not changed:
        return None
    material = cast(bpy.types.Material, base.material.copy())
    material.name = f"{base.material.name}_V{index + 1}"
    tree = material.node_tree
    assert tree is not None and base.node is not None
    socket = tree.nodes[base.node.name].inputs["Base Color"]
    if base.value is not None:
        linear = _decode(out[0, :3].astype(np.float64))
        cast(Any, socket).default_value = (*map(float, linear), 1.0)
    else:
        assert base.image is not None
        texture = _feeding(socket)
        assert isinstance(texture, bpy.types.ShaderNodeTexImage)
        texture.image = _store(base, recoloured, f"{base.image.name}_V{index + 1}")
    material[_RECORD] = json.dumps({"of": base.material.name, "palette": index,
                                    "colors": {k: [round(float(c), 4) for c in _srgb(v)] for k, v in palette.items()}})
    return material


def palette_variants(obj: bpy.types.Object, palettes: Sequence[Mapping[str, Sequence[float]]] | int, *,
                     regions: str = "MATERIAL", guide: Guide | None = None, seed: int = 0,
                     id_map: bpy.types.Image | str | None = None) -> list[bpy.types.Material]:
    """
    Recoloured copies of ``obj``'s materials, one set a palette. A material's base colour is the
    ``Base Color`` input of its first node that has one (a Principled BSDF, ``agent.toon``'s
    group), an image texture feeding it (recoloured into a new image, packed) or its value.
    Recolouring works in CIE Lab: each texel keeps its L*, and the region's texels are moved in
    a* and b* together so their mean becomes the palette colour's (shading and detail kept); a
    colour that would leave sRGB loses chroma, never lightness.

    * ``regions="MATERIAL"``: a palette maps material names (of ``obj``'s slots) to sRGB colours
      (0-1); a material it names is copied and recoloured whole.
    * ``regions="ID"``: a palette maps the material names of a ``bake_groups`` ID map (``id_map``,
      its ``agent_mesh_map`` ``ids``) to colours; each of ``obj``'s materials with a base colour
      image is copied, and recoloured where the ID map shows a region the palette names.
    * ``palettes`` as a number: that many palettes are made, every region's mean colour turned
      about the L* axis by one angle each (hue rotations keep the colours' relations), the
      angles spread round the circle (``seed``); with a ``guide``, each colour is then taken to
      the nearest of the guide's palette in a* and b*.

    The copies are named ``<material>_V<palette number>`` and record ``agent_variant`` (JSON: the
    material it was made from, the palette's index and its colours). Nothing is assigned.

    :param id_map: The ID map, for ``regions="ID"`` (an image or its name).
    :return: The new materials, palette by palette, each in the order of ``obj``'s slots.
    :raises TypeError: For ``obj`` not a mesh object, palettes neither a list nor a number, a
        palette not a dict, or a guide not an ``agent.style.Guide``.
    :raises ValueError: For an unknown regions, no palettes or more than 64, a region a palette
        names that ``obj`` (or the ID map) lacks, a colour that is not 3 numbers from 0 to 1, a
        negative seed, ``regions="ID"`` without an ID map, or a base colour image with no
        pixels, or a byte image in a colour space but sRGB, Linear Rec.709 or Non-Color.
        Nothing is made then.
    """
    if not isinstance(obj, bpy.types.Object) or obj.type != 'MESH':  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise TypeError(f"obj must be a mesh object, not {shown(obj)}")
    if regions not in REGIONS:
        raise ValueError(f"regions must be one of {', '.join(REGIONS)}, not {shown(regions)}")
    chance = whole(seed, "seed", low=0)
    if guide is not None and not isinstance(cast(object, guide), Guide):
        raise TypeError(f"guide must be an agent.style.Guide, not {shown(guide)}")
    bases = [b for b in (_Base(m) for m in _materials(obj)) if b.usable]
    ids: dict[str, int] | None = None
    id_pixels: F64 | None = None
    if regions == "ID":
        if id_map is None:
            raise ValueError("regions='ID' needs id_map: the bake_groups ID map whose regions the palettes name")
        ids, id_pixels = _id_regions(id_map)
        bases = [b for b in bases if b.image is not None]
        names = sorted(name for name in ids if name)
    else:
        names = [b.material.name for b in bases]
    checked = _palettes(palettes, names)
    if ids is None and not isinstance(checked, int):  # only the materials a palette names are read
        named = {name for palette in checked for name in palette}
        bases = [b for b in bases if b.material.name in named]
    texels = {b.material.name: b.texels() for b in bases}
    labels: dict[str, npt.NDArray[np.int64]] = {}
    if ids is not None and id_pixels is not None:
        labels = {name: _id_labels(ids, id_pixels, *pixels.shape[:2]) for name, pixels in texels.items()}
    if isinstance(checked, int):
        means: dict[str, F64] = {}
        if ids is None:
            means = {name: _mean_texel(pixels) for name, pixels in texels.items()}
        else:
            for name in names:
                chosen = [pixels[labels[m] == ids[name]] for m, pixels in texels.items()]
                found = np.concatenate([c.reshape(-1, 4) for c in chosen]) if chosen else np.zeros((0, 4))
                if len(found):
                    means[name] = _mean_texel(cast(Texels, found))
        checked = _generated(checked, means, guide, chance)
    made: list[bpy.types.Material] = []
    try:
        with transaction():
            for index, palette in enumerate(checked):
                for base in bases:
                    material = _apply(base, texels[base.material.name], palette, labels.get(base.material.name), ids,
                                      index)
                    if material is not None:
                        made.append(material)
    except RolledBack as rolled:
        raise rolled.original from None
    return made


# ---------------------------------------------------------------------------------------------
# Body morphs

#: Each shape's amount at 1.0: a share of the body's height (shoulders, hips: a sideways move),
#: of its girth (weight, muscle: a push out from the bones), or of its height below the neck.
_AMOUNTS = {"height": 0.08, "weight": 0.18, "muscle": 0.15, "shoulders": 0.03, "hips": 0.025}
#: How much each part of the body takes of the girth shapes.
_GIRTH = {
    "weight": {"spine_low": 1.0, "spine_high": 0.8, "head": 0.0, "clavicle": 0.6, "upper_arm": 0.7, "forearm": 0.5,
               "hand": 0.1, "thigh": 0.9, "shin": 0.5, "foot": 0.0},
    "muscle": {"spine_low": 0.2, "spine_high": 0.5, "head": 0.0, "clavicle": 0.6, "upper_arm": 1.0, "forearm": 0.7,
               "hand": 0.0, "thigh": 0.8, "shin": 0.6, "foot": 0.0},
}
_BLEND = 0.02  # blending width between parts, a share of the body's height


def _symmetric(markers: Mapping[str, Vector], left: Vector, ahead: Vector, up: Vector, middle: float,
               ) -> tuple[Vector, dict[str, F64]]:
    """The markers in the body's frame (x: its left, y: ahead, z: up; origin on the ground at the
    midline, ``middle`` along ``left``), each pair made mirror images of each other and the rest
    put on the midline."""
    pairs = sorted({name[:-2] for name in markers if name.endswith(("_l", "_r"))})
    ground = markers["ground"].dot(up)
    origin = left * middle + up * ground
    turn = np.array([left[:], ahead[:], up[:]])

    def frame(point: Vector) -> F64:
        return turn @ np.array((point - origin)[:])

    found: dict[str, F64] = {}
    for p in pairs:
        a, b = frame(markers[f"{p}_l"]), frame(markers[f"{p}_r"])
        side = (a[0] - b[0]) / 2.0
        found[f"{p}_l"] = np.array((side, (a[1] + b[1]) / 2.0, (a[2] + b[2]) / 2.0))
        found[f"{p}_r"] = found[f"{p}_l"] * np.array((-1.0, 1.0, 1.0))
    for name in markers:
        if name not in found:
            found[name] = frame(markers[name]) * np.array((0.0, 1.0, 1.0))
    return origin, found


def _segments(m: Mapping[str, F64]) -> list[tuple[str, float, F64, F64]]:
    """The body's bones as segments: (part, side (1 left, -1 right, 0 middle), start, end)."""
    found = [("spine_low", 0.0, m["pelvis"], m["chest"]), ("spine_high", 0.0, m["chest"], m["neck"]),
             ("head", 0.0, m["neck"], m["head_top"])]
    for suffix, side in (("_l", 1.0), ("_r", -1.0)):
        found += [("clavicle", side, m["chest"], m["shoulder" + suffix]),
                  ("upper_arm", side, m["shoulder" + suffix], m["elbow" + suffix]),
                  ("forearm", side, m["elbow" + suffix], m["wrist" + suffix]),
                  ("hand", side, m["wrist" + suffix], m["hand_tip" + suffix]),
                  ("thigh", side, m["hip" + suffix], m["knee" + suffix]),
                  ("shin", side, m["knee" + suffix], m["ankle" + suffix]),
                  ("foot", side, m["ankle" + suffix], m["toe" + suffix])]
    return found


def _smooth(low: float, high: float, x: F64) -> F64:
    t = np.clip((x - low) / max(high - low, 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _morphs(points: F64, m: Mapping[str, F64], shapes: Sequence[str]) -> dict[str, F64]:
    """Each shape's displacement of ``points`` (body frame), at 1.0."""
    height = float(m["head_top"][2])
    segments = _segments(m)
    closest: list[F64] = []
    distances: list[F64] = []
    params: list[F64] = []
    for _, _, start, end in segments:
        way = end - start
        t = np.clip(((points - start) @ way) / max(float(way @ way), 1e-12), 0.0, 1.0)
        near = start + t[:, None] * way
        closest.append(near)
        params.append(t)
        distances.append(np.linalg.norm(points - near, axis=1))
    distance = np.stack(distances, axis=1)
    weights = np.exp(-(((distance - distance.min(axis=1, keepdims=True)) / (_BLEND * height)) ** 2))
    weights /= weights.sum(axis=1, keepdims=True)
    across = np.array((1.0, 0.0, 0.0))
    shoulder_half = float(m["shoulder_l"][0])
    hip_half = float(m["hip_l"][0])
    found: dict[str, F64] = {}
    for shape in shapes:
        amount = _AMOUNTS[shape]
        moved = np.zeros_like(points)
        if shape == "height":
            moved[:, 2] = amount * np.clip(points[:, 2], 0.0, float(m["neck"][2]))
            found[shape] = moved
            continue
        for k, (part, side, start, end) in enumerate(segments):
            if shape in _GIRTH:
                share = _GIRTH[shape][part]
                if share == 0.0:
                    continue
                axis = (end - start) / max(float(np.linalg.norm(end - start)), 1e-12)
                out = points - closest[k]
                out -= (out @ axis)[:, None] * axis
                field = amount * share * out
            elif shape == "shoulders":
                lift = amount * height
                if part in ("upper_arm", "forearm", "hand"):
                    field = np.tile(across * side * lift, (len(points), 1))
                elif part == "clavicle":
                    field = (params[k] * side * lift)[:, None] * across
                elif part == "spine_high":
                    reach = np.clip(points[:, 0] / max(shoulder_half, 1e-9), -1.0, 1.0)
                    rise = _smooth(float(m["chest"][2]), float(m["shoulder_l"][2]), points[:, 2])
                    field = (lift * reach * rise)[:, None] * across
                else:
                    continue
            else:  # hips
                lift = amount * height
                if part in ("thigh", "shin", "foot"):
                    field = np.tile(across * side * lift, (len(points), 1))
                elif part == "spine_low":
                    reach = np.clip(points[:, 0] / max(hip_half, 1e-9), -1.0, 1.0)
                    fall = 1.0 - _smooth(float(m["hip_l"][2]), float(m["chest"][2]), points[:, 2])
                    field = (lift * reach * fall)[:, None] * across
                else:
                    continue
            moved += weights[:, k:k + 1] * field
        found[shape] = moved
    return found


def _rest_markers(obj: bpy.types.Object, basis: F64, ahead: Vector) -> dict[str, Vector]:
    """``markers_from_mesh`` on a bare copy of ``obj``'s mesh at ``basis`` (no modifiers, no shape
    keys), placed as ``obj`` is; the copy is gone afterwards."""
    source = obj.data
    assert isinstance(source, bpy.types.Mesh)
    mesh = cast(bpy.types.Mesh, source.copy())
    rest = bpy.data.objects.new("__agent_body_rest", mesh)
    try:
        bpy.context.scene.collection.objects.link(rest)
        if mesh.shape_keys is not None:
            rest.shape_key_clear()
        mesh.vertices.foreach_set("co", cast(Sequence[float], cast(object, basis.ravel())))
        mesh.update()
        rest.matrix_world = obj.matrix_world.copy()
        return markers_from_mesh(rest, forward=ahead[:])
    finally:
        bpy.data.objects.remove(rest)
        bpy.data.meshes.remove(mesh)


def body_morphs(body_obj: bpy.types.Object, *, shapes: Sequence[str] = BODY_SHAPES,
                forward: Sequence[float] = (0.0, -1.0, 0.0)) -> list[str]:
    """
    Body variation as shape keys on ``body_obj`` (a humanoid standing upright, facing
    ``forward``, arms away from the body: what ``agent.rig.markers_from_mesh`` finds joints on),
    each mirror-symmetric (the markers are made symmetric about the midline first), from -1 to 1:

    * ``height``: 8 % taller below the neck (the feet stay on the ground, the head keeps its size);
    * ``weight``: 18 % more girth about the bones of the torso and limbs (none for head and feet);
    * ``muscle``: 15 % more girth, most on the arms, thighs and upper chest;
    * ``shoulders``: the shoulders and arms 3 % of the height wider each side;
    * ``hips``: the hips and legs 2.5 % of the height wider each side.

    Each vertex goes with the bones nearest it, blended where they meet. A Basis key is added if
    there is none; a name in use gets Blender's suffix (``hips.001``).

    :param shapes: Which of ``BODY_SHAPES``.
    :param forward: The way the body faces (world), as ``markers_from_mesh`` takes it.
    :return: The shape keys' names, in the order of ``shapes``.
    :raises TypeError: For ``body_obj`` not a mesh object.
    The joints are found on the mesh's rest shape (its reference key, or its vertices), not as its
    modifiers or shape key values show it: a posed armature or a displacement does not move them.

    :raises ValueError: For no shapes, an unknown or repeated one, a body in Edit mode, or one whose
        joints cannot be found (``markers_from_mesh``'s message). Nothing is added then.
    """
    if not isinstance(body_obj, bpy.types.Object) or body_obj.type != 'MESH':  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise TypeError(f"body_obj must be a mesh object, not {shown(body_obj)}")
    if body_obj.mode == 'EDIT':
        raise ValueError(f"body_obj {body_obj.name!r} is in Edit mode, whose changes live in a separate copy; switch "
                         "to Object mode")
    given = cast(object, shapes)
    if isinstance(given, (str, bytes)) or not isinstance(given, Sequence) or not given:
        raise ValueError(f"shapes must list some of {', '.join(BODY_SHAPES)}, not {shown(given)}")
    listed = list(given)
    unknown = [shown(s) for s in listed if s not in BODY_SHAPES]
    if unknown:
        raise ValueError(f"shapes: unknown {', '.join(unknown)} (shapes: {', '.join(BODY_SHAPES)})")
    if len(set(cast(list[str], listed))) != len(listed):
        raise ValueError(f"shapes lists a shape twice: {listed}")
    if isinstance(forward, (str, bytes)) or not isinstance(cast(object, forward), Sequence) or len(forward) != 3:
        raise ValueError(f"forward must be 3 numbers, not {shown(forward)}")
    ahead = Vector([number(v, "forward") for v in forward])
    up = Vector((0.0, 0.0, 1.0))
    ahead.z = 0.0
    if ahead.length < 1e-6:
        raise ValueError(f"forward must not be vertical, not {shown(forward)}")
    ahead.normalize()
    left = Vector((-ahead.y, ahead.x, 0.0))  # up x ahead: the body's left
    mesh = body_obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    keys = mesh.shape_keys
    basis = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
    if keys is not None:
        keys.reference_key.data.foreach_get("co", basis)
    else:
        mesh.vertices.foreach_get("co", basis)
    basis = basis.reshape(-1, 3)
    try:
        markers = _rest_markers(body_obj, basis, ahead)
    except ValueError as ex:
        raise ValueError(f"body_obj: {ex}") from ex
    world = body_obj.matrix_world
    linear = np.array(world.to_3x3())
    placed = basis @ linear.T + np.array(world.translation[:])
    # The midline: the median of the vertices' sideways places, exact for a mirror-symmetric mesh
    # (the markers come from samples, a little off it) and moved little by a part on one side.
    middle = float(np.median(placed @ np.array(left[:])))
    origin, frame_markers = _symmetric(markers, left, ahead, up, middle)
    turn = np.array([left[:], ahead[:], up[:]])
    points = (placed - np.array(origin[:])) @ turn.T
    back = np.linalg.inv(linear) @ turn.T  # a body-frame displacement into the object's space
    moved = _morphs(points, frame_markers, cast(list[str], listed))
    names: list[str] = []
    try:
        with transaction():
            if mesh.shape_keys is None:
                _ = body_obj.shape_key_add(name="Basis", from_mix=False)
            for shape in cast(list[str], listed):
                block = body_obj.shape_key_add(name=shape, from_mix=False)
                block.slider_min, block.slider_max = -1.0, 1.0
                block.data.foreach_set("co", cast(Sequence[float], cast(object, (basis + moved[shape] @ back.T).ravel())))
                names.append(block.name)
            mesh.update()
    except RolledBack as rolled:
        raise rolled.original from None
    return names


# ---------------------------------------------------------------------------------------------
# Crowds

_CROWD = "AGENT_VAT_CROWD"
_FIRST_FRAME = 1  # where the clips are laid out for the bake
_MOST_FPS = 240.0
#: A pose bone's transform channels (property, values), all keyed in the bake's base pose.
_POSE_CHANNELS = (("location", 3), ("rotation_quaternion", 4), ("rotation_euler", 3), ("rotation_axis_angle", 4),
                  ("scale", 3))


def _variant_record(variant: bpy.types.Collection) -> dict[str, Any]:
    raw = variant.get(_RECORD)
    try:
        record: object = json.loads(raw) if isinstance(raw, str) else None
    except ValueError:
        record = None
    if isinstance(record, dict):
        return cast(dict[str, Any], record)
    # A collection, but not one generate made: a wrong value rather than a wrong type.
    raise ValueError(f"variant {variant.name!r} is not one agent.variants.generate made (it has no {_RECORD} record)")


def crowd_lods(variant: bpy.types.Collection, *, ratios: Sequence[float] = (1.0, 0.4, 0.15)
               ) -> list[bpy.types.Object]:
    """
    A LOD chain for a joined variant (``generate(..., join=True)``): ``agent.export.make_lods`` of
    the mesh its parts were joined into, which keeps every shape key (body morphs, expressions)
    and the Armature modifier on each level, in the variant's collection. Running it again
    replaces the levels it made.

    :param ratios: Shares of the mesh's triangles, the first 1.0, falling (as ``make_lods`` takes them).
    :return: The levels, the joined mesh (LOD0) first.
    :raises TypeError: For a variant that is not a collection.
    :raises ValueError: For a collection ``generate`` did not make or did not join (make each
        part's LODs instead), or ratios ``make_lods`` refuses. Nothing is made then.
    """
    if not isinstance(cast(object, variant), bpy.types.Collection):  # MCP callers send any JSON type
        raise TypeError(f"variant must be a collection agent.variants.generate made, not {shown(variant)}")
    if not _variant_record(variant).get("joined"):
        raise ValueError(f"variant {variant.name!r} was not joined (generate(..., join=True)); make its parts' LODs "
                         "with agent.export.make_lods")
    meshes = [obj for obj in variant.objects if obj.type == 'MESH' and _level(obj) == 0]
    if len(meshes) != 1:
        raise ValueError(f"variant {variant.name!r} holds {len(meshes)} meshes that are not LOD levels, not the one "
                         "its parts were joined into")
    return make_lods(meshes[0], ratios=ratios, shape_keys=True)


def _level(obj: bpy.types.Object) -> int:
    record = lod_record(obj)
    return 0 if record is None else int(record.get("level", 0))


def _rig_of(obj: bpy.types.Object) -> bpy.types.Object | None:
    """The armature ``obj``'s first Armature modifier deforms it by."""
    for modifier in obj.modifiers:
        if isinstance(modifier, bpy.types.ArmatureModifier) and modifier.object is not None:
            return modifier.object
    return None


def _check_crowd(meshes: object, actions: object) -> tuple[bpy.types.Object, list[bpy.types.Object],
                                                            list[tuple[bpy.types.Action, bpy.types.ActionSlot]]]:
    """The shared armature, the meshes and the actions of ``vat_crowd``, checked: each action with
    the slot of it that animates the armature (the one it plays now, for its current action)."""
    if isinstance(meshes, (str, bytes)) or not isinstance(meshes, Sequence) or not meshes:
        raise ValueError(f"variant_meshes must list mesh objects skinned to one armature, not {shown(meshes)}")
    if isinstance(actions, (str, bytes)) or not isinstance(actions, Sequence) or not actions:
        raise ValueError(f"actions must list the armature's actions, not {shown(actions)}")
    objects: list[bpy.types.Object] = []
    for k, obj in enumerate(meshes):
        if not isinstance(obj, bpy.types.Object) or obj.type != 'MESH':
            raise TypeError(f"variant_meshes[{k}] must be a mesh object, not {shown(obj)}")
        objects.append(obj)
    rigs = {obj.name: _rig_of(obj) for obj in objects}
    loose = [name for name, rig in rigs.items() if rig is None or rig.type != 'ARMATURE']
    if loose:
        raise ValueError(f"variant_meshes: {', '.join(map(repr, loose))} not skinned to an armature (an Armature "
                         "modifier on it)")
    found = {rig.name: rig for rig in rigs.values() if rig is not None}
    if len(found) > 1:
        raise ValueError(f"variant_meshes are skinned to several armatures ({', '.join(sorted(found))}): bake each "
                         "armature's meshes in their own call")
    if len({obj.name for obj in objects}) != len(objects):
        raise ValueError("variant_meshes lists a mesh twice")
    stems = [bpy.path.clean_name(f"{obj.name}_VAT") for obj in objects]
    clash = sorted({s for s in stems if stems.count(s) > 1})
    if clash:
        raise ValueError(f"variant_meshes: names that would write the same files ({', '.join(clash)}): rename them")
    clips: list[bpy.types.Action] = []
    for k, action in enumerate(actions):
        if not isinstance(action, bpy.types.Action):
            raise TypeError(f"actions[{k}] must be an action, not {shown(action)}")
        clips.append(action)
    if len({a.name for a in clips}) != len(clips):
        raise ValueError("actions lists an action twice")
    rig = next(iter(found.values()))
    slots: list[bpy.types.ActionSlot] = []
    for k, action in enumerate(clips):
        try:
            slots.append(_pose.action_slot(action, rig))
        except ValueError as ex:
            raise ValueError(f"actions[{k}]: {ex}") from None
    return rig, objects, list(zip(clips, slots, strict=True))


def _slot_range(action: bpy.types.Action, slot: bpy.types.ActionSlot) -> tuple[float, float]:
    """The frames ``slot`` of ``action`` keys (the action's manual frame range when it has one)."""
    if action.use_frame_range:
        return float(action.frame_start), float(action.frame_end)
    bag = _pose.channelbag(action, slot)
    ranges = [tuple(curve.range()) for curve in (bag.fcurves if bag is not None else []) if len(curve.keyframe_points)]
    if not ranges:
        low, high = action.frame_range
        return float(low), float(high)
    return float(min(r[0] for r in ranges)), float(max(r[1] for r in ranges))


@contextmanager
def _clips_laid_out(rig: bpy.types.Object, actions: Sequence[tuple[bpy.types.Action, bpy.types.ActionSlot]],
                    scale: float) -> Generator[list[tuple[int, int]]]:
    """
    ``actions`` (each with its slot) one after another on ``rig`` from ``_FIRST_FRAME`` (NLA strips, each over its own
    frames, stretched by ``scale``), over the pose ``rig`` holds now: a base track keys every
    bone's transform at it, so what an action does not key stays there in every clip rather than
    keeping what the clip before left. Yields each clip's first frame and frame count; ``rig``'s
    animation is as it was afterwards.
    """
    created = rig.animation_data is None
    animation = rig.animation_data or rig.animation_data_create()
    assert animation is not None
    if animation.use_tweak_mode:
        raise ValueError(f"{rig.name!r} is in NLA tweak mode; leave it first")
    saved = (animation.action, animation.action_slot, animation.use_nla)
    tracks = [(track, track.mute, track.is_solo) for track in animation.nla_tracks]
    # Playing writes the animated values back into the pose bones: they are put back afterwards.
    pose = rig.pose
    assert pose is not None
    posed = [(bone, prop, tuple(getattr(bone, prop))) for bone in pose.bones for prop, _ in _POSE_CHANNELS]
    pose_action, pose_slot = _pose.new_action(f"{rig.name}|crowd_pose", rig)
    base = top = None
    try:
        bag = _pose.channelbag(pose_action, pose_slot, create=True)
        for bone, prop, values in posed:
            for index, value in enumerate(values):
                curve = bag.fcurves.new(_pose.bone_path(bone.name, prop), index=index)
                _ = curve.keyframe_points.insert(_FIRST_FRAME, float(value), options={'FAST'})
        for track, _mute, solo in tracks:
            if solo:
                track.is_solo = False
            track.mute = True
        animation.action = None
        animation.use_nla = True
        base = animation.nla_tracks.new()
        base.name = "AgentCrowdPose"
        held = base.strips.new("pose", _FIRST_FRAME, pose_action)
        held.action_slot = pose_slot
        held.extrapolation = 'HOLD'
        top = animation.nla_tracks.new(prev=base)
        top.name = "AgentCrowdClips"
        laid: list[tuple[int, int]] = []
        start = _FIRST_FRAME
        for action, slot in actions:
            strip = top.strips.new(action.name, start, action)
            if strip.action_slot != slot:  # an action of several slots is laid out with none, over no frames
                strip.action_slot = slot
                low, high = _slot_range(action, slot)
                if low <= strip.action_frame_end:  # in an order the strip's range always allows
                    strip.action_frame_start, strip.action_frame_end = low, high
                else:
                    strip.action_frame_end, strip.action_frame_start = high, low
            strip.use_auto_blend = False
            strip.blend_in = strip.blend_out = 0.0
            strip.blend_type = 'REPLACE'
            strip.extrapolation = 'NOTHING'
            strip.use_sync_length = False
            strip.scale = scale
            frames = math.floor((strip.action_frame_end - strip.action_frame_start) * scale + 1e-6) + 1
            laid.append((start, frames))
            start += frames
        yield laid
    finally:
        for track in (top, base):
            if track is not None:
                animation.nla_tracks.remove(track)
        bpy.data.actions.remove(pose_action)
        for bone, prop, values in posed:
            setattr(bone, prop, values)
        for track, mute, solo in tracks:
            track.mute = mute
            if solo:
                track.is_solo = True
        if created:
            rig.animation_data_clear()
        else:
            animation.use_nla = saved[2]
            animation.action = saved[0]
            if saved[0] is not None and saved[1] is not None:
                animation.action_slot = saved[1]


@contextmanager
def _rate(scene: bpy.types.Scene, fps: float) -> Generator[float]:
    """The scene's frame rate set to ``fps``; yields the rate it had, which it has again afterwards."""
    render = scene.render
    saved = (render.fps, render.fps_base)
    try:
        render.fps = max(1, round(fps))
        render.fps_base = render.fps / fps
        yield saved[0] / saved[1]
    finally:
        render.fps, render.fps_base = saved


@returns("format", "armature", "fps", "frame_count", "clips", "files", "manifest",
         nested={"clips.*": ("start_frame", "start_row", "frames"), "files": ("*",)})
def vat_crowd(variant_meshes: Sequence[bpy.types.Object], actions: Sequence[bpy.types.Action], *,
              fps: float = 30.0, out_dir: str | Path) -> dict[str, Any]:
    """
    Vertex animation textures for a crowd: every one of ``actions`` (clips of the armature the
    meshes are skinned to) baked for each of ``variant_meshes`` through ``agent.vfx.export_vat``,
    the clips one after another in one texture a mesh (frame 0 at the top, see ``agent.vfx``'s
    layout), sampled at ``fps`` (an action's frames are the scene's: at another rate it is
    resampled, its length in seconds kept, up to its last whole frame). A bone an action does not
    key holds the pose the armature has now, in every clip. Each mesh gets its VAT mesh
    (``<mesh>_VAT``) and files as ``export_vat`` makes them; ``<armature>_crowd.json`` records the
    clips. The armature's animation, the scene's frame and frame rate are as they were afterwards.

    :param fps: The rate the clips are sampled and played at.
    :param out_dir: The folder (``//`` is the blend file's; made if missing); its files are written
        only once all the bakes are done, and a call that fails leaves it as it was (files it
        would have replaced put back, folders it made removed).
    :return: ``format`` (``AGENT_VAT_CROWD``), ``armature``, ``fps``, ``frame_count`` (all the
        clips'), ``clips`` (by action name: ``start_frame``, the clip's first frame in the
        textures; ``start_row``, its first texture row; ``frames``), ``files`` (by mesh name: its
        ``export_vat`` manifest) and ``manifest`` (the crowd manifest's path).
    :raises TypeError: For a mesh that is not a mesh object, an action that is not an action, or
        fps not a number.
    :raises ValueError: For no meshes or actions, a mesh not skinned to an armature, meshes on
        several armatures or listed twice, names that would write the same files, an action that
        does not animate the armature, fps outside 1 to 240, the armature in NLA tweak mode, meshes
        whose frames take different numbers of texture rows (over 8192 vertices: bake them apart),
        or what ``export_vat`` refuses (textures too large). Nothing is made then.
    """
    rate = number(fps, "fps", low=1.0, high=_MOST_FPS)
    if not isinstance(cast(object, out_dir), (str, Path)):
        raise TypeError(f"out_dir must be a folder path, not {shown(out_dir)}")
    rig, meshes, clips = _check_crowd(variant_meshes, actions)
    folder = Path(bpy.path.abspath(str(out_dir)))
    made_folders = _missing_folders(folder)
    folder.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".crowd_", dir=folder))
    scene = bpy.context.scene
    done = False
    try:
        with transaction():
            with _rate(scene, rate) as scene_rate, _clips_laid_out(rig, clips, rate / scene_rate) as laid:
                total = sum(frames for _, frames in laid)
                files = {obj.name: dict(export_vat(obj, frame_start=_FIRST_FRAME,
                                                       frame_end=_FIRST_FRAME + total - 1, out_dir=staging))
                         for obj in meshes}
            rows = {name: int(made["rows_per_frame"]) for name, made in files.items()}
            if len(set(rows.values())) > 1:
                raise ValueError(f"variant_meshes' frames take different numbers of texture rows "
                                 f"({', '.join(f'{n}: {r}' for n, r in rows.items())}; a mesh of over 8192 vertices "
                                 "takes more than one): bake them in separate calls")
            per_frame = next(iter(rows.values()))
            table = {action.name: {"start_frame": start - _FIRST_FRAME, "start_row": (start - _FIRST_FRAME) * per_frame,
                                   "frames": frames} for (action, _), (start, frames) in zip(clips, laid, strict=True)}
            manifest_path = staging / f"{bpy.path.clean_name(rig.name)}_crowd.json"
            record = {"format": _CROWD, "version": 1, "armature": rig.name, "fps": rate, "frame_count": total,
                      "clips": table, "files": {name: Path(made["manifest"]).name for name, made in files.items()}}
            _ = manifest_path.write_text(json.dumps(record, indent=1), encoding="utf-8")
            _move_in(staging, folder)
            for made in files.values():
                final = folder / Path(made["manifest"]).name
                made["manifest"] = str(final)
                bpy.data.objects[made["object"]]["agent_vat"] = str(final)
        done = True
    except RolledBack as rolled:
        raise rolled.original from None
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        if not done:  # out_dir as it was: the folders this call made go too
            for made_folder in made_folders:
                with suppress(OSError):
                    made_folder.rmdir()
    return {"format": _CROWD, "armature": rig.name, "fps": rate, "frame_count": total, "clips": table,
            "files": files, "manifest": str(folder / manifest_path.name)}
