# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
A finished figure to begin with: a young woman in a costume of many layers, with a skeleton, that was drawn here by hand and is
kept in ``data/figure.blend``. A step makes it anew in other colours, with other hair, with a longer skirt, another face, with some
of its pieces left off, in a stance, and what is still to be her own is drawn on top.

Its hair hangs and its skirt goes round its legs in every pose. What that moved is kept beside the mesh, so that the next pose
takes it off again first; what was drawn on it since stays.
"""

from __future__ import annotations

__all__ = ("GARMENTS", "HAIRCUTS", "MOODS", "PALETTES", "SETS", "SKIRTS", "figure", "follow")

import json
import math
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Vector

from .._links import components
from .._numbers import number, shown
from ..schema import suggest
from ._clear import clear
from ._dye import Family, dyed, lightness, share_of
from ._eyes import visible
from ._form import offset
from ._hang import hang
from ._picture import encoded
from ._pixels import read_part, write_part
from ._pose import STANCES, pose, posed
from ._work import AFTER, Work, check_colour, linear, point_arg

Floats = npt.NDArray[np.float64]

DATA = Path(__file__).with_name("data") / "figure.blend"
_LFS_POINTER = b"version https://git-lfs"
_ABOUT = "agent_figure"  # on each piece in the file: the set it belongs to, its material and its look
_PICTURES = "agent_figure_pictures"
_FOLLOWS = "agent_follows"  # on each object that takes part when a pose is followed: as what
_HANGS, _ROUND, _LEGS = "HANGS", "ROUND", "LEGS"
_GAVE = "agent_gave"  # the attribute that keeps how far each vertex went for the pose it is in
_TALL = 1.76  # metres from the soles to the crown, as it is kept
_BODY, _RIG = "Body", "Figure_rig"

_REST = "REST"

#: What can be left off, and what is then missing.
SETS: dict[str, str] = {
    "COAT": "the open coat's long tails", "SASHES": "the four pointed ribbons at the hips", "PANEL": "the embroidered strip in front",
    "PETTICOAT": "the pleated edge under the skirt", "BELT": "the belt, its chains and the bow behind", "NECK_BOW": "the bow at the collar with its gem",
    "HAIR_BOW": "the bow behind the head with its ribbons", "HAIRPIN": "the moon and star in the hair",
}
#: What the face says: brows and a mouth, painted in the picture of the body.
MOODS = ("CALM", "SMILE", "JOY", "SERIOUS", "SAD", "SURPRISE")
#: How high above the soles the hair ends, and the skirt, in metres of the figure as it is kept; and how much wider the skirt's hem is.
HAIRCUTS: dict[str, float] = {"LONG": 0.81, "SHOULDER": 1.24, "BOB": 1.36}
SKIRTS: dict[str, tuple[float, float]] = {"SHORT": (0.75, 1.0), "KNEE": (0.50, 1.18), "LONG": (0.16, 1.65)}
#: Which colour of the figure each family of the kept pictures becomes: how it is found there.
_FAMILIES: dict[str, dict[str, Any]] = {
    "main": {"of": "#3f52ad", "wide": 52.0}, "metal": {"of": "#b3945a", "wide": 45.0}, "gem": {"of": "#4cc4c0", "wide": 38.0},
    "light": {"of": "#fbf9f7", "pale": 0.72, "strong": (0.025, 0.05)},
}
_WHITE = np.ones(3)
_HAIR, _TIPS, _EYES, _SKIN = "#c3c0ee", "#6fb4dc", "#4a68b4", "#fdebe0"
#: Colours that go together: of the cloth, its light parts, the metal, the gems, the hair, its tips and the eyes.
PALETTES: dict[str, dict[str, str]] = {
    "NIGHT": {},
    "EMBER": {"main": "#a32a2e", "light": "#fbf1e6", "metal": "#c89a4a", "gem": "#f08a3c", "hair": "#c9553a", "tips": "#f2b05e", "eyes": "#c8702a"},
    "FOREST": {"main": "#2f6f56", "light": "#f8f6ea", "metal": "#b8964e", "gem": "#e2b84a", "hair": "#d8b67a", "tips": "#a8c08a", "eyes": "#3f8f5a"},
    "ROSE": {"main": "#b84a78", "light": "#fff6f6", "metal": "#d0a072", "gem": "#7cc7e8", "hair": "#f0b9c8", "tips": "#d98ac0", "eyes": "#b8487c"},
    "FROST": {"main": "#5d9cc4", "light": "#fafcff", "metal": "#aab4c4", "gem": "#7c8cf0", "hair": "#e4ecf6", "tips": "#a4c8ec", "eyes": "#4a8cc8"},
    "DUSK": {"main": "#4a3568", "light": "#efe8f2", "metal": "#b48ca0", "gem": "#e05a7a", "hair": "#4c3c5c", "tips": "#9a6ab4", "eyes": "#8a5ac0"},
    "RAVEN": {"main": "#33363f", "light": "#f2f0ee", "metal": "#b09a6a", "gem": "#d0434a", "hair": "#3a3a48", "tips": "#6a6a88", "eyes": "#c04048"},
    "SAND": {"main": "#8a5a36", "light": "#fbf3e2", "metal": "#b88a42", "gem": "#3fa8a0", "hair": "#8a5c3c", "tips": "#c8925a", "eyes": "#6a8a4a"},
}
_SKIRTS = {"SKIRT", "PETTICOAT", "PANEL", "SASHES", "COAT"}
_ROLES = ("main", "light", "metal", "gem", "hair", "tips", "eyes", "skin")
#: What may have a colour of its own, and which of its colours that is: the one it is mostly made of.
GARMENTS: dict[str, str] = {
    "TOP": "main", "SLEEVES": "main", "GLOVES": "light", "NECK_BOW": "main", "BELT": "main", "SKIRT": "main", "PETTICOAT": "light", "PANEL": "light",
    "COAT": "main", "SASHES": "main", "STOCKINGS": "main", "BOOTS": "light", "HAIR_BOW": "main",
}


def _colours(value: object) -> dict[str, Floats]:
    """What the step was told of its colours: by role, and by the name of a set."""
    if value is None:
        return {}
    given: dict[str, Any] = {}
    if isinstance(value, str):
        if value.upper() not in PALETTES:
            raise ValueError(f"colours must be {', '.join(PALETTES)}, or an object such as {{\"main\": \"#a32a2e\", \"hair\": \"#c9553a\"}}, not {shown(value)}"
                             f"{suggest(value.upper(), PALETTES)}")
        given = dict(PALETTES[value.upper()])
    elif isinstance(value, Mapping):
        own = dict(cast(Mapping[str, Any], value))
        base = own.pop("palette", "NIGHT")
        if not isinstance(base, str) or base.upper() not in PALETTES:
            raise ValueError(f"colours: palette must be one of {', '.join(PALETTES)}, not {shown(base)}")
        given = {**PALETTES[base.upper()], **own}
    else:
        raise TypeError(f"colours must be a palette's name or an object, not {shown(value)}")
    out: dict[str, Floats] = {}
    for key, colour in given.items():
        role = key.upper() if key.upper() in GARMENTS else key.lower()
        if role not in _ROLES and role not in GARMENTS:
            raise ValueError(f"colours: there is no {key!r}, only {', '.join(_ROLES)}, palette, and for one garment alone {', '.join(GARMENTS)}"
                             f"{suggest(role, _ROLES) or suggest(role.upper(), GARMENTS)}")
        out[role] = check_colour(colour, f"colours {role}")
    return out


def _wanted(about: Mapping[str, Any], piece: str, colours: Mapping[str, Floats]) -> list[Family]:
    """How a piece's picture is dyed."""
    home, kind = about["set"], about["kind"]
    if home == "HAIR":
        hair, tips = colours.get("hair"), colours.get("tips")
        if hair is None and tips is None:
            return []
        hair = check_colour(_HAIR) if hair is None else hair
        # The tips are the bluer end of the strands.
        return [Family(_TIPS, hair if tips is None else tips, wide=28.0, soft=24.0, even=True), Family(_HAIR, hair, even=True)]
    if kind == "GLOW":
        return [Family(_EYES, colours["eyes"], wide=70.0, strong=(0.012, 0.04))] if "eyes" in colours else []
    if kind == "SKIN":
        found = [Family(_HAIR, colours["hair"], wide=40.0, strong=(0.02, 0.04))] if "hair" in colours and piece == _BODY else []
        return [*found, Family(_SKIN, colours["skin"], beside=True)] if "skin" in colours else found
    if home in colours and kind != "METAL":
        role, own = GARMENTS[home], colours[home]
        # Of a white garment the painted folds take the colour too: they would stay behind as pale patches.
        entry: dict[str, Any] = {**_FAMILIES[role], **({"pale": 0.6, "strong": (0.07, 0.11)} if role == "light" else {})}
        mostly = Family(to=own, **entry)
        return [mostly, *(Family(to=colours[other], **rest) for other, rest in _FAMILIES.items() if other in colours and other != role)]
    return [Family(to=colours[role], **entry) for role, entry in _FAMILIES.items() if role in colours]


def _homes() -> list[Any]:
    """Where data-blocks of the kinds that a figure is made of are kept: what uses others last."""
    return [bpy.data.node_groups, bpy.data.images, bpy.data.materials, bpy.data.armatures, bpy.data.meshes, bpy.data.objects]


def _loaded(before: set[int], mood: str) -> tuple[dict[str, bpy.types.Object], bpy.types.Object, bpy.types.Image]:
    """The pieces, the skeleton and the face's brows and mouth, new in the file."""
    if not DATA.is_file():
        raise ValueError(f"figure: its file {str(DATA)!r} is missing")
    with DATA.open("rb") as handle:
        if handle.read(len(_LFS_POINTER)) == _LFS_POINTER:
            raise ValueError(f"figure: {str(DATA)!r} is a Git LFS pointer: fetch it with `git lfs pull`")
    libraries: Any = bpy.data.libraries
    with libraries.load(str(DATA), link=False) as (source, target):
        names = list(source.objects)
        target.objects = list(names)
        target.images = [f"Figure_mood_{mood}"]
    came = dict(zip(names, cast("list[bpy.types.Object]", target.objects), strict=True))
    # A second figure shares the node groups of the first.
    for group in [group for group in bpy.data.node_groups if group.session_uid not in before]:
        first = bpy.data.node_groups.get(group.name.rsplit(".", 1)[0])
        if first is not None and first.session_uid in before:
            group.user_remap(first)
            bpy.data.node_groups.remove(group)
    return came, came.pop(_RIG), cast("list[bpy.types.Image]", target.images)[0]


def _drawn(depth: Floats, share: float, soft: float) -> Floats:
    """What lies ``depth`` below a height, stretched or shortened to a share; it begins gently."""
    into = np.clip(depth, 0.0, None)
    begun = np.minimum(into, soft)
    return into + (share - 1.0) * (0.5 * begun * begun / soft + np.clip(into - soft, 0.0, None))


def _cut(co: Floats, end: float) -> Floats:
    """Long hair ends higher up."""
    top, was = 1.62, HAIRCUTS["LONG"]
    out = co.copy()
    # Its ends lean in where long ones spread over the back.
    gone = np.clip((top - co[:, 2]) / (top - was), 0.0, 1.0)
    share = (top - end - 0.03) / (top - was - 0.03)
    out[:, 2] = np.where(co[:, 2] < top, top - _drawn(top - co[:, 2], share, 0.06), co[:, 2])
    closer = 1.0 - (1.0 - share) * 0.42 * gone - 0.5 * np.clip(0.5 - share, 0.0, 1.0) * gone ** 2
    out[:, 0] *= closer
    out[:, 1] = 0.02 + (co[:, 1] - 0.02) * closer
    return out


def _lengthened(co: Floats, hem: float, wide: float) -> Floats:
    """A skirt whose hem is lower, and wider."""
    waist, was = 1.08, SKIRTS["SHORT"][0]
    out = co.copy()
    down = np.clip((waist - co[:, 2]) / (waist - was), 0.0, None)
    out[:, 2] = np.where(co[:, 2] < waist, waist - _drawn(waist - co[:, 2], (waist - hem) / (waist - was), 0.05), co[:, 2])
    out[:, 0] *= 1.0 + (wide - 1.0) * down
    out[:, 1] = 0.01 + (co[:, 1] - 0.01) * (1.0 + (wide - 1.0) * down)
    return out


def _reformed(obj: bpy.types.Object, way: Callable[[Floats], Floats], loose: Callable[[Floats], bool] | None = None) -> None:
    """Another form for a piece, in all the poses it has a form for; ``loose`` says which of its parts."""
    mesh = cast(bpy.types.Mesh, obj.data)
    count = len(mesh.vertices)
    flat = np.empty(count * 3)
    mesh.vertices.foreach_get("co", flat)
    rest = flat.reshape(-1, 3)
    ours = np.ones(count, dtype=np.bool_)
    if loose is not None:
        ends = np.empty(len(mesh.edges) * 2, dtype=np.int32)
        mesh.edges.foreach_get("vertices", ends)
        of = components(count, ends.reshape(-1, 2))
        for part in np.unique(of):
            ours[of == part] = loose(rest[of == part])
    keys = mesh.shape_keys
    for data in ([mesh.vertices] if keys is None else [mesh.vertices, *(key.data for key in keys.key_blocks)]):
        flat = np.empty(count * 3)
        cast(Any, data).foreach_get("co", flat)
        co = flat.reshape(-1, 3)
        co[ours] = way(co[ours])
        cast(Any, data).foreach_set("co", co.astype(np.float32).ravel())
    mesh.update()


def _scaled(obj: bpy.types.Object, scale: float) -> None:
    if isinstance(obj.data, bpy.types.Mesh) and obj.parent_type != 'BONE':
        obj.data.transform(Matrix.Scale(scale, 4), shape_keys=True)
        obj.data.update()


def figure(work: Work, *, at: object = None, name: str = "Figure", metres: float = _TALL, turn: float = 0.0, colours: object = None,
           hair: str = "LONG", skirt: str = "SHORT", mood: str = "CALM", stance: str = "STAND", without: object = None, on: str | None = None) -> dict[str, Any]:
    """Put a finished figure where the point is, facing the viewer."""
    from .. import toon

    if not isinstance(cast(object, name), str) or not name or name in bpy.data.objects:
        raise ValueError(f"name must be a name that is still free, not {shown(name)}")
    tall = number(metres, "metres", low=0.05, high=50.0)
    turned = number(turn, "turn", low=-360.0, high=360.0)
    dye = _colours(colours)
    cut, length = str(hair).upper(), str(skirt).upper()
    if cut not in HAIRCUTS:
        raise ValueError(f"hair must be {', '.join(HAIRCUTS)}, not {shown(hair)}{suggest(cut, HAIRCUTS)}: its colour is one of `colours`")
    if length not in SKIRTS:
        raise ValueError(f"skirt must be {', '.join(SKIRTS)}, not {shown(skirt)}{suggest(length, SKIRTS)}")
    feels = str(mood).upper()
    if feels not in MOODS:
        raise ValueError(f"mood must be {', '.join(MOODS)}, not {shown(mood)}{suggest(feels, MOODS)}")
    stands = str(stance).upper()
    if stands != _REST and stands not in STANCES:
        raise ValueError(f"stance must be {', '.join(STANCES)}, or REST, as it was built, not {shown(stance)}{suggest(stands, (*STANCES, _REST))}")
    if without is not None and not isinstance(without, (str, Sequence)):
        raise TypeError(f"without must name sets, such as [\"COAT\"], not {shown(without)}")
    off = [str(entry).upper() for entry in ([without] if isinstance(without, str) else cast(Sequence[object], without or ()))]
    for entry in off:
        if entry not in SETS:
            raise ValueError(f"without: {entry!r} is none of what can be left off: {', '.join(SETS)}{suggest(entry, SETS)}")
    if at is None:
        place = np.zeros(3)
    else:
        spot = point_arg(at, "at")
        place = work.places(spot[None, :2], None if on is None else work.named(on))[0][0]
        if not np.isfinite(place).all():
            raise ValueError(f"at: there is nothing at [{spot[0]:g}, {spot[1]:g}] to stand on: leave 'at' out to have it stand where the world begins")
    before = {block.session_uid for home in _homes() for block in home}
    came, rig, face = _loaded(before, feels)
    scene = bpy.context.scene
    assert scene is not None
    about = {piece: json.loads(obj[_ABOUT]) for piece, obj in came.items()}
    for piece in [piece for piece in came if about[piece]["set"] in off]:
        obj = came.pop(piece)
        pictures = [cast(bpy.types.Image, image) for image in cast(Any, obj[_PICTURES]).values()]
        bpy.data.meshes.remove(cast(bpy.types.Mesh, obj.data))  # and the object with it
        for image in pictures:
            bpy.data.images.remove(image)
    for piece, obj in came.items():
        home = about[piece]["set"]
        if cut != "LONG" and home == "HAIR":
            # What frames the face stays: only what hangs down is cut.
            _reformed(obj, partial(_cut, end=HAIRCUTS[cut]), lambda part: float(part[:, 2].min()) < 1.3)
        elif length != "SHORT" and home in {"SKIRT", "PETTICOAT", "PANEL"}:
            _reformed(obj, partial(_lengthened, hem=SKIRTS[length][0], wide=SKIRTS[length][1]))
    # Facing the viewer, from where it stands.
    eye = np.array(work.view.eye if getattr(work.view, "eye", None) is not None else (0.0, -1.0, 0.0), dtype=np.float64)
    toward = eye - place
    angle = math.atan2(toward[0], -toward[1]) if at is not None and math.hypot(toward[0], toward[1]) > 1e-6 else 0.0
    scale = tall / _TALL
    collection = bpy.data.collections.new(name)
    scene.collection.children.link(collection)
    work.journal.made.append(collection)
    for obj in (rig, *came.values()):
        collection.objects.link(obj)
        obj.use_fake_user = False
    view_layer = bpy.context.view_layer
    assert view_layer is not None
    if scale != 1.0:
        view_layer.update()
        eyes = {piece: obj.matrix_world.copy() for piece, obj in came.items() if obj.parent_type == 'BONE'}
        cast(bpy.types.Armature, rig.data).transform(Matrix.Scale(scale, 4))
        for obj in came.values():
            _scaled(obj, scale)
        view_layer.update()
        for piece, world in eyes.items():
            came[piece].matrix_world = Matrix.Scale(scale, 4) @ world
    rig.name = f"{name}_rig"
    cast(Any, rig.data).name = rig.name
    rig.location = Vector(place.tolist())
    rig.rotation_euler = (0.0, 0.0, angle + math.radians(turned))
    sizes: dict[str, list[str]] = {}
    for piece, obj in came.items():
        said = about[piece]
        obj.name = name if piece == _BODY else f"{name}_{piece}"
        cast(Any, obj.data).name = obj.name
        sizes.setdefault(said["set"], []).append(obj.name)
        if said["kind"] is not None:
            settings: dict[str, Any] = said["toon"]
            pictures = {key: cast(bpy.types.Image, image) for key, image in cast(Any, obj[_PICTURES]).items()}
            for field in ("base_color", "ilm", "sdf"):
                if settings.get(field):
                    image = pictures[settings[field]]
                    image.name = f"{obj.name}_{ {'base_color': 'paint', 'ilm': 'masks', 'sdf': 'FaceSDF'}[field]}"
                    image.file_format = 'PNG'  # it is a JPEG in the file, and may be painted on from here
                    settings[field] = image.name
            if piece == _BODY:
                _faced(bpy.data.images[settings["base_color"]], face)
            families = _wanted(said, piece, dye)
            if families:
                image = bpy.data.images[settings["base_color"]]
                pixels = read_part(image, 0, 0, image.size[0], image.size[1])
                after = dyed(pixels, families)
                write_part(image, 0, 0, after)
                if said["kind"] in {"CLOTH", "SILK", "LEATHER"} and settings.get("ilm"):
                    _duller(bpy.data.images[settings["ilm"]], lightness(after) / max(lightness(pixels), 1e-3), 1.0 if said["kind"] == "LEATHER" else 2.0)
                blue = share_of(pixels, Family(to=_WHITE, **_FAMILIES["main"]))
                settings["shadow_tint"] = [*_shade(settings["shadow_tint"], said, dye, blue).tolist(), 1.0]
                settings["outline_color"] = [*_line(settings["outline_color"], families).tolist(), 1.0]
            settings["outline_width"] = float(settings["outline_width"]) * scale
            _ = toon.setup(obj, settings)
        part = _HANGS if said["set"] == "HAIR" or piece == "Ribbons" else _ROUND if said["set"] in _SKIRTS else _LEGS if piece in {_BODY, "Stockings", "Boots"} else ""
        if part:
            obj[_FOLLOWS] = part
        del obj[_ABOUT]
        if _PICTURES in obj:
            del obj[_PICTURES]
    work.journal.made.extend(block for home in _homes() for block in home if block.session_uid not in before)
    if work.held.only is not None:
        work.held.only = work.held.only | {obj.session_uid for obj in came.values()}
    for obj in came.values():
        work.touch(obj)
    view_layer.update()
    told = {} if stands == _REST else pose(work, stance=stands, on=rig.name)
    return {"made": came[_BODY].name, "skeleton": rig.name, "place": [round(float(entry), 3) for entry in place], "metres": round(tall, 3), "mood": feels, "stance": stands,
            **({"joints": told["joints"]} if told else {}), "wears": {key: value for key, value in sizes.items() if key != "BODY"}}


def follow(work: Work, armature: bpy.types.Object) -> None:
    """After a pose of a figure made here: its hair hangs and its skirt goes round its legs, and not as the pose before had them."""
    parts: dict[str, list[bpy.types.Object]] = {_HANGS: [], _ROUND: [], _LEGS: []}
    for obj in visible():
        if obj.type == 'MESH' and obj.get(_FOLLOWS) in parts and obj.find_armature() == armature:
            parts[str(obj[_FOLLOWS])].append(obj)
    moving = [*parts[_HANGS], *parts[_ROUND]]
    for obj in moving:
        gave = _gave(work.editable(obj))
        if gave is not None:
            _ = offset(work, obj, -gave @ np.array(cast(Any, obj.matrix_world), dtype=np.float64)[:3, :3].T)
    moving = [obj for obj in moving if posed(work, obj, cast(bpy.types.Mesh, obj.data))[1] is not None]
    before = [_corners(obj) for obj in moving]
    hanging = [obj.name for obj in parts[_HANGS] if obj in moving]
    round_ = [obj.name for obj in parts[_ROUND] if obj in moving]
    if hanging:
        _ = hang(work, on=hanging)
    if round_ and parts[_LEGS]:
        _ = clear(work, on=round_, of=[obj.name for obj in parts[_LEGS]], around=True)
    for obj, was in zip(moving, before, strict=True):
        mesh = cast(bpy.types.Mesh, obj.data)
        kept = mesh.attributes.get(_GAVE) or mesh.attributes.new(_GAVE, 'FLOAT_VECTOR', 'POINT')
        cast(Any, kept).data.foreach_set("vector", (_corners(obj) - was).astype(np.float32).ravel())


AFTER["POSE"] = follow


def _gave(mesh: bpy.types.Mesh) -> Floats | None:
    """How far each vertex went for the last pose, which is forgotten with this."""
    kept = mesh.attributes.get(_GAVE)
    if kept is None:
        return None
    out = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    cast(Any, kept).data.foreach_get("vector", out)
    mesh.attributes.remove(kept)
    return out.reshape(-1, 3).astype(np.float64)


def _corners(obj: bpy.types.Object) -> Floats:
    """Where the vertices are in the object, of the layer that is worked on."""
    mesh = cast(bpy.types.Mesh, obj.data)
    key = obj.active_shape_key if mesh.shape_keys is not None else None
    out = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    if key is None:
        mesh.vertices.foreach_get("co", cast(Any, out))
    else:
        cast(Any, key.data).foreach_get("co", out)
    return out.reshape(-1, 3).astype(np.float64)


def _faced(image: bpy.types.Image, face: bpy.types.Image) -> None:
    """Lay the brows and the mouth over the picture of the body."""
    left, low = (int(entry) for entry in cast(Any, face["at"]))
    over = read_part(face, 0, 0, face.size[0], face.size[1])
    under = read_part(image, left, low, over.shape[1], over.shape[0]).copy()
    under[..., :3] = np.where(over[..., 3:4] > 127, over[..., :3], under[..., :3])
    write_part(image, left, low, under)
    bpy.data.images.remove(face)


def _duller(masks: bpy.types.Image, ratio: float, power: float) -> None:
    """A highlight is white light added to the colour: on a cloth dyed dark the same one would be a pale spot, not a sheen."""
    if ratio > 0.95:
        return
    pixels = read_part(masks, 0, 0, masks.size[0], masks.size[1]).copy()
    pixels[..., 0] = np.rint(pixels[..., 0] * max(ratio**power, 0.1)).astype(np.uint8)
    write_part(masks, 0, 0, pixels)


def _shade(was: Sequence[float], about: Mapping[str, Any], colours: Mapping[str, Floats], main: float) -> Floats:
    """What the shade of a piece multiplies it by: shade is a deeper tone of the colour itself, so it follows a new one."""
    tint = np.array(was[:3], dtype=np.float64)
    role = {"HAIR": "hair", "BODY": "skin"}.get(about["set"], "main")
    # Of a white cloth the shade stays cool.
    share = 1.0 if role == "hair" else 0.45 if role == "skin" else float(np.clip((main - 0.3) / 0.4, 0.0, 1.0))
    if about["set"] in colours:
        role, share = about["set"], max(share, 0.0 if GARMENTS[about["set"]] == "main" else 1.0)
    if role not in colours or about["kind"] == "METAL" or share <= 0.0:
        return tint
    colour = np.maximum(colours[role], 1e-3)
    ratio = colour / colour.max()
    far = max(1.0 - float(ratio.min()), 1e-3)
    own = 1.0 - (1.0 - ratio) * min(1.0, 0.27 / far)
    own *= 0.94 if far < 0.06 else 1.0
    return tint + (own - tint) * share


def _line(colour: Sequence[float], families: Sequence[Family]) -> Floats:
    """An outline's colour, dyed as what it runs round."""
    shown_ = encoded(np.array(colour[:3], dtype=np.float64))
    pixel = np.clip(np.rint(shown_ * 255.0), 0, 255).astype(np.uint8)[None, None]
    return linear(dyed(pixel, families)[0, 0].astype(np.float64) / 255.0)
