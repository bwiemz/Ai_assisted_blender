# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The things ``agent.create`` makes: what each is called, the settings it has with their ranges, and
the function that builds it from them.

One table serves the panel (its sliders are made from it), the MCP tool (which lists it) and
Python, so a thing added here is in all three. The panel reads it as Blender starts, so this module
loads the builders, and numpy, only when something is made.
"""

from __future__ import annotations

__all__ = ("AGAIN", "DISTRICTS", "GARMENT", "ON", "PIECE", "RECORD", "THINGS", "Setting", "Thing", "Value", "read", "thing_of")

import json
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, cast

import bpy
from mathutils import Matrix

from ._settings import Setting, Value

Values = Mapping[str, Any]


@dataclass(frozen=True)
class Thing:
    """
    A kind of thing to make.

    :ivar build: Makes it from its settings, a name and what it is made on: one object, or a
        collection of them, placed about the first.
    :ivar dress: Finishes the object, and again each time its mesh is replaced.
    :ivar needs: What it is made on: ``""`` (nothing), ``PATH`` (a curve) or ``CHARACTER``.
    :ivar path: A PATH thing's curve when none is given: the points of a bend, in metres.
    :ivar slow: Takes seconds, so sliders should not make it again as they move.
    :ivar fixed: Made once: its settings cannot be changed after.
    :ivar undoes: It restores the file itself when it fails.
    :ivar named: The setting it is called by when it is given no name.
    :ivar keeps: What making it again is to keep of the one that stands beyond its settings, for ``build`` to have
        among them: from the object, its settings before and after, and whether to let that go. It raises if that
        cannot be kept.
    :ivar loose: Its objects go in the active collection, not one of their own.
    """

    label: str
    note: str
    icon: str
    settings: tuple[Setting, ...]
    build: Callable[[Values, str, bpy.types.Object | None], bpy.types.Object | bpy.types.Collection]
    dress: Callable[[bpy.types.Object, Values, bpy.types.Object | None], None] | None = None
    needs: str = ""
    path: tuple[tuple[float, float, float], ...] = ()
    slow: bool = False
    fixed: bool = False
    undoes: bool = False
    named: str = ""
    loose: bool = False
    keeps: Callable[[bpy.types.Object, Values, Values, bool], Values] | None = None


#: The custom property a thing remembers its kind and settings in, as JSON.
RECORD = "agent_create"
#: The custom property that holds the object it was made on (a curve, a character).
ON = "agent_create_on"
#: On an object that is part of a thing of many, such as a town's house: the thing's own object.
PIECE = "agent_create_piece"
#: The thing that is being made again, while its kind's ``build`` runs.
AGAIN: ContextVar[bpy.types.Object | None] = ContextVar("again", default=None)
#: Marks a garment this package made, for the next to go over.
GARMENT = "agent_create_garment"


def read(obj: bpy.types.Object) -> dict[str, Any] | None:
    """What an object remembers of being made (``kind``, ``settings`` ...), or None."""
    raw = obj.get(RECORD)
    if not isinstance(raw, str):
        return None
    try:
        record = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return cast("dict[str, Any]", record) if isinstance(record, dict) and record.get("kind") in THINGS else None


def thing_of(obj: bpy.types.Object | None) -> bpy.types.Object | None:
    """
    The made thing an object is or belongs to: a house's town, a rig's character. None when no
    ``make`` made it.
    """
    at = obj
    while at is not None:
        whole = at.get(PIECE)
        if isinstance(whole, bpy.types.Object) and read(whole) is not None:
            return whole
        if read(at) is not None:
            return at
        at = at.parent
    if obj is not None and obj.type == 'ARMATURE':
        for child in obj.children:
            record = read(child)
            if record is not None and THINGS[record["kind"]].fixed:
                return child
    return None


_SEED = Setting("seed", "Seed", 0, 0, 2**31 - 1, note="Another number, another one of the kind")
_YEARS = (
    Setting("ruin", "Ruin", 0.0, 0.0, 1.0, note="How much of it has come down: its roof first, then its walls"),
    Setting("overgrown", "Overgrown", 0.0, 0.0, 1.0, note="Moss, ivy, grass, bushes and, at the end, young trees"))
_ROOM_SETTINGS = (
    Setting("lamps", "Lamps Lit", True, note="Lamps are real lights"),
    Setting("see_in", "See In", True, note="Walls and ceiling that cannot be seen from outside"))
# The builders' own lists, written out so as not to load them (``test_create`` holds them equal).
_STYLES = ("VICTORIAN", "MODERN", "EAST_ASIAN", "GOTHIC", "INDUSTRIAL", "COTTAGE", "MEDITERRANEAN", "TIMBER_FRAMED",
           "DESERT_TOWN", "NEON_CITY", "NORDIC", "BRICK_TERRACE", "OLD_JAPAN", "ART_DECO", "DARK_GOTHIC")
_LANDMARKS = ("WATCHTOWER", "CASTLE", "TEMPLE", "CHAPEL", "STONE_CIRCLE", "AQUEDUCT", "OBELISK", "LIGHTHOUSE", "WINDMILL",
              "TORII", "PAGODA", "GATE", "PYRAMID")  # landmarks.KINDS
_FORMATIONS = ("ARCH", "HOODOOS", "BUTTE", "MESA", "PINNACLES", "COLUMNS", "STACK", "TOR", "HOGBACK", "MUSHROOM_ROCK")
_STONES = ("SANDSTONE", "YELLOW_SANDSTONE", "LIMESTONE", "CHALK", "BASALT", "GRANITE", "SLATE")  # geology.STONES
_LAYOUTS = ("GRID", "CROOKED", "RADIAL", "ORGANIC")
_PLANS = ("MARKET_TOWN", "VILLAGE", "CITY", "FACTORY_TOWN")
#: The kinds of district a town can have, for the panel (``city.DISTRICTS``).
DISTRICTS = ("MARKET", "CIVIC", "SHOPS", "TOWERS", "HOMES", "VILLAS", "PARK", "WORKS", "FARMS")
#: What settles how a town's streets run and which part of it is what.
_STREETS = ("layout", "length", "depth", "block_length", "block_depth", "seed", "districts")
_ROOFS = ("FLAT", "GABLE", "HIP", "MANSARD")
_TREES = ("OAK", "BIRCH", "PINE", "SAKURA", "ACACIA", "PALM", "JUNGLE_TREE", "AUTUMN_OAK", "AUTUMN_BIRCH", "SNOWY_PINE",
          "DEAD_TREE")
_PLANTS = (*_TREES, "BUSH", "DRY_BUSH", "FERN", "GRASS", "DRY_GRASS", "REED", "FLOWERS", "CACTUS", "MUSHROOM", "CRYSTAL")
_ANIMALS = ("DOG", "CAT", "HORSE", "COW", "DEER", "BEAR")
_ROOMS = ("LIVING_ROOM", "BEDROOM", "KITCHEN", "DINING_ROOM", "BATHROOM", "STUDY", "TAVERN", "LIBRARY", "CLASSROOM",
          "SHOP", "HALL")
_FURNISHINGS = ("MODERN", "CLASSIC", "RUSTIC", "INDUSTRIAL")
_HAIRSTYLES = ("LOOSE", "SHORT", "PONYTAIL", "TWIN_TAILS", "BUN")  # hairstyle.STYLES
_BANGS = ("FULL", "PARTED", "SWEPT", "NONE")  # hairstyle.BANGS
_PIECES = ("CHAIR", "ARMCHAIR", "SOFA", "STOOL", "BAR_STOOL", "BENCH", "DESK_CHAIR", "TABLE", "ROUND_TABLE",
           "COFFEE_TABLE", "BEDSIDE_TABLE", "DESK", "BAR", "BED", "BOOKCASE", "WARDROBE", "DRESSER", "SIDEBOARD",
           "WALL_SHELF", "CHEST", "BARREL", "CRATE", "COUNTER", "WALL_CUPBOARD", "FRIDGE", "COOKER", "HOOD",
           "TOILET", "WASHBASIN", "BATH", "SHOWER", "TOWEL_RAIL", "FLOOR_LAMP", "TABLE_LAMP", "HANGING_LAMP",
           "CHANDELIER", "WALL_LAMP", "CANDLES", "FIREPLACE", "RUG", "PICTURE", "MIRROR", "CURTAINS", "PLANT",
           "CLOCK", "BLACKBOARD", "BOOKS", "OPEN_BOOK", "PAPERS", "PLACE_SETTING", "MUG", "BOTTLES", "FRUIT_BOWL",
           "VASE", "TELEVISION", "COMPUTER", "KETTLE", "POT", "BREAD_BOARD", "TOWELS", "SOAP", "SCHOOL_DESK",
           "SHOP_SHELVES", "SHOP_COUNTER")
_FABRICS = ("cotton", "denim", "silk", "chiffon", "leather", "wool", "knit")


def _look(obj: bpy.types.Object, name: str, colour: tuple[float, float, float]) -> bpy.types.Object:
    """Give a thing without materials a plain one, shared by name."""
    from .building._plan import materials

    cast(bpy.types.Mesh, obj.data).materials.append(materials([(name, (*colour, 1.0))], [])[0])
    return obj


# -- Places ---------------------------------------------------------------------------------------


def _town(values: Values, name: str, _on: bpy.types.Object | None) -> bpy.types.Collection:
    from .city import town
    from .city._remaking import restore

    home = town((values["length"], values["depth"]), layout=values["layout"],
                block=(values["block_length"], values["block_depth"]), frontage=values["frontage"],
                style=values["style"], floors=sorted((values["floors_least"], values["floors_most"])),
                gap=values["gap"], setback=values["setback"], variety=values["variety"],
                tree=None if values["tree"] == "NONE" else values["tree"], greenery=values["greenery"],
                lamps=values["lamps"], markings=values["markings"], districts=values["districts"], seed=values["seed"], name=name)
    restore(home, values.get("changed", ()))
    return home


def _town_keeps(root: bpy.types.Object, before: Values, after: Values, force: bool) -> Values:
    """The districts of a town that were made anew by themselves, or locked."""
    from .city._remaking import kept

    changed = next((found for home in root.users_collection if (found := kept(home))), [])
    if not changed or all(before.get(key) == after.get(key) for key in _STREETS):
        return {"changed": changed}
    if not force:
        names = ", ".join(each["name"] for each in changed)
        raise ValueError(f"obj: in {root.name!r} you made anew or locked {names}; other streets or districts lose that "
                         "(force=True does it)")
    return {}



def _usual(value: float, least: float) -> float | None:
    """A size, or None for a kind's usual one."""
    return max(value, least) if value > 0.0 else None


def _room(values: Values, name: str, _on: bpy.types.Object | None) -> bpy.types.Collection:
    from .interior import make_room

    made = make_room(values["kind"], values["style"], width=_usual(values["width"], 1.6),
                     depth=_usual(values["depth"], 1.6), height=_usual(values["height"], 2.2),
                     windows=values["windows"], things=values["things"], lamps=values["lamps"],
                     see_in=values["see_in"], doors_open=values["doors_open"], seed=values["seed"], name=name)
    bpy.context.collection.children.link(made)
    return made


def _home(values: Values, name: str, _on: bpy.types.Object | None) -> bpy.types.Collection:
    from .interior import make_home

    made = make_home(values["style"], width=values["width"], depth=values["depth"], height=values["height"],
                     bedrooms=values["bedrooms"], dining=values["dining"], study=values["study"],
                     things=values["things"], lamps=values["lamps"], see_in=values["see_in"],
                     doors_open=values["doors_open"], seed=values["seed"], name=name)
    bpy.context.collection.children.link(made)
    return made


def _furniture(values: Values, name: str, _on: bpy.types.Object | None) -> bpy.types.Collection:
    from .interior import make_furniture

    made = make_furniture(values["kind"], values["style"], lamps=values["lamps"], seed=values["seed"], name=name)
    bpy.context.collection.children.link(made)
    return made


def _footprint(shape: str, x: float, y: float) -> list[tuple[float, float]]:
    x, y = 0.5 * x, 0.5 * y
    if shape == "L":
        return [(-x, -y), (x, -y), (x, 0.0), (0.0, 0.0), (0.0, y), (-x, y)]
    if shape == "T":
        return [(-x, -y), (x, -y), (x, 0.0), (x / 2.2, 0.0), (x / 2.2, y), (-x / 2.2, y), (-x / 2.2, 0.0), (-x, 0.0)]
    return [(-x, -y), (x, -y), (x, y), (-x, y)]


def _building(values: Values, name: str, _on: bpy.types.Object | None) -> bpy.types.Object:
    from .building import mass
    from .building._plan import mark_slots
    from .parts import join

    built = mass(_footprint(values["shape"], values["width"], values["depth"]), floors=values["floors"],
                 style=values["style"], roof=values["roof"], seed=values["seed"], name=name)
    home = bpy.context.collection
    pieces = list(built.objects)
    for obj in pieces:
        home.objects.link(obj)
    bpy.data.collections.remove(built)
    joined = join(pieces, name=name)
    mark_slots(cast(bpy.types.Mesh, joined.data))
    return joined


def _modular(values: Values, name: str, _on: bpy.types.Object | None) -> bpy.types.Collection:
    from .building import MODULE_RECORD, modular

    built = modular(_footprint(values["shape"], values["width"], values["depth"]), floors=values["floors"],
                    bay=values["bay"] or None, style=values["style"], roof=values["roof"], seed=values["seed"], name=name)
    roof = min(built.objects, key=lambda obj: obj.session_uid)
    shared = cast(bpy.types.Mesh, roof.data)
    mesh = cast(bpy.types.Mesh, shared.copy())  # it stands for the whole building: its own, on the ground
    del mesh[MODULE_RECORD]
    mesh.transform(roof.matrix_basis)
    roof.data, roof.matrix_basis = mesh, Matrix()
    if shared.users == 0:
        bpy.data.meshes.remove(shared)
    return built


def _kit(values: Values, name: str, _on: bpy.types.Object | None) -> bpy.types.Collection:
    from .building import pieces

    return pieces(values["style"], bay=values["bay"] or None, seed=values["seed"], name=name)


def _in_time(build: Callable[[Values, str, bpy.types.Object | None], bpy.types.Object]
             ) -> Callable[[Values, str, bpy.types.Object | None], bpy.types.Collection]:
    """A builder of a building that also lets it fall into ruin and be grown over, by its settings of ``_YEARS``."""
    def built(values: Values, name: str, on: bpy.types.Object | None) -> bpy.types.Collection:
        obj = build(values, name, on)
        home = bpy.data.collections.new(name)
        for holder in list(obj.users_collection):
            holder.objects.unlink(obj)
        home.objects.link(obj)
        if values["ruin"] > 0.0 or values["overgrown"] > 0.0:
            from .landmarks._down import come_down

            before = cast(bpy.types.Mesh, obj.data)
            mesh, about = come_down(name, before, values["ruin"], values["overgrown"], values["seed"], home)
            obj.data = mesh
            bpy.data.meshes.remove(before)
            for each in about:
                each.parent = obj
        return home

    return built


def _landmark(values: Values, name: str, _on: bpy.types.Object | None) -> bpy.types.Collection:
    from .landmarks import build

    made = build(values["kind"], size=values["size"], ruin=values["ruin"], overgrown=values["overgrown"], seed=values["seed"],
                 name=name)
    bpy.context.collection.children.link(made)
    return made


def _roof(values: Values, name: str, _on: bpy.types.Object | None) -> bpy.types.Object:
    from . import shapes

    x, y = 0.5 * values["width"], 0.5 * values["depth"]
    kind = values["kind"]
    outline = [(-x, -y), (x, -y), (x, y), (-x, y)]
    extra: dict[str, Any] = {"eave_curve": values["curve"], "tiers": 1}
    if kind == "PAGODA":  # it stands on a regular polygon
        side = min(x, y)
        outline = [(-side, -side), (side, -side), (side, side), (-side, side)]
        extra["tiers"] = values["tiers"]
    made = shapes.roof(outline, kind=kind, pitch=35.0 if kind == "MANSARD" else values["pitch"],
                       overhang=values["overhang"], thickness=values["thickness"], name=name, **extra)
    return _look(made, "AgentRoof", (0.3, 0.32, 0.36))


def _stairs(values: Values, name: str, _on: bpy.types.Object | None) -> bpy.types.Object:
    from . import shapes

    return _look(shapes.stairs(values["width"], values["height"], values["run"], steps=values["steps"] or None,
                               kind=values["kind"], inner_radius=values["inner_radius"], turn=values["turn"],
                               stringers=values["stringers"], name=name), "AgentCity_concrete", (0.62, 0.6, 0.57))


def _arch(values: Values, name: str, _on: bpy.types.Object | None) -> bpy.types.Object:
    from . import shapes

    width, height, band = values["width"], values["height"], values["band"]
    wall = (width + 2.0 * band, height + band) if values["wall"] else None
    return _look(shapes.arch(width, height, values["depth"], kind=values["kind"], thickness=None if wall else band,
                             wall=wall, segments=24, name=name), "AgentCity_pavement", (0.55, 0.54, 0.5))


# -- Nature ---------------------------------------------------------------------------------------


def _plant(values: Values, name: str, _on: bpy.types.Object | None) -> bpy.types.Object:
    import numpy as np

    from .landscape import plants

    kind = plants.KINDS[values["kind"]]
    obj = kind.model(name, values["seed"], bpy.context.collection)
    mesh = cast(bpy.types.Mesh, obj.data)
    co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    mesh.vertices.foreach_set("co", co * (kind.tall * values["size"] / float(co[2::3].max())))
    mesh.update()
    return obj


def _formation(values: Values, name: str, _on: bpy.types.Object | None) -> bpy.types.Collection:
    from .geology._ground import ground_of
    from .geology.build import gather

    return gather(values["kind"], name, size=values["size"], stone=values["stone"], weathered=values["weathered"],
                  grown=values["grown"], detail=values["detail"], seed=values["seed"], under=ground_of(AGAIN.get()))


def _rock(values: Values, name: str, _on: bpy.types.Object | None) -> bpy.types.Object:
    from . import rocks
    from .landscape import plants

    obj = rocks.rock(values["kind"], size=(values["width"], values["depth"], values["height"]),
                     facets=values["facets"], chisel=values["chisel"], seed=values["seed"], name=name)
    cast(bpy.types.Mesh, obj.data).materials.append(plants.stone())
    return obj


# -- Along a curve --------------------------------------------------------------------------------


def _path(on: bpy.types.Object | None) -> bpy.types.Object:
    assert on is not None  # ``needs`` saw to it
    return on


def _railing(values: Values, name: str, on: bpy.types.Object | None) -> bpy.types.Object:
    from . import shapes

    return _look(shapes.railing(_path(on), height=values["height"], post_spacing=values["spacing"],
                                post_size=values["post"], balusters=values["balusters"], name=name),
                 "AgentCity_metal", (0.25, 0.27, 0.3))


def _bridge(values: Values, name: str, on: bpy.types.Object | None) -> bpy.types.Object:
    from . import city

    return city.bridge(_path(on), width=values["width"], deck=values["deck"], supports_every=values["supports"],
                       railing=values["railing"], name=name)


def _track(values: Values, name: str, on: bpy.types.Object | None) -> bpy.types.Object:
    from . import city

    return city.rail(_path(on), gauge=values["gauge"], sleeper_spacing=values["spacing"], ballast=values["ballast"],
                     name=name)


def _tube(values: Values, name: str, on: bpy.types.Object | None) -> bpy.types.Object:
    from . import shapes

    return shapes.tube(_path(on), values["radius"], sides=values["sides"], name=name)


# -- Characters -----------------------------------------------------------------------------------


def _character(values: Values, name: str, _on: bpy.types.Object | None) -> bpy.types.Object:
    from .hero import base_character, looks, measure, proportions, sliders
    from .rig import add_anime_shapes, add_arkit_shapes

    drawn = values["style"] == "ANIME"
    body = bpy.data.objects[base_character(name=name, height=values["height"], style=values["style"],
                                           eye_color=values["eyes"] if drawn else None)["mesh"]]
    _ = sliders.build(body)
    if drawn and values["expressions"]:
        _ = add_arkit_shapes(body)
        _ = add_anime_shapes(body)
    if abs(measure(body)["heads_tall"] - values["heads"]) > 0.05:
        _ = proportions.set(body, heads_tall=values["heads"])
        if values["heads"] < 5.0:  # a small figure's torso is plain
            _ = sliders.set(body, {"build_chest_low": min(1.0, (5.0 - values["heads"]) / 1.5)})
    _ = looks.shade(body, skin=values["skin"])
    _hide_outline(body)
    return body


def _animal(values: Values, name: str, _on: bpy.types.Object | None) -> bpy.types.Object:
    from . import animal

    kind = values["kind"]
    skin = animal.body(kind, height=animal.KINDS[kind].height * values["size"], name=name,
                       colour=None if values["natural"] else values["colour"])
    skeleton = bpy.data.objects[animal.rig(skin, kind)["armature"]]
    if values["gait"] != "STILL":
        _ = animal.gait(skeleton, values["gait"])
    return skin


def _worn(body: bpy.types.Object) -> list[str]:
    """The garments a character has on already."""
    rig = body.parent
    return [] if rig is None else [obj.name for obj in rig.children if obj.get(GARMENT) == 1 and obj.users_scene]


def _garment(values: Values, name: str, on: bpy.types.Object | None) -> bpy.types.Object:
    from .hero import outfit

    body = _path(on)
    kind = str(values["kind"]).lower()
    call: dict[str, Any] = {"template": kind, "name": name, "length_scale": values["length"], "fabric": values["fabric"],
                            "over": _worn(body), "ease": values["ease"]}
    if kind == "skirt":
        call["flare"] = values["flare"]
    made = bpy.data.objects[outfit.fit(body, {"garments": [call]})["objects"][0]]
    made[GARMENT] = 1
    cast(bpy.types.Mesh, made.data).shade_smooth()
    return made


def _toon(obj: bpy.types.Object, values: Values, _on: bpy.types.Object | None) -> None:
    from . import toon

    colour = (*values["colour"], 1.0)
    _ = toon.setup(obj, base_color=colour, outline_width=0.0012)
    for material in cast(bpy.types.Mesh, obj.data).materials:
        if material is not None:
            material.diffuse_color = cast(Any, colour)
    if "agent_create" not in obj:  # just made: afterwards it is as you left it
        _hide_outline(obj)


def _sewn(obj: bpy.types.Object, values: Values, on: bpy.types.Object | None) -> None:
    """Shade clothes as cloth."""
    from . import toon
    from .hero.looks import look

    _toon(obj, values, on)
    _ = toon.setup(obj, toon.settings_of(obj), **look("CLOTH", values["colour"]))


def _hide_outline(obj: bpy.types.Object) -> None:
    """Keep the toon outline for renders: in a Solid view its shell hides the surface."""
    from .toon import outline_modifier

    shell = outline_modifier(obj)
    if shell is not None:
        shell.show_viewport = False


def _hair(values: Values, name: str, on: bpy.types.Object | None) -> bpy.types.Object:
    from .hairstyle import build

    return build(_path(on), name=name, **{key: value for key, value in values.items() if key not in ("colour", "shine")})


def _wear(obj: bpy.types.Object, values: Values, on: bpy.types.Object | None) -> None:
    """Fix the hair to the head's bone, and give it its colour, its ring of light and its shadow on the face."""
    from .hero import looks
    from .skin import attach

    body = _path(on)
    rig = body.parent
    if rig is not None and rig.type == 'ARMATURE' and not any(
            isinstance(m, bpy.types.ArmatureModifier) for m in obj.modifiers):
        _ = attach(obj, rig)
    _toon(obj, values, on)
    looks.hair(obj, body, color=values["colour"], shine=values["shine"])
    _ = looks.fringe_shadow(body)


#: Every kind of thing there is to make, by name.
THINGS: dict[str, Thing] = {
    "TOWN": Thing("Town", "Streets, houses, trees and lamps", 'HOME', (
        Setting("layout", "Streets", "GRID", choices=_LAYOUTS,
                note="How the streets run: square, wandering, round a middle, or winding"),
        Setting("districts", "Districts", "NONE", choices=("NONE", *_PLANS),
                note="What its parts are: a market, shops, homes, villas, works, parks, fields. The settings of the "
                     "houses are then those of the homes"),
        Setting("length", "Length", 240.0, 80.0, 2000.0, 1000.0, metres=True),
        Setting("depth", "Depth", 200.0, 80.0, 2000.0, 1000.0, metres=True),
        Setting("block_length", "Block Length", 80.0, 30.0, 400.0, 200.0, metres=True, note="From street to street"),
        Setting("block_depth", "Block Depth", 60.0, 30.0, 400.0, 200.0, metres=True, note="From street to street"),
        Setting("style", "Style", "VICTORIAN", choices=(*_STYLES, "MIXED"), styles=True),
        Setting("floors_least", "Fewest Floors", 2, 1, 40, 12),
        Setting("floors_most", "Most Floors", 4, 1, 40, 12),
        Setting("frontage", "Lot Width", 12.0, 6.0, 60.0, 30.0, metres=True, note="How wide the houses' lots are"),
        Setting("gap", "Gap Between", 0.0, 0.0, 20.0, 10.0, metres=True, note="0 builds the houses wall to wall"),
        Setting("setback", "Front Garden", 0.0, 0.0, 20.0, 10.0, metres=True),
        Setting("variety", "Different Houses", 12, 1, 64, 24, note="More take longer to build"),
        Setting("tree", "Street Trees", "OAK", choices=("NONE", *_TREES)),
        Setting("greenery", "How Many", 0.5, 0.0, 1.0, only={"tree": _TREES}),
        Setting("lamps", "Street Lamps", True), Setting("markings", "Road Markings", True, note="Lines painted on the streets"),
        _SEED), _town, slow=True, keeps=_town_keeps),
    "BUILDING": Thing("Building", "One building with doors, windows and a roof", 'MOD_BUILD', (
        Setting("style", "Style", "VICTORIAN", choices=_STYLES, styles=True),
        Setting("shape", "Shape", "RECTANGLE", choices=("RECTANGLE", "L", "T")),
        Setting("width", "Width", 14.0, 6.0, 200.0, 60.0, metres=True),
        Setting("depth", "Depth", 10.0, 6.0, 200.0, 60.0, metres=True),
        Setting("floors", "Floors", 3, 1, 100, 20),
        Setting("roof", "Roof", "HIP", choices=_ROOFS, note="A mansard needs a rectangle"), _SEED, *_YEARS),
        _in_time(_building), loose=True),
    "MODULAR_BUILDING": Thing("Modular Building", "A building of wall pieces it shares with the others: little memory, and "
                              "changing one piece changes it everywhere", 'MOD_ARRAY', (
        Setting("style", "Style", "VICTORIAN", choices=_STYLES, styles=True),
        Setting("shape", "Shape", "RECTANGLE", choices=("RECTANGLE", "L", "T")),
        Setting("width", "Width", 15.0, 6.0, 200.0, 60.0, metres=True, note="Fitted to whole bays"),
        Setting("depth", "Depth", 9.0, 6.0, 200.0, 60.0, metres=True, note="Fitted to whole bays"),
        Setting("floors", "Floors", 4, 1, 100, 20),
        Setting("bay", "Bay Width", 0.0, 0.0, 12.0, 6.0, metres=True, note="How wide the pieces are; 0 is the style's own"),
        Setting("roof", "Roof", "HIP", choices=_ROOFS, note="A mansard needs a rectangle"), _SEED), _modular),
    "BUILDING_KIT": Thing("Building Kit", "The wall pieces of a style side by side, to change or to export", 'ASSET_MANAGER', (
        Setting("style", "Style", "VICTORIAN", choices=_STYLES, styles=True),
        Setting("bay", "Bay Width", 0.0, 0.0, 12.0, 6.0, metres=True, note="How wide the pieces are; 0 is the style's own"),
        Setting("seed", "Seed", 0, 0, 1_000_000, 100, note="Picks among a style's colours, as for a building")), _kit),
    "LANDMARK": Thing("Landmark", "A castle, a temple, a lighthouse and more, whole or in ruins", 'WORLD', (
        Setting("kind", "Landmark", "WATCHTOWER", choices=_LANDMARKS),
        Setting("size", "Size", 1.0, 0.1, 10.0, 3.0, note="Times its own size"), *_YEARS, _SEED), _landmark, named="kind"),
    "ROOM": Thing("Furnished Room", "A kitchen, tavern, bedroom and more, with its furniture and lamps", 'HOME', (
        Setting("kind", "Room", "LIVING_ROOM", choices=_ROOMS),
        Setting("style", "Style", "AUTO", choices=("AUTO", *_FURNISHINGS), note="Automatic is what suits the room"),
        Setting("width", "Width", 0.0, 0.0, 40.0, 14.0, metres=True, note="Inside; 0 is the usual size of such a room"),
        Setting("depth", "Depth", 0.0, 0.0, 40.0, 14.0, metres=True, note="Inside; 0 is the usual size of such a room"),
        Setting("height", "Height", 0.0, 0.0, 12.0, 5.0, metres=True, note="To the ceiling; 0 is the usual height"),
        Setting("windows", "Windows", 2, 0, 40, 8, note="As many of them as the walls have room for"),
        Setting("things", "Things Lying About", 1.0, 0.0, 2.0), *_ROOM_SETTINGS,
        Setting("doors_open", "Door Open", 0.0, 0.0, 170.0, 110.0, note="Degrees"), _SEED), _room, named="kind"),
    "HOME": Thing("Furnished Home", "Living room, kitchen, bedrooms and bathroom round a hall", 'HOME', (
        Setting("style", "Style", "MODERN", choices=_FURNISHINGS),
        Setting("width", "Width", 12.0, 6.0, 60.0, 24.0, metres=True, note="Outside; more rooms need more of it"),
        Setting("depth", "Depth", 9.5, 6.9, 40.0, 16.0, metres=True, note="Outside"),
        Setting("height", "Height", 2.6, 2.3, 6.0, 4.0, metres=True, note="To the ceiling"),
        Setting("bedrooms", "Bedrooms", 2, 1, 8, 5, note="More than three bring a second bathroom"),
        Setting("dining", "Dining Room", False), Setting("study", "Study", False),
        Setting("things", "Things Lying About", 1.0, 0.0, 2.0), *_ROOM_SETTINGS,
        Setting("doors_open", "Doors Open", 45.0, 0.0, 170.0, 110.0, note="Degrees"), _SEED), _home, slow=True),
    "FURNITURE": Thing("Furniture", "A sofa, a bed, a stove, a candle: one piece", 'ASSET_MANAGER', (
        Setting("kind", "Piece", "ARMCHAIR", choices=_PIECES),
        Setting("style", "Style", "MODERN", choices=_FURNISHINGS),
        Setting("lamps", "Lamps Lit", True, note="Lamps are real lights"), _SEED), _furniture, named="kind",
                       loose=True),
    "ROOF": Thing("Roof", "A roof to put on walls of your own", 'TRIA_UP', (
        Setting("kind", "Kind", "GABLE", choices=("GABLE", "HIP", "MANSARD", "PAGODA")),
        Setting("width", "Width", 8.0, 1.0, 200.0, 40.0, metres=True),
        Setting("depth", "Depth", 6.0, 1.0, 200.0, 40.0, metres=True),
        Setting("pitch", "Pitch", 35.0, 5.0, 75.0, note="Degrees", only={"kind": ("GABLE", "HIP", "PAGODA")}),
        Setting("overhang", "Overhang", 0.4, 0.0, 5.0, 2.0, metres=True),
        Setting("thickness", "Thickness", 0.15, 0.02, 2.0, 0.5, metres=True),
        Setting("curve", "Lifted Corners", 0.0, 0.0, 1.0),
        Setting("tiers", "Tiers", 3, 1, 12, only={"kind": ("PAGODA",)})), _roof),
    "STAIRS": Thing("Stairs", "A straight flight or a spiral", 'NLA_PUSHDOWN', (
        Setting("kind", "Kind", "STRAIGHT", choices=("STRAIGHT", "SPIRAL")),
        Setting("width", "Width", 1.2, 0.3, 50.0, 6.0, metres=True),
        Setting("height", "Height", 3.0, 0.2, 100.0, 12.0, metres=True),
        Setting("run", "Length", 4.5, 0.3, 200.0, 20.0, metres=True, only={"kind": ("STRAIGHT",)}),
        Setting("steps", "Steps", 0, 0, 300, 60, note="0 picks as many as are easy to climb"),
        Setting("inner_radius", "Middle", 0.3, 0.05, 20.0, 3.0, metres=True, only={"kind": ("SPIRAL",)},
                note="How far the steps keep from the middle"),
        Setting("turn", "Turn", 360.0, 45.0, 3600.0, 1080.0, note="Degrees", only={"kind": ("SPIRAL",)}),
        Setting("stringers", "Side Boards", True)), _stairs),
    "ARCH": Thing("Arch", "An arch, or a wall with an arched opening", 'SPHERECURVE', (
        Setting("kind", "Kind", "ROUND", choices=("ROUND", "POINTED", "SEGMENTAL", "OGEE", "FLAT")),
        Setting("width", "Opening Width", 2.0, 0.3, 50.0, 10.0, metres=True),
        Setting("height", "Opening Height", 3.0, 0.3, 50.0, 12.0, metres=True),
        Setting("depth", "Depth", 0.5, 0.02, 50.0, 4.0, metres=True),
        Setting("band", "Thickness", 0.3, 0.02, 10.0, 2.0, metres=True, note="Of the stone round the opening"),
        Setting("wall", "Square Wall", False, note="A wall round the opening, not a band that follows it")), _arch),
    "TREE": Thing("Plant", "A tree, bush, fern, cactus, giant mushroom or crystal", 'OUTLINER_OB_CURVES', (
        Setting("kind", "Kind", "OAK", choices=_PLANTS),
        Setting("size", "Size", 1.0, 0.05, 20.0, 3.0, note="1 is the kind's own height"), _SEED), _plant),
    "ROCK": Thing("Rock", "A boulder, cliff or slab", 'MESH_ICOSPHERE', (
        Setting("kind", "Kind", "BOULDER", choices=("BOULDER", "CLIFF", "SLAB")),
        Setting("width", "Width", 1.6, 0.02, 1000.0, 10.0, metres=True),
        Setting("depth", "Depth", 1.3, 0.02, 1000.0, 10.0, metres=True),
        Setting("height", "Height", 1.0, 0.02, 1000.0, 10.0, metres=True),
        Setting("facets", "Faces", 24, 4, 256, 80),
        Setting("chisel", "Roughness", 0.35, 0.0, 1.0, note="How deep the cuts go"), _SEED), _rock),
    "FORMATION": Thing("Rock Formation", "A natural arch, hoodoos, a butte, basalt columns, a sea stack and more", 'RNDCURVE', (
        Setting("kind", "Formation", "ARCH", choices=_FORMATIONS),
        Setting("size", "Size", 1.0, 0.1, 10.0, 3.0, note="Times its own size"),
        Setting("stone", "Stone", "AUTO", choices=("AUTO", *_STONES, "LAND"),
                note="Automatic is what the kind is usually of; Land is the landscape's own rock"),
        Setting("weathered", "Weathered", 0.5, 0.0, 1.0, note="Soft beds worn back, joints open, edges round"),
        Setting("grown", "Overgrown", 0.0, 0.0, 1.0, note="Grass, ferns and bushes on its tops and ledges"),
        Setting("detail", "Detail", 1.0, 0.1, 4.0, 2.0, note="At 2 it has near twice the faces"), _SEED),
        _formation, slow=True, named="kind", loose=True),
    "RAILING": Thing("Railing", "Along a curve you draw", 'SNAP_GRID', (
        Setting("height", "Height", 1.0, 0.1, 20.0, 3.0, metres=True),
        Setting("spacing", "Post Spacing", 1.2, 0.1, 50.0, 5.0, metres=True),
        Setting("post", "Post Width", 0.06, 0.01, 2.0, 0.3, metres=True),
        Setting("balusters", "Bars Between", 6, 0, 100, 20)), _railing, needs="PATH",
        path=((-3.0, 0.0, 0.0), (0.0, 0.8, 0.0), (3.0, 0.0, 0.0))),
    "BRIDGE": Thing("Bridge", "Along a curve you draw", 'MOD_ARRAY', (
        Setting("width", "Width", 8.0, 0.5, 100.0, 30.0, metres=True),
        Setting("deck", "Deck Depth", 0.6, 0.05, 10.0, 3.0, metres=True),
        Setting("supports", "Pier Spacing", 15.0, 1.0, 500.0, 60.0, metres=True),
        Setting("railing", "Railings", True)), _bridge, needs="PATH",
        path=((-25.0, 0.0, 2.0), (0.0, 0.0, 6.0), (25.0, 0.0, 2.0))),
    "TRACK": Thing("Railway", "Rails and sleepers along a curve you draw", 'TRACKING', (
        Setting("gauge", "Gauge", 1.435, 0.2, 5.0, 3.0, metres=True, note="Between the rails"),
        Setting("spacing", "Sleeper Spacing", 0.6, 0.26, 5.0, 2.0, metres=True),
        Setting("ballast", "Gravel Bed", True)), _track, needs="PATH",
        path=((-20.0, 0.0, 0.5), (0.0, 5.0, 0.5), (20.0, 0.0, 0.5))),
    "TUBE": Thing("Pipe", "A pipe, rope or cable along a curve you draw", 'IPO_EASE_IN_OUT', (
        Setting("radius", "Radius", 0.05, 0.0005, 50.0, 1.0, metres=True),
        Setting("sides", "Sides", 16, 3, 256, 48)), _tube, needs="PATH",
        path=((-1.5, 0.0, 0.5), (0.0, 0.4, 1.0), (1.5, 0.0, 0.5))),
    "CHARACTER": Thing("Character", "A person with a skeleton, and sliders for face and body", 'OUTLINER_OB_ARMATURE', (
        Setting("height", "Height", 1.65, 0.3, 10.0, 2.5, metres=True),
        Setting("heads", "Heads Tall", 5.8, 2.0, 10.0, 8.0,
                note="How many of its heads it is tall: a chibi is 2 to 3, most figures 5.5 to 7, a hero 8"),
        Setting("style", "Head", "ANIME", choices=("ANIME", "BASE"),
                note="ANIME is drawn, with eyes, lashes and brows; BASE is a plain stylized one without eyes"),
        Setting("skin", "Skin", (0.93, 0.68, 0.56)),
        Setting("eyes", "Eyes", (0.10, 0.34, 0.80), only={"style": ("ANIME",)}),
        Setting("expressions", "Expressions", False, only={"style": ("ANIME",)},
                note="Shape keys for the face: 52 for face capture and speech, 16 drawn ones")),
        _character, slow=True, fixed=True,
        undoes=True),
    "ANIMAL": Thing("Animal", "A dog, cat, horse, cow, deer or bear with a skeleton, that walks and runs", 'MONKEY', (
        Setting("kind", "Kind", "DOG", choices=_ANIMALS),
        Setting("size", "Size", 1.0, 0.05, 20.0, 3.0, note="1 is usual for its kind"),
        Setting("gait", "Moving", "STAND", choices=("STILL", "STAND", "WALK", "TROT", "PACE", "CANTER", "GALLOP"),
                note="Still leaves it to pose; the others play a loop"),
        Setting("natural", "Natural Colours", True),
        Setting("colour", "Colour", (0.26, 0.13, 0.05), only={"natural": (False,)})), _animal, slow=True, fixed=True),
    "HAIR": Thing("Hair", "Goes on the selected character", 'CURVES', (
        Setting("style", "Style", "LOOSE", choices=_HAIRSTYLES),
        Setting("length", "Length", 0.42, 0.12, 2.0, 1.2, metres=True, note="From the crown to the tips"),
        Setting("tie", "Tied", 0.6, 0.0, 1.0, only={"style": ("PONYTAIL", "TWIN_TAILS", "BUN")},
                note="0 at the nape, 1 near the crown"),
        Setting("bangs", "Fringe", "FULL", choices=_BANGS),
        Setting("fringe", "Fringe Length", 0.7, 0.0, 1.0, only={"bangs": ("FULL", "PARTED", "SWEPT")},
                note="1 hangs over the eyes"),
        Setting("sides", "Side Locks", 0.5, 0.0, 1.0, only={"bangs": ("FULL", "PARTED", "SWEPT")},
                note="In front of the ears; 0 leaves them out"),
        Setting("ahoge", "Standing Lock", 0.0, 0.0, 1.0, note="At the crown"),
        Setting("wave", "Waves", 0.25, 0.0, 1.0),
        Setting("curl", "Turned Tips", 0.0, -1.0, 1.0, note="Below 0 inward, above it outward"),
        Setting("spread", "Volume", 0.3, 0.0, 1.0),
        Setting("clump", "Clumps", 0.7, 0.0, 1.0, note="How closely neighbouring locks meet at their tips"),
        Setting("wisps", "Wisps", 0.4, 0.0, 1.0, note="Fine strands that stand off"),
        Setting("locks", "Locks", 90, 20, 600, 250),
        Setting("thickness", "Lock Width", 1.0, 0.3, 3.0),
        Setting("shine", "Shine", 0.5, 0.0, 1.0, note="The ring of light round the hair"),
        Setting("colour", "Colour", (0.18, 0.08, 0.04)), _SEED), _hair, _wear, needs="CHARACTER"),
    "GARMENT": Thing("Clothes", "Sewn and draped on the selected character", 'MOD_CLOTH', (
        Setting("kind", "Kind", "SKIRT", choices=("SKIRT", "TOP", "PANTS")),
        Setting("length", "Length", 1.0, 0.3, 1.8, note="1 is a skirt to the knee, a top to the waist, trousers to "
                                                         "the ankle"),
        Setting("flare", "Flare", 0.4, 0.0, 3.0, 1.5, only={"kind": ("SKIRT",)}),
        Setting("ease", "Looseness", 0.06, 0.0, 0.6, 0.3, metres=True),
        Setting("fabric", "Fabric", "cotton", choices=_FABRICS),
        Setting("colour", "Colour", (0.16, 0.24, 0.5))), _garment, _sewn, needs="CHARACTER", slow=True, undoes=True),
}
