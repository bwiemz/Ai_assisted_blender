# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false, reportOptionalSubscript=false

"""
Materials with a few settings that can be changed at any time: worn metal, mossy stone, wet wood, bricks,
cloth, or a photo of a surface made to repeat. What the Materials panel's sliders move.

``KINDS`` is the table of what there is, ``WEATHER`` what lies over any of them (dirt, dust, moss, water, snow)
and ``READY`` ones with their settings chosen. They are made of nodes and need neither pictures nor UV maps:
patterns run through the object in metres, whatever its scale. Wear looks for the object's edges, dirt for its
hollows, moss and snow for what faces up, in Cycles and in EEVEE. A setting is an input of the material's nodes,
so it can be keyframed, and changed in the Shader Editor too.

Typical use::

    made = agent.materials.make("MOSSY_STONE", on=rock)
    agent.materials.change(made["material"], {"moss": 0.8, "wet": 0.3})
    agent.materials.make("METAL", {"metal": "COPPER", "tarnish": 0.4}, on=[pot, pan])
    agent.materials.from_photo("/photos/wall.jpg", width=2.0, on=wall)
    agent.materials.to_pictures(rock, out_dir="//textures")   # for a game engine
"""

from __future__ import annotations

__all__ = ("COMMON", "KINDS", "READY", "RECORD", "WEATHER", "change", "describe", "from_photo", "is_made", "make",
           "put",
           "settings", "to_pictures")

import json
from collections.abc import Iterable, Mapping, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any, cast

import bpy

from .._materials import (
    COMMON,
    EDGES,
    KINDS,
    LOOK,
    PLACE,
    READY,
    RECORD,
    RELIEF,
    WEATHER,
    all_settings,
    read_record,
    socket_of,
    value_of,
)
from .._numbers import number, shown, whole
from .._result import returns
from .._settings import checked
from .._things import Value
from ..landscape._make import Nodes, all_or_nothing
from ..schema import suggest
from ._kinds import SWITCHES, kind_group
from ._nodes import CHANNELS, HOLLOWS, LAYERS, helper

#: The names of the node with the water's normal in a material, and of its shader.
_FILM, _SHADER = "Film", "Principled BSDF"
_PICTURES = {"Picture": "Photo", "Picture Height": "Photo Height"}
#: Kinds each object has its own piece of.
_OWN = frozenset(("METAL", "PAINTED_METAL", "WOOD", "STONE", "MARBLE", "CONCRETE", "PLASTIC", "LEATHER", "ICE",
                  "GLASS"))
#: Objects materials go on.
_TYPES = frozenset(("MESH", "CURVE", "SURFACE", "META", "FONT", "CURVES", "POINTCLOUD"))


# -- Settings --------------------------------------------------------------------------------------


def _kind(kind: object) -> tuple[str, dict[str, Value]]:
    """A kind and the settings a ready one has chosen."""
    if isinstance(kind, str) and kind in READY:
        ready = READY[kind]
        return ready.kind, dict(ready.settings)
    if isinstance(kind, str) and kind in KINDS:
        return kind, {}
    known = [*READY, *KINDS]
    raise ValueError(f"kind: unknown {shown(kind)}{suggest(str(kind), known)}; ready: {', '.join(READY)}; kinds: "
                     f"{', '.join(KINDS)}")


def _given(kind: str, given: Mapping[str, object] | None) -> dict[str, Value]:
    """The settings given, checked, and before them what their choices stand for."""
    if given is None:
        return {}
    if not isinstance(cast(object, given), Mapping):
        raise TypeError(f"settings must be a dict of setting -> value, not {shown(given)}")
    known = {setting.key: setting for setting in all_settings(kind)}
    values: dict[str, Value] = {}
    for key, value in given.items():
        if key not in known:
            raise ValueError(f"{kind} has no setting {shown(key)}{suggest(str(key), known)}; it has {', '.join(known)}")
        values[key] = checked(kind, known[key], value)
    stood: dict[str, Value] = {}
    for key, choices in KINDS[kind].sets.items():
        if key in values:
            stood.update(choices[cast("str", values[key])])
    return {**stood, **values}


@returns(dynamic=True)
def describe(kind: str | None = None) -> dict[str, Any]:
    """
    What there is: ``kinds``: kind -> ``label``, ``note`` and its own ``settings``, with ``default``, ``low``,
    ``high``, ``choices`` and ``note`` where they have them; ``every``: the settings each kind has besides (size,
    relief, seed and the weather); ``ready``: ready one -> its ``kind`` and what it has chosen.

    :param kind: One kind, or one ready one, only.
    :raises ValueError: For an unknown kind.
    """
    def told(settings: Iterable[Any]) -> dict[str, Any]:
        return {setting.key: {"default": setting.default, **{key: value for key, value in (
            ("low", setting.low), ("high", setting.high), ("choices", list(setting.choices)), ("note", setting.note))
            if value not in (None, [], "")}} for setting in settings}

    chosen = dict(KINDS) if kind is None else {_kind(kind)[0]: KINDS[_kind(kind)[0]]}
    return {"kinds": {name: {"label": entry.label, "note": entry.note, "settings": told(entry.settings)}
                      for name, entry in chosen.items()},
            "every": told((*COMMON, *WEATHER)),
            "ready": {name: {"kind": ready.kind, "settings": dict(ready.settings)} for name, ready in READY.items()
                      if ready.kind in chosen and (kind is None or kind in KINDS or kind == name)}}


def is_made(material: bpy.types.Material | None) -> bool:
    """Whether a material was made here, and still has the nodes its settings are in."""
    return read_record(material) is not None


def _material(material: object) -> tuple[bpy.types.Material, dict[str, Any]]:
    found = bpy.data.materials.get(material) if isinstance(material, str) else material
    if not isinstance(found, bpy.types.Material):
        names = [entry.name for entry in bpy.data.materials]
        raise ValueError(f"material: no material {shown(material)}{suggest(str(material), names)}")  # noqa: TRY004
    record = read_record(found)
    if record is None:
        made = [entry.name for entry in bpy.data.materials if is_made(entry)]
        raise ValueError(f"material: {found.name!r} was not made by agent.materials, or its nodes are gone; made by "
                         f"it: {', '.join(made[:20]) or 'none yet'}")
    if found.library is not None:
        raise ValueError(f"material: {found.name!r} is linked from another file")
    return found, record


@returns(dynamic=True)
def settings(material: bpy.types.Material | str) -> dict[str, Any]:
    """
    A material's settings as they are now.

    :raises ValueError: For one that was not made here.
    """
    found, record = _material(material)
    return {setting.key: value_of(found, record, setting) for setting in all_settings(record["kind"])}


# -- Making ----------------------------------------------------------------------------------------


def _wire(material: bpy.types.Material, record: dict[str, Any]) -> None:
    """
    Link what the settings need: a layer of weather only where there is some, and the edges and hollows, which cost
    the most, only where something asks for them. Links of nodes that are not ours stay.
    """
    tree: Any = material.node_tree
    nodes = tree.nodes
    active = [key for key in LAYERS if nodes[key].inputs["Amount"].default_value > 0.0]
    kind = KINDS[record["kind"]]
    worn = next((setting for setting in kind.settings if setting.key == "worn"), None)
    edges = EDGES in nodes and worn is not None and nodes[LOOK].inputs[worn.label].default_value > 0.0
    state = [*active, *([EDGES] if edges else [])]
    if record.get("linked") == state:
        return
    hollows = {"dirt", "moss"} & set(active)
    chain = [LOOK, *active]
    wanted: dict[tuple[str, str], tuple[str, str]] = {}
    for before, after in pairwise(chain):
        for channel in CHANNELS:
            if channel in nodes[before].outputs:
                wanted[after, channel] = (before, channel)
        wanted[after, "Point"], wanted[after, "Up"] = (PLACE, "Point"), (PLACE, "Up")
        if after in ("dirt", "moss"):
            wanted[after, "Hollows"] = (HOLLOWS, "Hollows")
    if hollows:
        wanted[HOLLOWS, "Size"] = (PLACE, "Size")
    if edges:
        wanted[LOOK, "Edges"] = (EDGES, "Edges")
    last = chain[-1]
    wanted[_SHADER, "Base Color"], wanted[_SHADER, "Coat Weight"] = (last, "Color"), (last, "Coat")
    wanted[_SHADER, "Roughness"], wanted[_SHADER, "Metallic"] = (last, "Roughness"), (last, "Metallic")
    wanted[RELIEF, "Value"] = (last, "Height")
    for name in (socket.name for socket in nodes[LOOK].outputs):
        if name not in CHANNELS:
            # What lies over it hides its glow, its fuzz and what is seen through it.
            cut = f"Bare {name}"
            if last != LOOK and cut in nodes:
                wanted[cut, "Value"], wanted[_SHADER, name] = (last, "Cover"), (cut, "Result")
            else:
                wanted[_SHADER, name] = (LOOK, name)
    ours = {LOOK, *LAYERS, EDGES, HOLLOWS, RELIEF, _SHADER} | {node.name for node in nodes
                                                               if node.name.startswith("Bare ")}
    made = {(PLACE, "Point"), (PLACE, "Flat")}
    for link in list(tree.links):
        source, target = (link.from_node.name, link.from_socket.name), (link.to_node.name, link.to_socket.name)
        if target[0] in ours and source[0] in ours | {PLACE} and wanted.get(target) != source and not (
                target[0] == LOOK and source in made):
            tree.links.remove(link)
    for (name, socket), (source, output) in wanted.items():
        into = nodes[name].inputs[socket]
        if not (into.is_linked and into.links[0].from_node.name == source and into.links[0].from_socket.name == output):
            _ = tree.links.new(nodes[source].outputs[output], into)
    record["linked"] = state


def _build(kind: str, name: str, photo: Mapping[str, bpy.types.Image] | None) -> bpy.types.Material:
    """A new material of a kind, with every setting at its default and nothing linked but the shader."""
    material = bpy.data.materials.new(name)
    tree = material.node_tree
    assert tree is not None
    tree.nodes.clear()
    nodes = Nodes(tree)

    def put_in(node: Any, title: str, x: float, y: float) -> Any:
        node.name, node.location = title, (x, y)
        node.label = node.label or title.title()
        return node

    place = put_in(nodes.add("ShaderNodeGroup", node_tree=helper(PLACE)), PLACE, -900.0, 0.0)
    place.inputs["Each Its Own"].default_value = float(kind in _OWN)
    look = nodes.add("ShaderNodeGroup", node_tree=kind_group(kind), width=240.0, label=KINDS[kind].label)
    _ = put_in(look, LOOK, -600.0, 0.0)
    for socket in ("Point", "Flat"):
        _ = tree.links.new(place.outputs[socket], look.inputs[socket])
    if any(setting.key == "edge" for setting in KINDS[kind].settings):
        _ = put_in(nodes.add("ShaderNodeGroup", node_tree=helper(EDGES)), EDGES, -900.0, -260.0)
    _ = put_in(nodes.add("ShaderNodeGroup", node_tree=helper(HOLLOWS)), HOLLOWS, -900.0, -420.0)
    for k, key in enumerate(LAYERS):
        _ = put_in(nodes.add("ShaderNodeGroup", node_tree=helper(key)), key, -300.0 + 200.0 * k, -40.0 * k)
    relief = put_in(nodes.add("ShaderNodeMath", {1: 1.0}, operation='MULTIPLY'), RELIEF, 750.0, -300.0)
    bump = nodes.add("ShaderNodeBump", {"Height": relief.outputs[0], "Distance": place.outputs["Size"],
                                        "Strength": 1.0})
    _ = put_in(bump, "Bump", 950.0, -300.0)
    # Water evens out what is under it. A bump of its own would work out the whole relief once more.
    eased = nodes.add("ShaderNodeVectorMath", {0: bump.outputs[0], 1: (0.54, 0.54, 0.54),
                                               2: nodes.add("ShaderNodeNewGeometry").outputs["Normal"]},
                      operation='MULTIPLY_ADD')
    film = nodes.add("ShaderNodeVectorMath", {0: eased.outputs[0]}, operation='NORMALIZE')
    _ = put_in(film, _FILM, 950.0, -480.0)
    shader = nodes.add("ShaderNodeBsdfPrincipled", {"Normal": bump.outputs[0], "Coat Normal": film.outputs[0],
                                                    "Coat Roughness": 0.03})
    _ = put_in(shader, _SHADER, 1200.0, 0.0)
    _ = put_in(nodes.add("ShaderNodeOutputMaterial", {"Surface": shader.outputs[0]}), "Material Output", 1500.0, 0.0)
    for k, extra in enumerate(extra for extra in [socket.name for socket in look.outputs] if extra not in CHANNELS
                              and "Color" not in extra):
        bare = nodes.add("ShaderNodeMapRange", {"From Min": 1.0, "From Max": 0.0, "To Min": 0.0,
                                                "To Max": look.outputs[extra]}, label=f"Bare {extra}")
        _ = put_in(bare, f"Bare {extra}", 750.0, 200.0 + 260.0 * k)
    if photo is not None:
        across = nodes.add("ShaderNodeVectorMath", {0: place.outputs["Flat"]}, operation='DIVIDE')
        _ = put_in(across, "Photo Place", -900.0, 260.0)
        for k, (socket, title) in enumerate(_PICTURES.items()):
            picture = nodes.add("ShaderNodeTexImage", {"Vector": across.outputs[0]}, image=photo[socket],
                                interpolation='Cubic' if k else 'Linear')
            _ = put_in(picture, title, -900.0 - 300.0 * k, 520.0)
            _ = tree.links.new(picture.outputs["Color"], look.inputs[socket])
    if kind == "GLASS" or "Transmission Weight" in look.outputs:
        material.use_raytrace_refraction = True
    return material


def _set(material: bpy.types.Material, record: dict[str, Any], values: Mapping[str, Value]) -> None:
    """Give a material new values, link what they need, and show them in views without materials."""
    nodes: Any = material.node_tree.nodes
    for key, value in values.items():
        socket = socket_of(material, record["kind"], key)
        if socket is not None:
            new = (*value, 1.0) if isinstance(value, tuple) else value if isinstance(value, bool) else float(
                cast("float", value))
            if (tuple(socket.default_value) if isinstance(value, tuple) else socket.default_value) != new:
                socket.default_value = new
            continue
        record["choices"][key] = value
        if key == "laid":
            nodes[PLACE].inputs["By UV"].default_value = float(value == "UV")
        for name, item in SWITCHES.get(key, {}).get(cast("str", value), {}).items():
            nodes[LOOK].inputs[name].default_value = item
    if "Photo Place" in nodes and "width" in values:
        wide = cast("float", values["width"])
        nodes["Photo Place"].inputs[1].default_value = (wide, wide * record["aspect"], 1.0)
    _wire(material, record)
    material[RECORD] = json.dumps(record)
    look = nodes[LOOK].inputs
    named = {setting.key: setting.label for setting in KINDS[record["kind"]].settings}
    own = record.get("mean", KINDS[record["kind"]].colour)
    if "colour" in named:
        own = tuple(look[named["colour"]].default_value)[:3]
    snow = nodes["snow"].inputs["Amount"].default_value
    material.diffuse_color = (*(v + (0.85 - v) * snow for v in own), 0.35 if record["kind"] == "GLASS" else 1.0)
    material.roughness = look[named["roughness"]].default_value if "roughness" in named else 0.7
    material.metallic = 1.0 if record["kind"] == "METAL" else 0.0


def _objects(on: object) -> list[bpy.types.Object]:
    given = [on] if isinstance(on, str | bpy.types.Object) else on
    if not isinstance(given, Iterable):
        raise TypeError(f"on must be an object, or a list of them or their names, not {shown(on)}")
    chosen: list[bpy.types.Object] = []
    for item in given:
        obj = bpy.data.objects.get(item) if isinstance(item, str) else item
        if not isinstance(obj, bpy.types.Object):
            raise ValueError(f"on: no object {shown(item)}{suggest(str(item), [o.name for o in bpy.data.objects])}")  # noqa: TRY004
        if obj.type not in _TYPES or obj.data is None:
            raise ValueError(f"on: {obj.name!r} ({obj.type.lower()}) takes no material")
        if obj.data.library is not None:
            raise ValueError(f"on: {obj.name!r} is linked from another file")
        if obj not in chosen:
            chosen.append(obj)
    if not chosen:
        raise ValueError("on: no objects given")
    return chosen


def _fitted(kind: str, objects: Sequence[bpy.types.Object]) -> dict[str, Value]:
    """The settings that go by how large the objects are."""
    longest = max((max(obj.dimensions[:]) for obj in objects), default=0.0)
    if longest <= 0.0:
        return {}
    keys = {setting.key for setting in KINDS[kind].settings}
    found: dict[str, Value] = {}
    if not KINDS[kind].real:
        found["size"] = round(min(max((longest / 1.5) ** 0.8, 0.02), 25.0), 3)
    if "edge" in keys:
        found["edge"] = round(min(max(0.025 * longest, 0.001), 0.1), 5)
    if "along" in keys:
        sizes = [abs(v) for v in objects[0].dimensions]
        found["along"] = "XYZ"[max(range(3), key=lambda k: sizes[k])]
    return found


@returns("material", "kind", "settings", "objects")
def make(kind: str, settings: Mapping[str, Any] | None = None, *,
         on: bpy.types.Object | str | Iterable[bpy.types.Object | str] | None = None, slot: int | None = None,
         faces: Sequence[int] | None = None, name: str | None = None) -> dict[str, Any]:
    """
    Make a material, and put it on objects.

    :param kind: One of ``READY`` (``WORN_PAINT``, ``MOSSY_STONE``, ``WET_WOOD`` ...) or ``KINDS`` (``METAL``,
        ``PLANKS`` ...; ``PHOTO`` is made by ``from_photo``).
    :param settings: Setting -> value, over the defaults or the ready one's.
    :param on: What to put it on (see ``put``). Patterns without a size of their own, the width of worn edges and the
        way wood grain runs are fitted to these objects unless you give ``size``, ``edge`` or ``along``.
    :param slot: Only this material slot of each object, not all of it.
    :param faces: Only these faces of one mesh.
    :param name: Its name (default: what it is).
    :return: ``material``: its name; ``objects``: the names of what it is on.
    :raises ValueError: For an unknown kind or setting, or an object that takes no material.
    """
    known, chosen = _kind(kind)
    if known == "PHOTO":
        raise ValueError("kind: a PHOTO material needs its photo: use from_photo")
    label = READY[kind].label if kind in READY else KINDS[known].label
    return _make(known, chosen, settings, on, slot, faces, name or label, None)


def _make(kind: str, chosen: Mapping[str, Value], given: Mapping[str, Any] | None, on: Any, slot: int | None,
          faces: Sequence[int] | None, name: str, photo: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(cast(object, name), str):
        raise TypeError(f"name must be text, not {shown(name)}")
    asked = _given(kind, given)
    objects = [] if on is None else _objects(on)
    if on is None and (slot is not None or faces is not None):
        raise ValueError("slot and faces say where on an object: give on too")
    values = {setting.key: setting.default for setting in all_settings(kind)}
    values |= {**_given(kind, chosen), **_fitted(kind, objects), **asked}
    with all_or_nothing():
        material = _build(kind, name, None if photo is None else photo["images"])
        record: dict[str, Any] = {"kind": kind, "choices": {}}
        if photo is not None:
            record |= {"aspect": photo["aspect"], "mean": photo["mean"]}
        material[RECORD] = json.dumps(record)
        _set(material, record, values)
        if objects:
            _ = put(material, objects, slot=slot, faces=faces)
    return {"material": material.name, "kind": kind, "settings": globals()["settings"](material),
            "objects": [obj.name for obj in objects]}


@returns("material", "objects")
def put(material: bpy.types.Material | str, on: bpy.types.Object | str | Iterable[bpy.types.Object | str], *,
        slot: int | None = None, faces: Sequence[int] | None = None) -> dict[str, Any]:
    """
    Put any material on objects: on all of each, in place of what they had, or on one slot or some faces.

    Objects that share a mesh share what is on it.

    :param slot: Only this material slot (its number, from 0).
    :param faces: Only these faces, by number, of one mesh object.
    :raises ValueError: For an unknown material, object, slot or face.
    """
    found = bpy.data.materials.get(material) if isinstance(material, str) else material
    if not isinstance(cast(object, found), bpy.types.Material):
        names = [entry.name for entry in bpy.data.materials]
        raise ValueError(f"material: no material {shown(material)}{suggest(str(material), names)}")  # noqa: TRY004
    objects = _objects(on)
    if slot is not None and faces is not None:
        raise ValueError("give slot or faces, not both")
    if slot is not None:
        index = whole(slot, "slot", low=0)
        for obj in objects:
            if index >= len(obj.material_slots):
                raise ValueError(f"slot: {obj.name!r} has {len(obj.material_slots)} material slots, so no {index}")
        for obj in objects:
            obj.material_slots[index].material = found
    elif faces is not None:
        _put_on_faces(found, objects, faces)
    else:
        for obj in objects:
            data: Any = obj.data
            if obj.mode == 'EDIT':
                obj.update_from_editmode()
            data.materials.clear()
            data.materials.append(found)
            obj.material_slots[0].link = 'DATA'
            obj.active_material_index = 0
    return {"material": found.name, "objects": [obj.name for obj in objects]}


def _put_on_faces(material: bpy.types.Material, objects: Sequence[bpy.types.Object], faces: Sequence[int]) -> None:
    if len(objects) != 1 or not isinstance(mesh := objects[0].data, bpy.types.Mesh):
        raise ValueError("faces: give one mesh object")
    if objects[0].mode == 'EDIT':
        raise ValueError(f"faces: {objects[0].name!r} is in Edit Mode; go to Object Mode first")
    count = len(mesh.polygons)
    chosen = [whole(face, f"faces[{k}]", low=0) for k, face in enumerate(faces)]
    if not chosen or max(chosen) >= count:
        raise ValueError(f"faces: give numbers from 0 to {count - 1}" if count
                         else f"faces: {objects[0].name!r} has none")
    if not mesh.materials:
        mesh.materials.append(None)  # what the other faces have: nothing
    index = next((k for k, held in enumerate(mesh.materials) if held == material), None)
    if index is None:
        mesh.materials.append(material)
        index = len(mesh.materials) - 1
    for face in chosen:
        mesh.polygons[face].material_index = index
    mesh.update()


@returns("material", "kind", "settings")
def change(material: bpy.types.Material | str, settings: Mapping[str, Any]) -> dict[str, Any]:
    """
    Give a material made here other settings, wherever it is in use.

    :param settings: Setting -> value; those not given stay. A choice (``metal``, ``wood``, ``stone``) sets the colours
        and shares that go with it.
    :raises ValueError: For a material that was not made here, or an unknown setting.
    """
    found, record = _material(material)
    _set(found, record, _given(record["kind"], settings))
    return {"material": found.name, "kind": record["kind"], "settings": globals()["settings"](found)}


# -- From a photo, and to pictures -----------------------------------------------------------------


@returns("material", "kind", "settings", "objects", "pictures", "size", "repeats", "notes")
def from_photo(photo: str | Path | bpy.types.Image, *, width: float = 1.0, settings: Mapping[str, Any] | None = None,
               on: bpy.types.Object | str | Iterable[bpy.types.Object | str] | None = None, slot: int | None = None,
               faces: Sequence[int] | None = None, name: str | None = None, size: int = 1024,
               corners: Sequence[Sequence[float]] | None = None, even: float = 1.0,
               seamless: bool = True) -> dict[str, Any]:
    """
    Make a material from a photo of a surface: its light evened out, its edges made to meet so that it repeats, and
    its relief guessed from what is light and dark.

    Best is a photo taken straight on, in shade. The pictures are packed into the .blend file.

    :param photo: An image file, or an image of the file.
    :param width: How many metres of the surface the photo (or the piece between ``corners``) shows from left to right.
    :param settings: As for ``make``; the kind is ``PHOTO``.
    :param on, slot, faces: Where to put it, as for ``make``.
    :param size: The pictures' longest side in pixels, at most the photo's.
    :param corners: Four places ``(x, y)`` on the photo, 0 to 1 from its top left corner, that are a rectangle in life,
        clockwise from the top left: straightens a photo taken from the side, and leaves out what is round it.
    :param even: How much of the light and shade across the photo to take out, 0 to 1.
    :param seamless: Make the edges meet. Without, the photo repeats as it is.
    :return: ``pictures``: the two images' names; ``size``: theirs in pixels; ``repeats``: how well the
        seam is hidden, 0 to 1; ``notes``: what a better photo would mend.
    :raises ValueError: For a missing or tiny photo, or corners that are no rectangle seen from the side.
    """
    from . import _photo

    given = dict(settings or {})
    across = number(width, "width", low=0.001, high=1000.0)
    most = whole(size, "size", low=64, high=8192)
    evened = number(even, "even", low=0.0, high=1.0)
    title = name or Path(photo.name if isinstance(photo, bpy.types.Image) else str(photo)).stem
    done = _photo.prepare(photo, most, corners, evened, bool(seamless))
    with all_or_nothing():
        images = _photo.images(done, title)
        kept = across * done.kept
        made = _make("PHOTO", {"width": round(kept, 5)}, given, on, slot, faces,
                     title.replace("_", " ").strip().title(), {
            "images": dict(zip(_PICTURES, images, strict=True)), "aspect": done.colour.shape[0] / done.colour.shape[1],
            "mean": done.mean})
    return {**made, "pictures": [image.name for image in images], "size": [done.colour.shape[1], done.colour.shape[0]],
            "repeats": done.repeats, "notes": list(done.notes)}


@returns("material", "files")
def to_pictures(obj: bpy.types.Object | str, *, out_dir: str, size: int = 2048, replace: bool = True) -> dict[str, Any]:
    """
    Bake what an object's materials look like to pictures, as a game engine or another program needs them: colour,
    roughness, metal and a normal map, laid out by its UV map (one is made if it has none). Glow and what is seen
    through glass or ice are not in them.

    :param out_dir: The folder for the PNG files; ``//`` is the .blend file's.
    :param size: Their side in pixels.
    :param replace: Put a plain material with the pictures on the object in place of its own, which stay in the file.
        On a mesh other objects share, it is on them too.
    :return: ``material``: the plain material's name, or None; ``files``: channel -> file.
    :raises ValueError: For an object without a material or a mesh.
    """
    from .. import texture, uv

    target = _objects(obj)[0]
    mesh = target.data
    if not isinstance(mesh, bpy.types.Mesh):
        raise ValueError(f"{target.name!r} is no mesh: convert it first")  # noqa: TRY004
    if not mesh.uv_layers:
        _ = uv.unwrap(target)
    files = texture.bake_channels(target, channels=("base_color", "roughness", "metallic", "normal"), size=size,
                                  out_dir=out_dir, device="GPU")
    if not replace:
        return {"material": None, "files": files}
    material = bpy.data.materials.new(f"{target.name} Pictures")
    nodes: Any = material.node_tree.nodes
    shader = nodes.get(_SHADER) or nodes.new("ShaderNodeBsdfPrincipled")
    for k, (channel, socket) in enumerate((("base_color", "Base Color"), ("roughness", "Roughness"),
                                           ("metallic", "Metallic"), ("normal", "Normal"))):
        node = nodes.new("ShaderNodeTexImage")
        node.location, node.label = (-700.0, 300.0 - 300.0 * k), socket
        node.image = bpy.data.images.load(files[channel], check_existing=True)
        node.image.reload()  # one from an earlier time still shows what the file was
        if channel != "base_color":
            node.image.colorspace_settings.name = 'Non-Color'
        out = node.outputs["Color"]
        if channel == "normal":
            turn = nodes.new("ShaderNodeNormalMap")
            turn.location = (-350.0, -600.0)
            _ = material.node_tree.links.new(out, turn.inputs["Color"])
            out = turn.outputs["Normal"]
        _ = material.node_tree.links.new(out, shader.inputs[socket])
    _ = put(material, target)
    return {"material": material.name, "files": files}
