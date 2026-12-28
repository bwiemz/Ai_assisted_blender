# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The bpy stubs leave custom properties, nodes and collections untyped.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
A scene kept the same in a Godot or a Unity project: ``sync`` for the engines that take in the files lying in a
project's folder by themselves.

A scene becomes a folder of the project's: ``<name>.blenderlevel`` says what stands where, and beside it are the
``models``, ``figures``, ``materials`` and ``pictures`` it is made of, and in ``scattered`` what one object puts there
in great numbers, by itself so that nothing else costs a new look at it. A small link for the editor (``_link/godot``,
``_link/unity``), put into the project the first time, reads the level as one thing to drag into a scene, and has the
editor take in what Blender sends while it is open. As with any imported model, the level itself is Blender's, and
what somebody changes or adds where they use it is theirs and stays.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from collections.abc import Callable, Container, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import number, shown
from ._drawn import Group, Sheet, able
from ._fingerprint import Print, digest
from ._gathered import (
    EXPORTED,
    Figure,
    Model,
    Placed,
    gather,
    laid_first,
    lay_first,
    snapshot,
)
from ._glb import Glb
from ._lands import colours_of
from ._looks import Look, Picture, stamp
from ._painter import Painter, numbers_of, waiting_of
from ._shared import (
    SYNC_FORMAT,
    Names,
    as_print,
    aside,
    at_origin,
    chosen,
    compared,
    detail_of,
    name_of,
    options_of,
    patiently,
    put,
    quaternions,
    read_state,
    remember,
    remembered,
    scope_of,
    stand_in,
    unscaled,
)
from .engines import EXPORT_SETTINGS, export_asset

__all__ = ("ENGINES", "KINDS", "Engine", "Sent", "deliver", "send", "status")

Floats = npt.NDArray[np.float64]
Pixels = npt.NDArray[np.float32]

#: What of ``deliver`` is a setting, which it takes from the last time or by default when it is not given.
_GIVEN = ("folder", "name", "collection", "terrain", "cell_size", "solid", "detail", "options")
#: Beside this file: what the editors are given.
_LINKS = Path(__file__).with_name("_link")
#: In a level's folder, hidden from both editors: what it holds; how often it was sent, with what was written the last
#: time; and what the editor said.
_HELD, _COUNT, _ANSWER = ".link/state.json", ".link/revision", ".link/engine.json"
#: Beside them for Unity: how its files are meant to be taken in.
_ABOUT = ".link/files.json"
KINDS = ("models", "figures", "materials", "pictures", "things")
#: What an entry says of a model or figure as it was exported.
_MADE = ("print", "worn", "hash", "files", "moves")
#: What of ``export_asset`` can be set for one model or figure.
_OPTIONS = ("lods", "collision", "animations", "check_first", "springs", "solid")
#: More of one model than this put there by one object (scattered) are one thing for each square of ``cell_size``.
_MANY = 32
_SIDE = 64.0
#: How dim (of a white surface lit straight on from a metre by a light of 1) a lamp may be where its range ends.
_DIM = 0.01
_FARTHEST = 200.0
#: The most a picture put together here is wide or high.
_WIDEST = 4096


@dataclass(frozen=True)
class Engine:
    """What tells one engine's projects from another's."""

    key: str
    title: str
    #: What lies in the folder of every project.
    marks: tuple[str, ...]
    #: Where in a project the levels go, and where the link does.
    home: tuple[str, ...]
    link: tuple[str, ...]
    #: Its models' files, and the pictures it takes as they are.
    suffix: str
    takes: Container[str]
    #: What to do in the editor the first time.
    first: str


ENGINES: dict[str, Engine] = {
    "GODOT": Engine(
        "GODOT", "Godot", ("project.godot",), ("blender",), ("addons", "blender_link"), ".glb",
        frozenset((".png", ".jpg", ".jpeg", ".tga", ".bmp", ".exr", ".hdr")),
        "Open the project in Godot. If it is open already, tick Blender Link once under Project > Project Settings > "
        "Plugins. Then drag {file} (in {folder}) from the FileSystem dock into a scene; from then on it follows by "
        "itself."),
    "UNITY": Engine(
        "UNITY", "Unity", ("Assets", "ProjectSettings"), ("Assets", "Blender"), ("Assets", "BlenderLink", "Editor"),
        ".fbx",
        frozenset((".png", ".jpg", ".jpeg", ".tga", ".bmp", ".exr", ".hdr", ".psd")),
        "Go to Unity once, so that it takes the files in. Then drag {file} (in {folder}) from the Project window into "
        "a scene; from then on it follows by itself."),
}


@dataclass
class _Setting:
    """How a scene is sent."""

    engine: Engine
    #: The project's folder, and the level's in it.
    project: Path
    folder: Path
    name: str
    side: float
    solid: bool
    #: How finely materials that only Blender can draw are drawn onto pictures: one of ``DETAIL``, or ``NONE``.
    detail: str
    scope: str | None
    options: dict[str, dict[str, Any]]
    #: The same, for the scene to remember.
    remembered: dict[str, Any]

    @property
    def there(self) -> str:
        """The level's file as the engine names it."""
        return _there(self.engine, self.name)


@dataclass
class _Plan:
    """What the scene holds now beside what the project does."""

    setting: _Setting
    before: dict[str, Any]
    models: dict[str, Model]
    figures: dict[str, Figure]
    skipped: dict[str, list[str]]
    painter: Painter
    lights: list[Placed] = field(default_factory=list[Placed])
    empties: list[Placed] = field(default_factory=list[Placed])
    #: Each entry as it will be in the state, and the names that are to be written.
    state: dict[str, Any] = field(default_factory=dict[str, Any])
    todo: dict[str, list[str]] = field(default_factory=dict[str, list[str]])
    #: The files of the materials and pictures to write, made when they are.
    make: dict[str, Callable[[], bytes]] = field(default_factory=dict[str, Callable[[], bytes]])
    renamed: dict[str, str] = field(default_factory=dict[str, str])
    approximate: dict[str, list[str]] = field(default_factory=dict[str, list[str]])
    kept: dict[str, str] = field(default_factory=dict[str, str])
    failed: dict[str, str] = field(default_factory=dict[str, str])
    #: What stands where, as it is in the level's file and in those of what is scattered, by their names.
    levels: dict[str, str] = field(default_factory=dict[str, str])
    #: What the level calls each object that stands in it by itself.
    called: dict[str, str] = field(default_factory=dict[str, str])
    #: The files written into the level's folder.
    wrote: list[str] = field(default_factory=list[str])


# ---------------------------------------------------------------------------------------------
# Settings


def _project(folder: object, engine: Engine) -> Path:
    """The project ``folder`` is, or is in."""
    if not isinstance(folder, str | os.PathLike) or not str(folder).strip():
        raise ValueError(f"folder must be the folder of a {engine.title} project, not {shown(folder)}")
    if str(folder).startswith("//") and not bpy.data.filepath:
        raise ValueError(f"{str(folder)!r} is beside the .blend file, and this one is not saved: save it, or give a "
                         "whole path")
    path = Path(os.path.normpath(bpy.path.abspath(str(folder))))
    for each in (path, *path.parents):
        if all((each / mark).exists() for mark in engine.marks):
            return each
    raise ValueError(f"{path} is not in a {engine.title} project (there is no {' and '.join(engine.marks)}): choose "
                     f"the folder of one")


def _setting(engine: Engine, given: Mapping[str, Any], *, anew: bool = False) -> _Setting:
    """The settings given, those not given as they were the last time, or with ``anew`` as they are the first."""
    every = remembered()
    was: dict[str, Any] = {} if anew else dict(every.get(engine.key) or {})
    scope = scope_of(given["collection"], was)
    name = name_of(given["name"], was)
    folder = given["folder"] if given["folder"] is not None else was.get("folder") or None
    if folder is None:
        raise ValueError(f"say which {engine.title} project to send to: folder is the one with "
                         f"{' and '.join(engine.marks)} in it")
    if given["terrain"] is not None:
        raise ValueError(f"terrain is for Unreal's landscapes; to {engine.title} the ground goes as a mesh")
    project = _project(folder, engine)
    wide = was.get("cell_size", _SIDE) if given["cell_size"] is None else given["cell_size"]
    side = number(wide, "cell_size", low=1.0)
    solid = was.get("solid", True) if given["solid"] is None else given["solid"]
    if not isinstance(solid, bool):
        raise TypeError(f"solid must be true or false, not {shown(solid)}")
    detail = detail_of(given["detail"], was)
    options = options_of(json.loads(was.get("options") or "{}") if given["options"] is None else given["options"],
                              _OPTIONS)
    kept = {**every, "engine": engine.key, engine.key: {
        "folder": str(folder), "name": name, "cell_size": side, "solid": solid, "detail": detail,
        "collection": scope or "", "options": json.dumps(options, default=str)}}
    return _Setting(engine, project, project.joinpath(*engine.home, name), name, side, solid, detail, scope, options,
                    kept)


def _there(engine: Engine, name: str) -> str:
    """A level's file as the engine names it."""
    inside = "/".join((*engine.home, name, f"{name}.blenderlevel"))
    return f"res://{inside}" if engine.key == "GODOT" else inside


def _next(engine: Engine, name: str) -> str:
    """What to do in the editor the first time."""
    folder, file = _there(engine, name).rsplit("/", 1)
    return engine.first.format(folder=folder, file=file)


def _read(folder: Path) -> dict[str, Any]:
    """What was sent to the level's ``folder``; an empty state when nothing was."""
    path = folder / _HELD
    if not path.is_file():
        if folder.is_dir() and any(folder.iterdir()):
            raise ValueError(f"{folder} is there already and not from here: send under another name")
        return {"revision": 0, "levels": {}, "unused": {}, "drawn": {}, **{kind: {} for kind in KINDS}}
    return {"drawn": {}, **read_state(path)}


# ---------------------------------------------------------------------------------------------
# Materials


class _Pictures:
    """The image files the materials take, each once."""

    def __init__(self, engine: Engine, failed: dict[str, str]) -> None:
        self.engine: Engine = engine
        self.failed: dict[str, str] = failed
        self.read: dict[str, tuple[bytes, str] | None] = {}
        #: What was asked for: each picture's entry in the state, and how to make its file.
        self.found: dict[str, tuple[dict[str, Any], Callable[[], bytes]]] = {}
        #: Those that cut something out by their fourth channel.
        self.cuts: set[str] = set()

    def cut(self, source: str) -> None:
        """The picture ``source`` cuts something out."""
        self.cuts.add(source)
        self.found[source][0]["cut"] = True

    def contents(self, picture: Picture) -> tuple[bytes, str] | None:
        """An image's file and its suffix; None, and told of, for one that cannot be read."""
        name = picture.image.name_full
        if name not in self.read:
            with tempfile.TemporaryDirectory(prefix="agent_sync_") as spare:
                try:
                    self.read[name] = picture.contents(Path(spare), self.engine.takes)
                except (OSError, RuntimeError, ValueError) as ex:
                    self.read[name] = None
                    self.failed[f"image {name}"] = str(ex)
        return self.read[name]

    def add(self, source: str, made_from: str, suffix: str, make: Callable[[], bytes], *, srgb: bool,
            normal: bool = False) -> str:
        """A picture's key: ``source``, where it comes from."""
        made = as_print(made_from, srgb, normal)
        self.found[source] = ({"sources": [source], "print": made.as_dict(), "hash": made.exact, "file": suffix,
                               "srgb": srgb, "normal": normal, "cut": source in self.cuts}, make)
        return source

    def plain(self, picture: Picture, *, normal: bool = False) -> str | None:
        """An image as it is."""
        held = self.contents(picture)
        if held is None:
            return None
        return self.add(f"image:{picture.image.name_full}" + (" normal" if normal else ""), stamp(held[0]), held[1],
                        lambda: held[0], srgb=picture.srgb and not normal, normal=normal)

    def packed(self, source: str, channels: Sequence[Picture | float], *, srgb: bool,
               upside: Sequence[int] = ()) -> str | None:
        """
        A PNG put together of up to four channels.

        :param channels: What is in each: an image's channel, or a number.
        :param upside: The channels of which 1 less the value is written.
        """
        stamps: list[object] = []
        for each in channels:
            held = self.contents(each) if isinstance(each, Picture) else None
            if isinstance(each, Picture) and held is None:
                return None
            stamps.append((stamp(held[0]), cast(Picture, each).channel) if held is not None else each)
        return self.add(source, digest(stamps, tuple(upside)), ".png",
                        lambda: _pack(channels, srgb=srgb, upside=upside), srgb=srgb)


def _pixels(image: bpy.types.Image) -> Pixels:
    """An image's values, bottom row first: four channels each."""
    width, height = image.size
    values = np.empty(4 * width * height, dtype=np.float32)
    image.pixels.foreach_get(values)
    return values.reshape(height, width, 4)


def _pack(channels: Sequence[Picture | float], *, srgb: bool, upside: Sequence[int]) -> bytes:
    """The file ``_Pictures.packed`` tells of."""
    from ..ingest._colors import to_linear  # ``agent.ingest`` imports this package
    from ..terrain import _resample  # pyright: ignore[reportPrivateUsage]
    from ..texture._png import write_png

    images = {each.image.name_full: _pixels(each.image) for each in channels if isinstance(each, Picture)}
    height = min(max(each.shape[0] for each in images.values()), _WIDEST)
    width = min(max(each.shape[1] for each in images.values()), _WIDEST)
    out = np.empty((height, width, len(channels)), dtype=np.float32)
    for index, each in enumerate(channels):
        if isinstance(each, Picture):
            plane = images[each.image.name_full][:, :, 0 if each.channel is None else each.channel]
            if each.srgb and not srgb and each.channel != 3:  # numbers kept in an image of colours
                plane = to_linear(plane).astype(np.float32)
            out[:, :, index] = plane if plane.shape == (height, width) else _resample(plane, width, height)
        else:
            out[:, :, index] = each
        if index in upside:
            out[:, :, index] = 1.0 - out[:, :, index]
    with tempfile.TemporaryDirectory(prefix="agent_sync_") as spare:
        return write_png(Path(spare) / "packed.png", np.clip(out, 0.0, 1.0), bit_depth=8).read_bytes()


def _material(name: str, seen: Look, pictures: _Pictures, two_sided: bool) -> dict[str, Any]:
    """A material's entry: its numbers (linear colours), and the keys of its pictures."""
    entry: dict[str, Any] = {
        "color": [round(each, 5) for each in seen.color], "opacity": round(seen.opacity, 4),
        "roughness": round(seen.roughness, 4), "metallic": round(seen.metallic, 4),
        "emission": [round(each, 5) for each in seen.emission], "blend": seen.blend, "two_sided": two_sided,
        "repeats": [1.0, 1.0], "pictures": {}, "channels": {}}
    given = seen.pictures
    colour, opacity = given.get("color"), given.get("opacity")
    found: dict[str, str | None] = {}
    if opacity is not None and not (colour is not None and opacity.image == colour.image and opacity.channel == 3):
        # Both engines read what shows through from the colour's fourth channel.
        parts = ([Picture(colour.image, channel) for channel in range(3)] if colour is not None else [1.0, 1.0, 1.0])
        found["base"] = pictures.packed(f"base:{name}", [*parts, opacity], srgb=colour is None or colour.srgb)
    elif colour is not None:
        found["base"] = pictures.plain(colour)
    if seen.blend == "MASKED" and found.get("base") is not None:
        pictures.cut(cast(str, found["base"]))
    if "normal" in given:
        found["normal"] = pictures.plain(given["normal"], normal=True)
    if "emission" in given:
        found["emission"] = pictures.plain(given["emission"])
    rough, metal = given.get("roughness"), given.get("metallic")
    if pictures.engine.key == "UNITY":
        if rough is not None or metal is not None:  # metal, shade, detail and how smooth, as its pipelines take them
            found["mask"] = pictures.packed(f"mask:{name}", [metal or seen.metallic, 1.0, 1.0, rough or seen.roughness],
                                            srgb=False, upside=(3,))
    else:
        for what, picture in (("roughness", rough), ("metallic", metal)):
            if picture is not None:
                found[what] = pictures.plain(picture)
                entry["channels"][what] = 0 if picture.channel is None else picture.channel
    entry["pictures"] = {what: key for what, key in found.items() if key is not None}
    laid = next((picture for picture in (colour, *given.values()) if picture is not None), None)
    if laid is not None:
        entry["repeats"] = [round(each, 5) for each in laid.repeats]
    return entry


def _display(colour: Sequence[float]) -> str:
    """A linear colour as Godot writes it."""
    from ..ingest._colors import to_display

    return ", ".join(f"{value:.5g}" for value in to_display(np.clip(colour, 0.0, 1.0)))


def _godot_material(name: str, entry: Mapping[str, Any], at: str) -> str:
    """A material as Godot's own resource file; ``at``: the level's folder there."""
    files: list[str] = []
    lines: list[str] = [f"resource_name = {json.dumps(name, ensure_ascii=False)}"]

    def picture(what: str) -> bool:
        file = entry["pictures"].get(what)
        if file is None:
            return False
        if file not in files:
            files.append(file)
        lines.append(f'{ {"base": "albedo"}.get(what, what) }_texture = ExtResource("{files.index(file) + 1}")')
        return True

    if entry["blend"] != "OPAQUE":
        lines.append(f"transparency = {1 if entry['blend'] == 'TRANSLUCENT' else 2}")
    if entry["two_sided"]:
        lines.append("cull_mode = 2")
    lines.append(f"albedo_color = Color({_display(entry['color'])}, {entry['opacity']:.5g})")
    _ = picture("base")
    for what in ("metallic", "roughness"):
        lines.append(f"{what} = {entry[what]:.5g}")
        if picture(what):
            lines.append(f"{what}_texture_channel = {entry['channels'][what]}")
    strength = max(entry["emission"])
    if strength > 0.0 or "emission" in entry["pictures"]:
        lines += ["emission_enabled = true", f"emission_energy_multiplier = {strength:.5g}",
                  f"emission = Color({_display([each / max(strength, 1e-6) for each in entry['emission']])}, 1)"]
        if picture("emission"):
            lines.append("emission_operator = 1")  # the picture times the colour
    if "normal" in entry["pictures"]:
        lines.append("normal_enabled = true")
        _ = picture("normal")
    if entry["repeats"] != [1.0, 1.0]:
        lines.append(f"uv1_scale = Vector3({entry['repeats'][0]:.5g}, {entry['repeats'][1]:.5g}, 1)")
    refer = "".join(f'[ext_resource type="Texture2D" path={json.dumps(f"{at}/{file}", ensure_ascii=False)} '
                    f'id="{index + 1}"]\n' for index, file in enumerate(files))
    return ('[gd_resource type="StandardMaterial3D" format=3]\n\n' + (refer + "\n" if refer else "") + "[resource]\n"
            + "\n".join(lines) + "\n")


def _unity_material(name: str, entry: Mapping[str, Any]) -> str:
    """A material as the link in Unity reads it."""
    kept = {key: entry[key] for key in ("color", "opacity", "roughness", "metallic", "emission", "blend", "repeats")}
    return json.dumps({"format": "AGENT_MATERIAL", "version": 1, "name": name, **kept, "twoSided": entry["two_sided"],
                       **{what: entry["pictures"].get(what, "") for what in ("base", "normal", "mask")},
                       "glow": entry["pictures"].get("emission", "")}, indent=1, ensure_ascii=False) + "\n"


def _godot_import(entry: Mapping[str, Any], path: str) -> str:
    """How Godot is to take a picture in: for surfaces, a normal map as one."""
    return ('[remap]\n\nimporter="texture"\n\n[deps]\n\n'
            f'source_file={json.dumps(path, ensure_ascii=False)}\n\n[params]\n\n'
            f'compress/mode=2\ncompress/normal_map={1 if entry["normal"] else 2}\nmipmaps/generate=true\n'
            "detect_3d/compress_to=0\n")


def _paint(plan: _Plan, key: str, what: Sheet | Group, name: str, pictures: _Pictures, *, index: int = 0,
           two_sided: bool) -> dict[str, Any]:
    """
    The entry of a material that is drawn onto pictures.

    :param key: What the painter calls what is drawn, and ``index``, on which of its sets of pictures this is.
    :param name: What the material is called.
    """
    painter = plan.painter
    asked = painter.asked[key]
    channels = what.channels if isinstance(what, Sheet) else painter.wraps(key)[index].channels
    entry = _material(name, numbers_of(what.seen, channels), pictures, two_sided)
    entry["blend"] = painter.blend(key, index, what.seen)
    if isinstance(what, Sheet):
        entry["repeats"] = [round(each, 5) for each in what.repeats]
    for of, file in painter.pictures(key, index):
        source = pictures.add(f"drawn:{key} {file}", digest(asked.print, file), ".png",
                              lambda file=file: painter.drawn[key][file], srgb=of in ("base", "emission"),
                              normal=of == "normal")
        if of == "base" and entry["blend"] == "MASKED":
            pictures.cut(source)
        if of != "surface":
            entry["pictures"][of] = source
        elif plan.setting.engine.key == "UNITY":
            entry["pictures"]["mask"] = source
        else:
            entry["pictures"] |= {"roughness": source, "metallic": source}
            entry["channels"] = {"roughness": 1, "metallic": 2}
    return entry


#: What of a material's entry is worked out from the rest.
_WORKED_OUT = ("file", "hash", "print", "text")


def _gone() -> bytes:
    raise ValueError("its file is gone, and it could not be drawn again")


def _as_before(plan: _Plan, name: str, pictures: _Pictures) -> tuple[str, dict[str, Any]]:
    """A material as it was the last time, with its pictures, and its key among the entries."""
    was = plan.before["materials"][name]
    files = {entry["file"]: entry for entry in plan.before["pictures"].values()}
    entry = {key: value for key, value in was.items() if key not in _WORKED_OUT}
    entry["pictures"] = {}
    for what, file in was["pictures"].items():
        source = files[file]["sources"][0]
        _ = pictures.found.setdefault(source, ({"cut": False, **files[file], "file": Path(file).suffix}, _gone))
        entry["pictures"][what] = source
    return entry["sources"][0].removeprefix("material:"), entry


def _held(plan: _Plan, name: str) -> bool:
    """Whether a model or figure stays as it was: what is drawn for it has to wait."""
    figure = plan.figures.get(name)
    keys = [name] if figure is None else [plan.painter.part_of(name, figure, obj) for obj in figure.meshes]
    return any(plan.painter.held(key) for key in keys) and name in {**plan.before["models"], **plan.before["figures"]}


def _worn(plan: _Plan, name: str) -> list[tuple[str, list[bpy.types.Material | None]]]:
    """What a model or figure wears, by what the painter calls it: a figure's meshes each by itself."""
    if name in plan.models:
        return [(name, plan.models[name].materials)]
    figure = plan.figures[name]
    return [(plan.painter.part_of(name, figure, obj), [slot.material for slot in obj.material_slots])
            for obj in figure.meshes]


def _plan_materials(plan: _Plan, grounds: Mapping[str, tuple[bpy.types.Object, Pixels]]) -> dict[str, str]:
    """Each material as a plain surface, and the images those take; what each is called, by its name in Blender
    (``ground:<model>`` for the one a landscape's ground is given, ``drawn:<what its file calls it>`` for one that is
    drawn onto a model)."""
    before, state, setting, painter = plan.before, plan.state, plan.setting, plan.painter
    engine = setting.engine
    behind = {material.name_full for name, model in plan.models.items() if name not in grounds
              for index, material in enumerate(model.materials) if material is not None and index in model.open}
    behind.update(*(figure.open for figure in plan.figures.values()))
    pictures = _Pictures(engine, plan.failed)
    entries: dict[str, dict[str, Any]] = {}
    used: dict[str, bpy.types.Material] = {}
    for name in (*plan.models, *plan.figures):
        if name in grounds:
            continue
        if _held(plan, name):
            was = before["models"].get(name) or before["figures"][name]
            entries |= [_as_before(plan, each, pictures) for each in was["slots"].values()]
            continue
        for key, materials in _worn(plan, name):
            drawn = painter.slots(key)
            used |= {material.name_full: material for index, material in enumerate(materials)
                     if material is not None and index not in drawn}
            for count, (slot, index, group) in enumerate(painter.groups(key), 1):
                entries[f"drawn:{slot}"] = {**_paint(plan, key, group, slot, pictures, index=index,
                                                     two_sided=group.two_sided),
                                            "sources": [f"drawn:{key} {count}" if count > 1 else f"drawn:{key}"]}
    shown = {entry["sources"][0]: name for name, entry in before["materials"].items()}
    for name in sorted(used):
        seen, sheet = painter.look(used[name]), painter.sheet(name)
        two_sided = name in behind and not seen.culled
        if painter.held(f"material:{name}") and f"material:{name}" in shown:
            entries |= [_as_before(plan, shown[f"material:{name}"], pictures)]
            continue
        entries[name] = (_material(name, seen, pictures, two_sided) if sheet is None
                         else _paint(plan, f"material:{name}", sheet, name, pictures, two_sided=two_sided))
        entries[name]["sources"] = [f"material:{name}"]
        if seen.approximate and sheet is None:
            plan.approximate[used[name].name] = seen.approximate
    for name, (_terrain, colours) in grounds.items():
        key = pictures.add(f"ground:{name}", digest(stamp(colours.tobytes()), colours.shape), ".png",
                           lambda colours=colours: _png(colours), srgb=True)
        entries[f"ground:{name}"] = {**_material(name, Look(color=(1.0, 1.0, 1.0), roughness=0.9), pictures, False),
                                     "pictures": {"base": key}, "sources": [f"ground:{name}"]}
    # The pictures first: a material's file names theirs.
    found = [(key, *pictures.found[key]) for key in sorted(pictures.found)]
    files = Names(before["pictures"])([(entry["sources"], Print(**entry["print"])) for _key, entry, _make in found])
    lies: dict[str, str] = {}
    state["pictures"] = {}
    for file, (key, entry, make) in zip(files, found, strict=True):
        entry["file"] = f"pictures/{file}{entry['file']}"
        lies[key] = entry["file"]
        state["pictures"][file] = entry
        plan.make[f"pictures {file}"] = make
    plan.todo["pictures"] = _changed(plan, "pictures")
    for entry in entries.values():
        entry["pictures"] = {what: lies[key] for what, key in entry["pictures"].items()}
        entry["hash"] = digest({key: value for key, value in entry.items() if key != "sources"})
        entry["print"] = Print(entry["hash"], entry["hash"]).as_dict()
    names = Names(before["materials"])([(entry["sources"], Print(**entry["print"])) for entry in entries.values()])
    state["materials"] = {}
    for name, entry in zip(names, entries.values(), strict=True):
        if engine.key == "GODOT":
            text = _godot_material(name, entry, setting.there.rsplit("/", 1)[0])
            entry["file"] = f"materials/{name}.tres"
        else:
            text, entry["file"] = _unity_material(name, entry), f"materials/{name}.blendermaterial"
        entry["text"] = stamp(text.encode())
        state["materials"][name] = entry
        plan.make[f"materials {name}"] = text.encode
    plan.todo["materials"] = _changed(plan, "materials")
    state["drawn"] = {key: {"print": asked.print, "files": [lies[f"drawn:{key} {file}"] for file in painter.files(key)],
                            "through": painter.through.get(key, [])} for key, asked in painter.asked.items()}
    state["drawn"] |= {key: before["drawn"][key] for key in (*painter.waiting, *painter.failed)
                       if key in before["drawn"]}
    state["waiting"] = painter.waiting
    return dict(zip(entries, names, strict=True))


def _png(values: Pixels) -> bytes:
    from ..texture._png import write_png

    with tempfile.TemporaryDirectory(prefix="agent_sync_") as spare:
        return write_png(Path(spare) / "picture.png", values, bit_depth=8).read_bytes()


def _changed(plan: _Plan, kind: str) -> list[str]:
    """The entries of a kind that are not as they were, or whose file is gone."""
    before = plan.before[kind]
    return [name for name, entry in plan.state[kind].items()
            if before.get(name, {}).get("hash") != entry["hash"] or before[name]["file"] != entry["file"]
            or not (plan.setting.folder / entry["file"]).is_file()]


def _spare(plan: _Plan) -> None:
    """Leave out what somebody changed in Godot, where a material's file is one that is changed there."""
    folder = plan.setting.folder
    for name, entry in plan.state["materials"].items():
        was = plan.before["materials"].get(name)
        path = folder / entry["file"]
        if plan.setting.engine.key != "GODOT" or was is None or not path.is_file():
            continue
        lies = stamp(path.read_bytes())
        if lies in (was["text"], entry["text"]):
            continue
        plan.kept[name] = ("changed in Godot, and in Blender since" if name in plan.todo["materials"]
                           else "changed in Godot")
        plan.todo["materials"] = [each for each in plan.todo["materials"] if each != name]
        entry["text"] = was["text"]  # so that it goes on being somebody's own


# ---------------------------------------------------------------------------------------------
# Models and figures


def _ground(model: Model) -> tuple[bpy.types.Object, Pixels] | None:
    """The landscape a model is the ground of, and the ground's colours as a picture; None for any other model."""
    obj = bpy.data.objects.get(model.who[0][0]) if model.who else None
    data = None if obj is None else cast(object, obj.data)
    if obj is None or not isinstance(data, bpy.types.Mesh) or obj.get("agent_field") is None:
        return None
    if model.sources[0] not in (f"mesh:{data.name_full}", f"object:{obj.name}"):
        return None
    colours = colours_of(obj, _WIDEST // 2)
    return None if colours is None else (obj, colours)


def _lay(mesh: bpy.types.Mesh, terrain: bpy.types.Object, name: str) -> bpy.types.Material:
    """``mesh``, a landscape's ground, given one material and a UV map that lays one picture over all of it."""
    material = bpy.data.materials.new(name)
    mesh.materials.clear()
    mesh.materials.append(material)
    mesh.polygons.foreach_set("material_index", np.zeros(len(mesh.polygons), dtype=np.int32))
    while mesh.uv_layers:
        mesh.uv_layers.remove(mesh.uv_layers[0])
    of = terrain["agent_field"]
    size = np.array([(int(of["width"]) - 1), (int(of["height"]) - 1)], dtype=np.float64) * float(of["cell_size"])
    points = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", points)
    corners = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corners)
    uv = (points.reshape(-1, 3)[corners, :2] / size + 0.5).astype(np.float32)
    layer = cast(Any, mesh.uv_layers.new(name="Ground"))
    layer.uv.foreach_set("vector", uv.ravel())
    return material


def _slots_of(plan: _Plan, name: str, found: Mapping[str, str]) -> tuple[dict[str, str], list[str]]:
    """The materials of a model or figure in the engine, by what its file calls them; and what that has to do with what
    is drawn for it."""
    slots: dict[str, str] = {}
    layouts: list[str] = []
    for key, materials in _worn(plan, name):
        drawn = plan.painter.slots(key)
        slots |= {each.name: found[each.name_full] for index, each in enumerate(materials)
                  if each is not None and index not in drawn}
        slots |= {slot: found[f"drawn:{slot}"] for slot, _index, _group in plan.painter.groups(key)}
        layouts += [wrap.layout for wrap in plan.painter.wraps(key)]
    return slots, layouts


def _plan_assets(plan: _Plan, assets: Mapping[str, tuple[list[str], Print]], found: Mapping[str, str],
                 grounds: Container[str]) -> None:
    """The entries of models and figures, and which of them are to be exported."""
    before, suffix = plan.before, plan.setting.engine.suffix
    for kind, held in (("models", plan.models), ("figures", plan.figures)):
        plan.state[kind] = {}
        for name in held:
            sources, made = assets[name]
            was = before[kind].get(name)
            if was is not None and name not in grounds and _held(plan, name):
                plan.state[kind][name] = was
                continue
            slots, layouts = (({f"Ground of {name}": found[f"ground:{name}"]}, []) if name in grounds
                              else _slots_of(plan, name, found))
            # What the file says beside the mesh: which materials it wears, and whether it is solid. Not in the print,
            # by which a thing that was renamed is known.
            worn_as = digest(sorted(slots.items()), _solid(plan.setting, sources) if kind == "models" else None, *layouts)
            entry: dict[str, Any] = {"sources": sources, "print": made.as_dict(), "worn": worn_as,
                                     "hash": digest(made.exact, worn_as),
                                     "file": f"{kind}/{name}{suffix}", "files": [f"{kind}/{name}{suffix}"],
                                     "slots": slots, "moves": []}
            if was is not None and was["worn"] == worn_as and compared(was).same(made):
                entry.update({key: was[key] for key in _MADE})
            plan.state[kind][name] = entry
            old = None if was is None else was["sources"][0]
            if old is not None and old not in sources:
                plan.renamed[old.split(":", 1)[-1]] = sources[0].split(":", 1)[-1]
        plan.todo[kind] = _changed(plan, kind)
    now = {**plan.state["models"], **plan.state["figures"]}
    known = {**before["unused"], **before["models"], **before["figures"]}
    plan.state["unused"] = {name: {"sources": entry["sources"], "print": entry["print"]}
                            for name, entry in sorted(known.items()) if name not in now}


def _solid(setting: _Setting, sources: Iterable[str]) -> bool:
    return bool(chosen(setting.options, sources).get("solid", setting.solid))


def _export(plan: _Plan, kind: str, name: str, objects: list[bpy.types.Object]) -> None:
    """One model or figure into the project. One that cannot be exported is told of and left as it was."""
    setting, entry = plan.setting, plan.state[kind][name]
    given: dict[str, Any] = {} if setting.engine.key == "UNITY" else {"lods": False}  # Godot makes its own
    given |= {key: value for key, value in chosen(setting.options, entry["sources"]).items() if key != "solid"}
    try:
        with tempfile.TemporaryDirectory(prefix="agent_sync_") as spare:
            made = export_asset(objects, target=setting.engine.key, out_dir=spare, name=name, **given)
            files = _files(plan, kind, name, Path(spare), made)
    except (OSError, RuntimeError, TypeError, ValueError) as ex:
        plan.failed[name] = str(ex)
        was = plan.before[kind].get(name)
        if was is None:
            del plan.state[kind][name]
        else:  # as it was the last time, and tried again the next
            plan.state[kind][name] = {**entry, **{key: was[key] for key in _MADE}}
        return
    entry["files"] = [f"{kind}/{file}" for file in files]
    if setting.engine.key == "UNITY":
        entry["moves"] = [{"name": each["action"], "file": f"{kind}/{each['file']}",
                           "loop": _goes_round(each["action"])} for each in made["animations"]]
    for file, contents in files.items():
        _into(plan, f"{kind}/{file}", contents)


def _files(plan: _Plan, kind: str, name: str, folder: Path, made: Mapping[str, Any]) -> dict[str, bytes]:
    """The files of an export the project gets: Godot, one with the materials called as they are there and all the
    movements in it; Unity, those it was given."""
    entry = plan.state[kind][name]
    if plan.setting.engine.key == "UNITY":
        return {path.name: path.read_bytes() for path in sorted(folder.iterdir()) if path.name != "manifest.json"}
    main = Glb((folder / f"{name}.glb").read_bytes())
    at = plan.setting.there.rsplit("/", 1)[0]
    for scene in main.data.get("scenes", ()):  # Godot calls the meshes after it: "Agent Sync" says nothing
        scene["name"] = name
    main.call("materials", {slot: f"{at}/materials/{material}.tres" for slot, material in entry["slots"].items()})
    if kind == "models" and _solid(plan.setting, entry["sources"]) and not made["collision"]:
        main.call("nodes", {name: f"{name}-col"})  # Godot makes a body in the shape of a mesh that is called so
    for each in made["animations"]:
        moves = Glb((folder / each["file"]).read_bytes())
        ending = "-loop" if _goes_round(each["action"]) else ""  # Godot has one called so go round
        for animation in moves.data.get("animations", ()):
            animation["name"] = each["action"] + ending
        main.add_animations(moves)
    return {f"{name}.glb": bytes(main)}


def _goes_round(action: str) -> bool:
    found = bpy.data.actions.get(action)
    return found is not None and found.use_cyclic


def _write_assets(plan: _Plan, grounds: Mapping[str, tuple[bpy.types.Object, Pixels]]) -> None:
    """The models and figures that changed."""
    wanted = {plan.models[name].sources[0]: name for name in plan.todo["models"]}
    if wanted:
        meshes = snapshot(list(wanted))
        made: list[bpy.types.Material] = []
        try:
            with aside(in_window=plan.setting.engine.key == "GODOT") as scene:
                for source, name in wanted.items():
                    mesh = meshes.pop(source)
                    if name in grounds:
                        made.append(_lay(mesh, grounds[name][0], f"Ground of {name}"))
                    else:
                        if plan.painter.wraps(name):
                            made += plan.painter.dress(name, mesh)
                        lay_first(mesh)
                    with stand_in(scene, name, mesh, plan.models[name].owner) as stand:
                        _export(plan, "models", name, [stand])
        finally:
            bpy.data.batch_remove(list(meshes.values()))
            bpy.data.batch_remove(made)
    for name in plan.todo["figures"]:
        figure = plan.figures[name]
        with at_origin(figure), plan.painter.dressed(name, figure), laid_first(figure):
            _export(plan, "figures", name, [figure.armature, *figure.meshes])


# ---------------------------------------------------------------------------------------------
# What stands where


def _axes(engine: Engine) -> Floats:
    """The matrix that turns Blender's axes into the engine's."""
    out = np.eye(4)
    out[:3, :3] = np.array(EXPORT_SETTINGS[engine.key]["blender_to_engine"], dtype=np.float64)
    return out


def _numbers_of(engine: Engine, places: Sequence[Floats] | Floats, *, aims: bool = False) -> Floats:
    """
    Matrices as the engine's link reads them, one row each: for Godot the three axes and the location, for Unity the
    location, the rotation (x, y, z, w) and the scale.

    :param aims: They are of lights, which look down their own -Z in Blender and Godot, and along +Z in Unity.
    """
    axes = _axes(engine)
    world = np.asarray(places, dtype=np.float64)
    if not aims:
        there = axes @ world @ np.linalg.inv(axes)
    elif engine.key == "GODOT":
        there = axes @ world
    else:
        there = axes @ world @ np.diag((1.0, 1.0, -1.0, 1.0))
    linear, location = there[:, :3, :3], there[:, :3, 3]
    if engine.key == "GODOT":
        out = np.concatenate([linear.transpose(0, 2, 1).reshape(-1, 9), location], axis=1)
    else:
        scale = np.linalg.norm(linear, axis=1)
        turned = linear / np.where(scale == 0.0, 1.0, scale)[:, None, :]
        mirrored = np.linalg.det(turned) < 0.0
        turned[mirrored] *= -1.0
        scale[mirrored] *= -1.0
        out = np.concatenate([location, quaternions(turned), scale], axis=1)
    return np.round(out, 5) + 0.0


def _rigid(place: Floats) -> Floats:
    """``place`` without its scale."""
    from mathutils import Matrix

    at, turn, _scale = Matrix(place.tolist()).decompose()
    return np.array(Matrix.LocRotScale(cast(Any, at), turn, None), dtype=np.float64)


def _light(placed: Placed) -> dict[str, Any]:
    """A light as both engines have them: ``energy`` is what a white surface facing it shows from a metre away."""
    light: Any = placed.obj.data
    colour = np.array(light.color, dtype=np.float64)
    if light.use_temperature:
        colour *= np.array(light.temperature_color, dtype=np.float64)
    strength = float(light.energy) * 2.0 ** float(light.exposure) * float(np.max(colour))
    energy = strength / {'SUN': math.pi, 'AREA': math.pi ** 2}.get(light.type, 4.0 * math.pi ** 2)
    out: dict[str, Any] = {
        "type": str(light.type), "color": [round(float(each), 5) for each in colour / max(float(np.max(colour)), 1e-9)],
        "energy": round(energy, 5), "range": 0.0, "angle": 0.0, "blend": 0.0, "size": [0.0, 0.0],
        "shadow": bool(light.use_shadow)}
    if light.type != 'SUN':
        reach = float(light.cutoff_distance) if light.use_custom_distance else math.sqrt(energy / _DIM)
        out["range"] = round(min(max(reach, 1.0), _FARTHEST), 3)
    if light.type == 'SPOT':
        out["angle"], out["blend"] = round(math.degrees(light.spot_size), 3), round(float(light.spot_blend), 4)
    if light.type == 'AREA':
        size = np.linalg.norm(placed.place[:3, :3], axis=0)[:2] * (
            light.size, light.size_y if light.shape in ('RECTANGLE', 'ELLIPSE') else light.size)
        out["size"] = [round(float(each), 4) for each in size]
    return out


def _called(name: str, taken: set[str]) -> str:
    """``name`` as something can be called in both engines, unlike those ``taken`` beside it."""
    stem = re.sub(r'[.:@/\\"%]', "_", name).strip() or "Thing"
    name, count = stem, 1
    while name.lower() in taken:
        count += 1
        name = f"{stem}_{count}"
    taken.add(name.lower())
    return name


@dataclass
class _Standing:
    """Something that stands somewhere."""

    name: str
    kind: str
    #: The model or figure it shows.
    of: str
    place: Floats
    holder: str = ""
    light: dict[str, Any] | None = None


def _things(plan: _Plan) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """What stands in the level: each object by its name, and what one object put there under that object's. What
    objects put there in great numbers comes by itself, by their names: of many of one model, those in each square as
    one."""
    engine = plan.setting.engine
    all_of_them = [_Standing(who, "model", name, place, holder)
                   for name, model in plan.models.items() if name in plan.state["models"]
                   for place, (who, holder) in zip(model.places, model.who, strict=True)]
    all_of_them += [_Standing(figure.armature.name, "figure", name, unscaled(figure.place))
                    for name, figure in plan.figures.items() if name in plan.state["figures"]]
    all_of_them += [_Standing(each.obj.name, "light", "", _rigid(each.place), each.holder, _light(each))
                    for each in plan.lights]
    all_of_them += [_Standing(each.obj.name, "empty", "", each.place) for each in plan.empties]
    out: list[dict[str, Any]] = []
    scattered: dict[str, list[dict[str, Any]]] = {}
    taken: set[str] = set()

    def thing(standing: _Standing, parent: str, beside: set[str], inside: Floats | None = None) -> dict[str, Any]:
        place = standing.place if inside is None else inside @ standing.place
        made: dict[str, Any] = {"name": _called(standing.name, beside), "parent": parent, "kind": standing.kind,
                                "of": standing.of,
                                "place": _numbers_of(engine, [place], aims=standing.light is not None)[0].tolist()}
        if standing.light is not None:
            made["light"] = standing.light
        return made

    for standing in sorted((each for each in all_of_them if not each.holder), key=lambda each: each.name):
        out.append(thing(standing, "", taken))
        plan.called[standing.name] = out[-1]["name"]
    held: dict[str, list[_Standing]] = {}
    for standing in all_of_them:
        if standing.holder:
            held.setdefault(standing.holder, []).append(standing)
    for holder, inside in sorted(held.items()):
        obj = bpy.data.objects.get(holder)
        frame = np.eye(4) if obj is None else _rigid(np.array(obj.matrix_world, dtype=np.float64))
        group = _called(holder if _called(holder, set()).lower() not in taken else f"{holder} instances", taken)
        by_model: dict[str, list[_Standing]] = {}
        for standing in inside:
            by_model.setdefault(standing.of, []).append(standing)
        many = any(name and len(some) > _MANY for name, some in by_model.items())
        out.append({"name": group, "parent": "", "kind": "scattered" if many else "group", "of": group if many else "",
                    "place": _numbers_of(engine, [frame])[0].tolist()})
        into, parent = (scattered.setdefault(group, []), "") if many else (out, group)
        back, beside = np.linalg.inv(frame), set[str]()
        for name, some in sorted(by_model.items()):
            if not name or len(some) <= _MANY:
                into += [thing(standing, parent, beside, back) for standing in some]
                continue
            places = np.stack([standing.place for standing in some])
            cells = np.floor(places[:, :2, 3] / plan.setting.side).astype(np.int64)
            for x, y in np.unique(cells, axis=0).tolist():
                rows = _numbers_of(engine, back @ places[(cells[:, 0] == x) & (cells[:, 1] == y)])
                rows = rows[np.lexsort(rows.T[::-1])]
                if engine.key == "GODOT":  # as its MultiMesh has them: row by row
                    rows = rows[:, (0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11)]
                into.append({"name": _called(f"{name} {x} {y}", beside), "parent": parent, "kind": "many", "of": name,
                             "place": _numbers_of(engine, [np.eye(4)])[0].tolist(),
                             "rows": rows.ravel().tolist()})
    return out, scattered


def _slots(entry: Mapping[str, Any]) -> list[dict[str, str]]:
    return [{"slot": slot, "material": material} for slot, material in entry["slots"].items()]


def _file(plan: _Plan, name: str, things: list[dict[str, Any]]) -> str:
    """A level's file, or that of what is scattered: what stands there, and the files that takes."""
    setting = plan.setting
    many = {thing["of"] for thing in things if thing["kind"] == "many"}
    used = {thing["of"] for thing in things}
    level: dict[str, Any] = {"format": "AGENT_LEVEL", "version": 1, "name": name}
    for kind in ("models", "figures"):
        level[kind] = []
        for each, entry in plan.state[kind].items():
            if each not in used:
                continue
            about: dict[str, Any] = {"name": each, "file": entry["file"]}
            if setting.engine.key == "UNITY":
                hulls = f"{kind}/{each}_Collision.fbx"
                about["collision"] = hulls if hulls in entry["files"] else ""
                about["solid"] = kind == "models" and _solid(setting, entry["sources"])
                about["slots"], about["moves"] = _slots(entry), entry["moves"]
            elif each in many:
                about["hash"] = entry["hash"]  # their mesh is in the level itself, which is taken in again with it
            level[kind].append(about)
    level["scattered"] = [{"name": thing["of"], "file": f"scattered/{thing['of']}.blenderscatter"}
                          for thing in things if thing["kind"] == "scattered"]
    level["things"] = things
    return json.dumps(level, ensure_ascii=False, separators=(",", ":")).replace('{"name"', '\n{"name"') + "\n"


def _level(plan: _Plan) -> None:
    """What stands where, and what of that changed."""
    state = plan.state
    things, scattered = _things(plan)
    plan.levels = {f"scattered/{name}.blenderscatter": _file(plan, name, inside) for name, inside in scattered.items()}
    plan.levels[f"{plan.setting.name}.blenderlevel"] = _file(plan, plan.setting.name, things)
    state["levels"] = {file: stamp(text.encode()) for file, text in plan.levels.items()}
    state["things"] = {"/".join(filter(None, (parent or thing["parent"], thing["name"]))): digest(thing)
                       for parent, inside in (("", things), *scattered.items()) for thing in inside}
    before = plan.before["things"]
    plan.todo["things"] = [key for key, made in state["things"].items() if before.get(key) != made]


# ---------------------------------------------------------------------------------------------
# The project


def _install(setting: _Setting) -> bool:
    """The link put into the project, or brought up to date there; whether anything was written."""
    engine = setting.engine
    there, source = setting.project.joinpath(*engine.link), _LINKS / engine.key.lower()
    new = not there.is_dir()
    wrote = False
    for file in sorted(path for path in source.rglob("*") if path.is_file()):
        target, contents = there / file.relative_to(source), file.read_bytes()
        if not target.is_file() or target.read_bytes() != contents:
            put(target, contents)
            wrote = True
    if new and engine.key == "GODOT":
        _enable(setting.project / "project.godot", "res://" + "/".join((*engine.link, "plugin.cfg")))
    return wrote


def _enable(project: Path, plugin: str) -> None:
    """``plugin`` ticked in a Godot project's settings, as Godot writes that; the rest is left as it is."""
    text = project.read_bytes().decode("utf-8")
    if plugin in text:
        return
    ends = "\r\n" if "\r\n" in text else "\n"
    section = re.search(r"(?m)^\[editor_plugins\][ \t]*\r?$", text)
    if section is None:
        text = (f"{text.rstrip()}{ends}{ends}[editor_plugins]{ends}{ends}"
                f"enabled=PackedStringArray({json.dumps(plugin)}){ends}")
    else:
        after = text[section.end():]
        stop = re.search(r"(?m)^\[", after)
        part, rest = (after, "") if stop is None else (after[:stop.start()], after[stop.start():])
        listed = re.search(r"(?m)^enabled=PackedStringArray\((.*)\)", part)
        if listed is None:
            part = f"{ends}{ends}enabled=PackedStringArray({json.dumps(plugin)}){part}"
        else:
            held = ", ".join(filter(None, (listed[1].strip(), json.dumps(plugin))))
            part = f"{part[:listed.start()]}enabled=PackedStringArray({held}){part[listed.end():]}"
        text = text[:section.end()] + part + rest
    put(project, text.encode("utf-8"))


def _write(plan: _Plan, grounds: Mapping[str, tuple[bpy.types.Object, Pixels]]) -> None:
    """All that changed: first what others are made of, the level after it, and last the word that there is something
    new, for which the link in the editor looks out."""
    setting, state = plan.setting, plan.state
    folder = setting.folder
    if not (folder / _HELD).is_file():  # so that a send that was broken off can be done again
        put(folder / _HELD, json.dumps({**plan.before, "format": SYNC_FORMAT, "scope": setting.scope}).encode())
    _tell(plan)
    for kind in ("pictures", "materials"):
        for name in plan.todo[kind]:
            entry = state[kind][name]
            try:
                contents = plan.make[f"{kind} {name}"]()
            except (OSError, RuntimeError, ValueError) as ex:
                plan.failed[f"{kind.removesuffix('s')} {name}"] = str(ex)
                entry["hash"] = ""  # tried again the next time
                continue
            beside = folder / f"{entry['file']}.import"
            if kind == "pictures" and setting.engine.key == "GODOT" and not beside.exists():
                at = "/".join((setting.there.rsplit("/", 1)[0], entry["file"]))
                put(beside, _godot_import(entry, at).encode())
            _into(plan, entry["file"], contents)
    _write_assets(plan, grounds)
    _level(plan)  # what could not be exported stands nowhere
    _tell(plan)
    for file, text in plan.levels.items():
        if state["levels"][file] != plan.before["levels"].get(file) or not (folder / file).is_file():
            _into(plan, file, text.encode())
    state["revision"] = plan.before["revision"] + 1
    _tidy(plan)
    put(folder / _HELD, json.dumps(state, indent=1).encode())
    put(folder / _COUNT, "\n".join((str(state["revision"]), *plan.wrote, "")).encode())


def _tell(plan: _Plan) -> None:
    """Unity told how the files are meant to be taken in: before they come, and again when it is known which did."""
    if plan.setting.engine.key != "UNITY":
        return
    state = plan.state
    about = {"files": sorted({*plan.levels, *(file for kind in KINDS[:-1] for entry in state[kind].values()
                                              for file in entry.get("files", [entry["file"]]))}),
             "pictures": [{key: entry[key] for key in ("file", "srgb", "normal", "cut")}
                          for entry in state["pictures"].values()],
             "models": [{"file": entry["file"], "slots": _slots(entry)}
                        for kind in ("models", "figures") for entry in state[kind].values()]}
    put(plan.setting.folder / _ABOUT, json.dumps(about, indent=1, ensure_ascii=False).encode())


def _into(plan: _Plan, file: str, contents: bytes) -> None:
    """A file of the level's written."""
    path = plan.setting.folder / file
    was = path.stat().st_mtime_ns // 10**9 if path.is_file() else 0
    put(path, contents)
    if path.stat().st_mtime_ns // 10**9 <= was:
        # Both editors see by a file's time that it is another, and Godot counts only the seconds.
        os.utime(path, (was + 1, was + 1))
    plan.wrote.append(file)


def _tidy(plan: _Plan) -> None:
    """The files of what is not in the scene any more, taken away with what the engine noted beside them: only those
    the state before names."""
    folder = plan.setting.folder
    had, now = ({**{file: "" for file in state["levels"]},
                 **{file: name for kind in KINDS[:-1] for name, entry in state[kind].items()
                    for file in entry.get("files", [entry["file"]])}} for state in (plan.before, plan.state))
    for file, name in had.items():
        if file in now or Path(file).is_absolute() or ".." in Path(file).parts:
            continue
        path = folder / file
        made = plan.before["materials"].get(name, {}).get("text") if file.startswith("materials/") else None
        if made is not None and path.is_file() and stamp(path.read_bytes()) != made:
            plan.kept[name] = f"changed in {plan.setting.engine.title}; Blender has it no more"
            continue
        for each in (path, path.with_name(path.name + ".import"), path.with_name(path.name + ".meta")):
            patiently(partial(each.unlink, missing_ok=True))


# ---------------------------------------------------------------------------------------------


def _planned(setting: _Setting, *, overwrite: bool, patience: float | None,
             draw: bool) -> tuple[_Plan, dict[str, tuple[bpy.types.Object, Pixels]]]:
    """The scene read, and set beside what the project holds. What has to be drawn for that is, while ``patience``
    lasts, unless ``draw`` is false."""
    before = _read(setting.folder)
    if before["revision"] and before["scope"] != setting.scope:
        what = "the whole scene" if before["scope"] is None else f"the collection {before['scope']!r}"
        raise ValueError(f"{setting.name!r} in this project was made from {what}: send something else under another "
                         "name, or what is not in it would go there")
    scope = None if setting.scope is None else bpy.data.collections[setting.scope]
    seen = gather(scope, terrain="MESH")
    sources = [[f"armature:{figure.armature.name}"] for figure in seen.figures]
    assets: list[tuple[list[str], Print]] = [
        *((model.sources, model.print.joined(chosen(setting.options, model.sources))) for model in seen.models),
        *((each, figure.print.joined(chosen(setting.options, each)))
          for each, figure in zip(sources, seen.figures, strict=True))]
    names = Names({**before["unused"], **before["models"], **before["figures"]})(assets)
    skipped = {why: what for why, what in seen.skipped.items() if why != "lights are made in the engine"}
    painter = Painter(setting.detail if able() else "NONE",
                      {key: each["print"] for key, each in before["drawn"].items()},
                      {key: each["through"] for key, each in before["drawn"].items()}, setting.engine.key == "UNITY")
    plan = _Plan(setting, before, dict(zip(names[:len(seen.models)], seen.models, strict=True)),
                 dict(zip(names[len(seen.models):], seen.figures, strict=True)), skipped, painter,
                 lights=seen.lights, empties=seen.empties)
    plan.state = {"format": SYNC_FORMAT, "version": 1, "exported": EXPORTED, "engine": setting.engine.key,
                  "name": setting.name, "revision": before["revision"], "scope": setting.scope, "solid": setting.solid,
                  "cell_size": setting.side}
    # Without drawing, a landscape's ground still has its colours.
    grounds = {name: found for name, model in plan.models.items()
               if painter.detail == "NONE" and (found := _ground(model)) is not None}
    prints = dict(zip(names, assets, strict=True))
    for name, model in plan.models.items():
        if name not in grounds:
            painter.model(name, model, prints[name][1], before["models"].get(name))
    for name, figure in plan.figures.items():
        painter.figure(name, figure)
    if draw:
        painter.draw(lambda key: all((setting.folder / file).is_file() for file in before["drawn"][key]["files"]),
                     patience)
    plan.failed |= {f"the look of {key.removeprefix('material:')}": why for key, why in painter.failed.items()}
    _plan_assets(plan, prints, _plan_materials(plan, grounds), grounds)
    if not overwrite:
        _spare(plan)
    else:
        plan.todo["materials"] = list(plan.state["materials"])
    _level(plan)
    return plan, grounds


class Sent(NamedTuple):
    """What ``deliver`` sent, for what is made to go with it."""

    #: What ``send`` tells.
    told: dict[str, Any]
    #: The project's folder, and the level's in it.
    project: Path
    folder: Path
    #: The level's file as the engine calls it.
    level: str
    #: What the level calls each object that stands in it by itself.
    called: dict[str, str]
    #: The models and figures by what the project calls them, and what the project holds of them.
    models: dict[str, Model]
    figures: dict[str, Figure]
    state: dict[str, Any]
    #: What was drawn for them.
    painter: Painter


def send(engine: str, *, overwrite: bool, dry_run: bool, patience: float | None, **given: Any) -> dict[str, Any]:
    """``sync.send`` for the ``ENGINES`` of this module."""
    return deliver(engine, overwrite=overwrite, dry_run=dry_run, patience=patience, **given).told


def deliver(engine: str, *, overwrite: bool = False, dry_run: bool = False, patience: float | None = None,
            keep: bool = True, **given: Any) -> Sent:
    """
    ``send``, with what it knows of the level it sent.

    :param keep: Have the scene remember where it was sent and how, for the next time. If not, what it remembers of
        that does not count here either.
    """
    setting = _setting(ENGINES[engine], {**dict.fromkeys(_GIVEN), **given}, anew=not keep)
    plan, grounds = _planned(setting, overwrite=overwrite, patience=patience, draw=not dry_run)
    gone = {kind: sorted(each for each in plan.before[kind] if each not in plan.state[kind]) for kind in KINDS}
    changed = any(plan.todo.values()) or any(gone.values()) or plan.state["levels"] != plan.before["levels"]
    first = plan.before["revision"] == 0
    if not dry_run:
        if keep:
            remember(setting.remembered)
        installed = _install(setting)
        if changed:
            _write(plan, grounds)
        elif installed:
            put(setting.folder / _COUNT, f"{plan.state['revision']}\n".encode())
    failed = {name.split(" ", 1)[-1] for name in plan.failed} | set(plan.failed)
    told = {
        "engine": engine, "name": setting.name, "folder": str(setting.folder), "script": "", "command": "",
        "revision": plan.state["revision"], "changed": changed, "written": changed and not dry_run,
        "sent": {kind: [each for each in plan.todo[kind] if each not in failed] for kind in KINDS},
        "unchanged": {kind: len(plan.state[kind]) - sum(each in plan.state[kind] for each in plan.todo[kind])
                      for kind in KINDS},
        "gone": gone, "renamed": plan.renamed, "approximate": plan.approximate, "kept": plan.kept,
        "failed": plan.failed, "skipped": plan.skipped, **plan.painter.told(),
        "next": _next(setting.engine, setting.name) if first or not _answer(setting.folder) else "",
    }
    return Sent(told, setting.project, setting.folder, setting.there, plan.called, plan.models,
                plan.figures, plan.state, plan.painter)


def _answer(folder: Path) -> dict[str, Any]:
    """What the link in the editor last said; {} before it did."""
    try:
        said = cast(object, json.loads((folder / _ANSWER).read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return cast(dict[str, Any], said) if isinstance(said, dict) else {}


def status(engine: str, folder: object = None, name: object = None) -> dict[str, Any]:
    """``sync.status`` for the ``ENGINES`` of this module."""
    was: dict[str, Any] = dict(remembered().get(engine) or {})
    if folder is None:
        folder = was.get("folder")
        if folder is None:
            raise ValueError(f"this scene was not sent to {ENGINES[engine].title} yet: send it first, or name a "
                             "project")
    path = _project(folder, ENGINES[engine]).joinpath(*ENGINES[engine].home, name_of(name, was))
    if not (path / _HELD).is_file():
        raise ValueError(f"{path} holds nothing sent from here: send the scene there first")
    state, answer = read_state(path / _HELD), _answer(path)
    return {"engine": engine, "name": state["name"], "folder": str(path), "script": "", "command": "",
            "revision": state["revision"], "holds": {kind: len(state[kind]) for kind in KINDS},
            "unused": sorted(state["unused"]), "waiting": waiting_of(state), "answer": answer,
            "next": "" if answer else _next(ENGINES[engine], state["name"])}
