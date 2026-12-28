# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The bpy stubs leave custom properties and collections untyped.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
A scene kept the same in a game engine: ``send`` writes what changed since the last time, and nothing else, and the
engine takes that up while it is open::

    agent.export.sync.send(engine="GODOT", folder="/games/harbour", name="Harbour")   # the first time; then just send()

- **What goes.** Every mesh the viewport shows, once however often it is seen, and where each of them is; armatures with
  the meshes they deform and their actions; materials, as colours, numbers and image files. Cameras, volumes and
  particles do not, nor keyframes of objects.
- **What a change costs.** Moving a tree sends where it is; painting a material sends that material; sculpting a rock
  sends the rock. A mesh or material that is renamed keeps the name it has in the engine.

**Godot and Unity** (``_project``): ``folder`` is the project's. The level goes to a folder of it as one thing to drag
into a scene, where everything stands under its name in Blender, with lights and empties, and what one object scattered
together. Materials that only Blender can draw are drawn onto pictures (``_drawn``): ``detail`` says how finely, and with
``patience`` it is done in steps. The first time, a small link for the editor is put into the project, which has it take
in each ``send`` while it is open. What somebody changes or adds where they use the level is theirs and stays, as with
any imported model.

**Unreal** (this module): ``folder`` is any folder, and the script written there brings an open level up to date: in the
Output Log, ``py "<folder>/sync_Harbour.py"``, or with ``watch`` after it, once: Unreal then takes each ``send`` by
itself. Things are put together in square cells that World Partition streams, a landscape's ground becomes an Unreal landscape,
and lights stay behind. The script changes only what was sent, loading only the actors of the cells concerned. What
somebody changed, added or deleted in Unreal stays as it is and is told of (``status``), also where Blender changed the
same thing; ``py "<script>" overwrite`` takes Blender's instead. It never deletes an asset.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import number, shown
from .._result import returns
from ._fingerprint import Print, digest
from ._gathered import (
    EXPORTED,
    Figure,
    Land,
    Model,
    gather,
    laid_first,
    lay_first,
    snapshot,
)
from ._lands import COLOURS, HEIGHTS, write_land
from ._looks import look, stamp
from ._project import ENGINES as PROJECTS
from ._project import send as send_to_project
from ._project import status as status_of_project
from ._shared import (
    SYNC_FORMAT,
    Names,
    as_print,
    aside,
    at_origin,
    chosen,
    compared,
    name_of,
    options_of,
    put,
    quaternions,
    read_state,
    remember,
    remembered,
    scope_of,
    stand_in,
    unscaled,
)
from .engines import _unit_settings, export_asset  # pyright: ignore[reportPrivateUsage]

__all__ = ("SYNC_FORMAT", "send", "status")

#: The file a folder's state is in.
_STATE = "sync.json"
#: What the Unreal script writes beside it.
_ANSWER = "unreal.json"
_SCRIPT = Path(__file__).with_name("_sync_ue.py")
_ENGINES = ("UNREAL", *PROJECTS)
_TERRAINS = ("LANDSCAPE", "MESH")
#: What of ``export_asset`` can be set for one model or figure.
_OPTIONS = ("lods", "collision", "animations", "textures", "check_first", "toon", "physics", "springs", "cloth",
            "chains", "unit_bones")
_SIDE = 128.0

Floats = npt.NDArray[np.float64]


# ---------------------------------------------------------------------------------------------
# Where things are


def _rows(places: Sequence[Floats]) -> Floats:
    """
    World matrices in Unreal's axes and centimetres, one row each: location, rotation (x, y, z, w) and scale, as
    ``export_layout`` gives them, rounded to what the eye cannot see so that they compare.
    """
    world = np.asarray(places, dtype=np.float64)
    axes = np.diag((1.0, -1.0, 1.0))
    linear = axes @ world[:, :3, :3] @ axes
    scale = np.linalg.norm(linear, axis=1)
    turned = linear / np.where(scale == 0.0, 1.0, scale)[:, None, :]
    mirrored = np.linalg.det(turned) < 0.0
    turned[mirrored] *= -1.0
    scale[mirrored] *= -1.0
    location = world[:, :3, 3] @ axes * 100.0
    out = np.concatenate([np.round(location, 2), np.round(quaternions(turned), 6), np.round(scale, 5)], axis=1) + 0.0
    return out[np.lexsort(out.T[::-1])]


def _cells(models: Mapping[str, Model], side: float) -> dict[str, dict[str, Any]]:
    """What stands in each cell: ``"x,y"`` to its ``corner`` in Unreal and each model's ``rows`` there."""
    cells: dict[str, dict[str, Any]] = {}
    for name, model in sorted(models.items()):
        rows = _rows(model.places)
        at = np.floor(np.stack([rows[:, 0], -rows[:, 1]], axis=1) / (100.0 * side)).astype(np.int64)
        for x, y in np.unique(at, axis=0).tolist():
            here = rows[(at[:, 0] == x) & (at[:, 1] == y)]
            cell = cells.setdefault(f"{x},{y}", {"corner": [x * side * 100.0, -y * side * 100.0, 0.0], "models": {}})
            held = here.tolist()
            cell["models"][name] = {"hash": digest(held), "rows": held}
    return dict(sorted(cells.items()))


# ---------------------------------------------------------------------------------------------
# Writing assets


# ---------------------------------------------------------------------------------------------
# The folder


@dataclass
class _Setting:
    """How a scene is sent."""

    folder: Path
    name: str
    side: float
    terrain: str
    scope: str | None
    options: dict[str, dict[str, Any]]
    #: The same, for the scene to remember.
    remembered: dict[str, Any]


@dataclass
class _Plan:
    """What the scene holds now beside what the folder does."""

    setting: _Setting
    before: dict[str, Any]
    models: dict[str, Model]
    figures: dict[str, Figure]
    lands: dict[str, Land]
    materials: dict[str, bpy.types.Material]
    skipped: dict[str, list[str]]
    #: Each entry as it will be in the state, and the names that are to be written.
    state: dict[str, Any] = field(default_factory=dict[str, Any])
    todo: dict[str, list[str]] = field(default_factory=dict[str, list[str]])
    renamed: dict[str, str] = field(default_factory=dict[str, str])
    failed: dict[str, str] = field(default_factory=dict[str, str])


def _read_state(folder: Path) -> dict[str, Any]:
    """The state in ``folder``; an empty one when it holds none."""
    path = folder / _STATE
    if not path.is_file():
        return {"revision": 0, "models": {}, "figures": {}, "materials": {}, "pictures": {}, "lands": {}, "cells": {},
                "unused": {}}
    return read_state(path)


def _setting(folder: object, name: object, given: object, cell_size: object, terrain: object,
             options: object) -> _Setting:
    """The settings given, those not given as they were the last time."""
    was = remembered()
    scope, name = scope_of(given, was), name_of(name, was)
    folder = folder if folder is not None else was.get("folder") or (f"//{name}_unreal" if bpy.data.filepath else None)
    if folder is None:
        raise ValueError("say which folder to send to: the file is not saved, so there is none beside it")
    if not isinstance(folder, str | os.PathLike) or not str(folder).strip():
        raise ValueError(f"folder must be the path of a folder, not {shown(folder)}")
    if str(folder).startswith("//") and not bpy.data.filepath:
        raise ValueError(f"{str(folder)!r} is beside the .blend file, and this one is not saved: save it, or give a "
                         "whole path")
    side = number(was.get("cell_size", _SIDE) if cell_size is None else cell_size, "cell_size", low=1.0)
    ground = was.get("terrain") or _TERRAINS[0] if terrain is None else terrain
    if not isinstance(ground, str) or ground.upper() not in _TERRAINS:
        raise ValueError(f"terrain must be one of {', '.join(_TERRAINS)}, not {shown(ground)}")
    single = options_of(json.loads(was.get("options") or "{}") if options is None else options, _OPTIONS)
    path = Path(os.path.normpath(bpy.path.abspath(str(folder))))
    if not path.is_absolute():
        raise ValueError(f"folder must be a whole path, or begin with // for one beside the .blend file, not "
                         f"{str(folder)!r}")
    return _Setting(path, name, side, ground.upper(), scope, single, {
        **was, "engine": "UNREAL", "folder": str(folder), "name": name, "cell_size": side, "terrain": ground.upper(),
        "collection": scope or "", "options": json.dumps(single, default=str)})


def _planned(setting: _Setting) -> _Plan:
    """The scene read, and set beside what the folder holds."""
    before = _read_state(setting.folder)
    if before["revision"] and (before["name"] != setting.name or before["scope"] != setting.scope):
        what = "the whole scene" if before["scope"] is None else f"the collection {before['scope']!r}"
        raise ValueError(f"{setting.folder} holds {before['name']!r}, made from {what}: send something else to a folder "
                         "of its own, or Unreal would take what is not in it for deleted")
    scope = None if setting.scope is None else bpy.data.collections[setting.scope]
    seen = gather(scope, terrain=setting.terrain)
    figure_sources = [[f"armature:{figure.armature.name}"] for figure in seen.figures]
    assets: list[tuple[list[str], Print]] = [
        *((model.sources, model.print.joined(chosen(setting.options, model.sources))) for model in seen.models),
        *((sources, figure.print.joined(chosen(setting.options, sources)))
          for sources, figure in zip(figure_sources, seen.figures, strict=True))]
    known = {**before["unused"], **before["models"], **before["figures"]}
    names = Names(known)(assets)
    models = dict(zip(names[:len(seen.models)], seen.models, strict=True))
    figures = dict(zip(names[len(seen.models):], seen.figures, strict=True))
    lands = dict(zip(Names(before["lands"])([([f"land:{land.terrain.name}"], land.print.joined(land.place))
                                              for land in seen.lands]), seen.lands, strict=True))
    used: dict[str, bpy.types.Material] = {}
    for material in (*(each for model in seen.models for each in model.materials),
                     *(slot.material for figure in seen.figures for mesh in figure.meshes
                       for slot in mesh.material_slots
                       if not chosen(setting.options, [f"armature:{figure.armature.name}"]).get("toon"))):
        if material is not None:
            used[material.name_full] = material
    plan = _Plan(setting, before, models, figures, lands, {}, seen.skipped)
    plan.state = {"format": SYNC_FORMAT, "version": 1, "exported": EXPORTED, "name": setting.name,
                  "content": f"/Game/{setting.name}", "revision": before["revision"], "scope": setting.scope,
                  "cell_size": setting.side, "terrain": setting.terrain}
    _plan_materials(plan, [used[name] for name in sorted(used)])
    _plan_assets(plan, dict(zip(names, assets, strict=True)))
    _plan_lands(plan)
    cells = _cells(models, setting.side)
    held: dict[str, dict[str, Any]] = {
        key: {"file": f"cells/{key.replace(',', '_')}.json", "corner": cell["corner"],
              "count": sum(len(each["rows"]) for each in cell["models"].values()),
              "hash": digest([(name, each["hash"]) for name, each in cell["models"].items()])}
        for key, cell in cells.items()}
    plan.state["cells"] = held
    plan.todo["cells"] = [key for key, cell in held.items()
                          if before["cells"].get(key, {}).get("hash") != cell["hash"]
                          or not (setting.folder / cell["file"]).is_file()]
    plan.state["_cells"] = cells
    return plan


def _plan_assets(plan: _Plan, assets: Mapping[str, tuple[list[str], Print]]) -> None:
    """The entries of models and figures, and which of them are to be exported."""
    before, folder = plan.before, plan.setting.folder
    slots = {material.name_full: name for name, material in plan.materials.items()}
    for kind, held in (("models", plan.models), ("figures", plan.figures)):
        plan.state[kind] = {}
        plan.todo[kind] = []
        for name in held:
            sources, made = assets[name]
            was = before[kind].get(name)
            stem = f"{kind}/{name}"
            prefix = "SM_" if kind == "models" else "SK_"
            entry: dict[str, Any] = {
                "sources": sources, "print": made.as_dict(), "hash": made.exact,
                "script": f"{stem}/import_{name}.py", "asset": f"{plan.state['content']}/{name}/{prefix}{name}"}
            if was is not None and compared(was).same(made) and (folder / entry["script"]).is_file():
                entry["print"], entry["hash"] = was["print"], was["hash"]  # noise in the last bits is no change
            else:
                plan.todo[kind].append(name)
            if kind == "models":
                shown_with = plan.models[name].materials
            else:
                figure = plan.figures[name]
                shown_with = [slot.material for mesh in figure.meshes for slot in mesh.material_slots]
                entry["place"] = _rows([unscaled(figure.place)])[0].tolist()
            entry["toon"] = bool(chosen(plan.setting.options, sources).get("toon"))
            entry["slots"] = {} if entry["toon"] else {each.name: slots[each.name_full]
                                                       for each in shown_with if each is not None}
            plan.state[kind][name] = entry
            old = None if was is None else was["sources"][0]
            if old is not None and old not in sources:
                plan.renamed[old.split(":", 1)[-1]] = sources[0].split(":", 1)[-1]
    now = {**plan.state["models"], **plan.state["figures"]}
    plan.state["unused"] = {
        name: {"sources": entry["sources"], "print": entry["print"], "asset": entry["asset"]}
        for name, entry in sorted({**before["unused"], **before["models"], **before["figures"]}.items())
        if name not in now}


def _plan_materials(plan: _Plan, materials: Sequence[bpy.types.Material]) -> None:
    """Each material as a plain surface, and the images those take."""
    before, state = plan.before, plan.state
    seen_behind = {material.name_full for model in plan.models.values() for index, material in enumerate(model.materials)
                   if material is not None and index in model.open}
    seen_behind.update(*(figure.open for figure in plan.figures.values()))
    looks = [look(material) for material in materials]
    images = {picture.image.name_full: picture for each in looks for picture in each.pictures.values()}
    normals = {each.pictures["normal"].image.name_full for each in looks if "normal" in each.pictures}
    # The channel that cuts something out, to be kept as full of holes, and no fuller, in the small copies for far off.
    cuts = {each.pictures["opacity"].image.name_full: each.pictures["opacity"].channel or 0
            for each in looks if each.blend == "MASKED"}
    held: dict[str, tuple[bytes, str]] = {}
    with tempfile.TemporaryDirectory(prefix="agent_sync_") as spare:
        for name, picture in sorted(images.items()):
            try:
                held[name] = picture.contents(Path(spare))
            except (OSError, RuntimeError, ValueError) as ex:
                plan.failed[f"image {name}"] = str(ex)
    shows = {name: as_print(stamp(contents), images[name].srgb, name in normals, *([cuts[name]] if name in cuts else []))
             for name, (contents, _suffix) in held.items()}
    files = Names(before["pictures"], "T_")([([f"image:{name}"], made) for name, made in shows.items()])
    by_image = dict(zip(shows, files, strict=True))
    pictures: dict[str, dict[str, Any]] = {
        file: {"sources": [f"image:{name}"], "print": shows[name].as_dict(), "hash": shows[name].exact,
               "file": f"pictures/{file}{held[name][1]}", "srgb": images[name].srgb and name not in normals,
               "normal": name in normals, "cut": cuts.get(name)}
        for name, file in by_image.items()}
    state["pictures"] = pictures
    state["_contents"] = {file: held[name][0] for name, file in by_image.items()}
    plan.todo["pictures"] = [
        name for name, entry in pictures.items()
        if before["pictures"].get(name, {}).get("hash") != entry["hash"]
        or not (plan.setting.folder / entry["file"]).is_file()]
    entries: list[dict[str, Any]] = []
    for source, seen in zip(materials, looks, strict=True):
        entry: dict[str, Any] = {
            "color": [round(each, 5) for each in seen.color], "roughness": round(seen.roughness, 4),
            "metallic": round(seen.metallic, 4), "emission": [round(each, 5) for each in seen.emission],
            "opacity": round(seen.opacity, 4), "blend": seen.blend,
            "two_sided": source.name_full in seen_behind and not seen.culled,
            "pictures": {what: {"picture": by_image[picture.image.name_full], "channel": picture.channel,
                                "repeats": list(picture.repeats)}
                         for what, picture in sorted(seen.pictures.items()) if picture.image.name_full in by_image}}
        made = as_print(entry)
        entries.append({**entry, "print": made.as_dict(), "hash": made.exact, "approximate": seen.approximate,
                        "sources": [f"material:{source.name_full}"]})
    names = Names(before["materials"], "MI_")([(entry["sources"], Print(entry["hash"], entry["hash"]))
                                                for entry in entries])
    plan.materials = dict(zip(names, materials, strict=True))
    state["materials"] = dict(zip(names, entries, strict=True))
    plan.todo["materials"] = [name for name, entry in state["materials"].items()
                              if before["materials"].get(name, {}).get("hash") != entry["hash"]]


def _plan_lands(plan: _Plan) -> None:
    plan.state["lands"] = {}
    plan.todo["lands"] = []
    for name, land in plan.lands.items():
        was = plan.before["lands"].get(name)
        made = land.print.joined(land.place)
        entry: dict[str, Any] = {"sources": [f"land:{land.terrain.name}"], "print": made.as_dict(), "hash": made.exact,
                                 "file": f"lands/{name}/{HEIGHTS}", "colours": f"lands/{name}/{COLOURS}"}
        if (was is not None and was["hash"] == made.exact and (plan.setting.folder / entry["file"]).is_file()):
            entry = was
        else:
            plan.todo["lands"].append(name)
        plan.state["lands"][name] = entry


# ---------------------------------------------------------------------------------------------
# Writing


def _write_assets(plan: _Plan) -> None:
    """The models and figures that changed. One that cannot be exported is told of and left as it was."""
    folder = plan.setting.folder
    wanted = {plan.models[name].sources[0]: name for name in plan.todo["models"]}
    if wanted:
        meshes = snapshot(list(wanted))
        try:
            with aside() as scene:
                for source, name in wanted.items():
                    mesh = meshes.pop(source)
                    lay_first(mesh)
                    with stand_in(scene, name, mesh, plan.models[name].owner) as stand:
                        _export(plan, "models", name, [stand], folder)
        finally:
            bpy.data.batch_remove(list(meshes.values()))
    for name in plan.todo["figures"]:
        figure = plan.figures[name]
        # The toon materials read each UV map themselves.
        with at_origin(figure), contextlib.nullcontext() if plan.state["figures"][name]["toon"] else laid_first(figure):
            _export(plan, "figures", name, [figure.armature, *figure.meshes], folder)


def _export(plan: _Plan, kind: str, name: str, objects: list[bpy.types.Object], folder: Path) -> None:
    given = chosen(plan.setting.options, plan.state[kind][name]["sources"])
    try:
        _ = export_asset(objects, target="UE5", out_dir=str(folder / kind / name), name=name, **given)
    except (OSError, RuntimeError, TypeError, ValueError) as ex:
        plan.failed[name] = str(ex)
        was = plan.before[kind].get(name)
        if was is None:
            del plan.state[kind][name]
        else:  # as it was the last time, and tried again the next
            plan.state[kind][name] = {**plan.state[kind][name], "print": was["print"], "hash": was["hash"]}


def _write(plan: _Plan) -> None:
    """All that changed, the state last: until it is there, Unreal sees the folder as it was."""
    folder, state = plan.setting.folder, plan.state
    folder.mkdir(parents=True, exist_ok=True)
    contents, cells = state.pop("_contents"), state.pop("_cells")
    _write_assets(plan)
    for name in plan.todo["pictures"]:
        put(folder / state["pictures"][name]["file"], contents[name])
    for name in plan.todo["lands"]:
        try:
            state["lands"][name].update(write_land(plan.lands[name], folder / "lands" / name,
                                                     plan.before["lands"].get(name)))
        except (OSError, RuntimeError, ValueError) as ex:
            plan.failed[name] = str(ex)
            del state["lands"][name]
    lost = [name for name in plan.models if name not in state["models"]]
    if lost:  # what could not be exported stands nowhere
        cells = _cells({name: model for name, model in plan.models.items() if name not in lost}, plan.setting.side)
        for key in list(state["cells"]):
            if key not in cells:
                del state["cells"][key]
            else:
                kept = cells[key]["models"]
                state["cells"][key].update(count=sum(len(each["rows"]) for each in kept.values()),
                                           hash=digest([(name, each["hash"]) for name, each in kept.items()]))
        plan.todo["cells"] = [key for key in plan.todo["cells"] if key in cells]
    for key in plan.todo["cells"]:
        put(folder / state["cells"][key]["file"], json.dumps(cells[key], separators=(",", ":")).encode())
    state["revision"] = plan.before["revision"] + 1
    script = _SCRIPT.read_text(encoding="utf-8").replace('\nWRITTEN_IN = ""\n', f"\nWRITTEN_IN = {str(folder)!r}\n", 1)
    put(folder / f"sync_{plan.setting.name}.py", script.encode())
    put(folder / _STATE, json.dumps(state, indent=1).encode())
    _tidy(plan)


def _tidy(plan: _Plan) -> None:
    """The files of what is not in the scene any more, taken away: only those the state before names."""
    folder, before, state = plan.setting.folder, plan.before, plan.state
    for kind in ("models", "figures", "lands"):
        for name in before[kind]:
            if name not in state[kind] and re.fullmatch(r"\w+", name):
                shutil.rmtree(folder / kind / name, ignore_errors=True)
    for kind in ("cells", "pictures"):
        now = {entry["file"] for entry in state[kind].values()}
        for entry in before[kind].values():
            if entry["file"] not in now and Path(entry["file"]).parts[0] == kind and ".." not in entry["file"]:
                (folder / entry["file"]).unlink(missing_ok=True)


# ---------------------------------------------------------------------------------------------


_KINDS = ("models", "figures", "materials", "pictures", "lands", "cells")


#: The kinds of things told of: ``lands`` and ``cells`` are Unreal's, ``things`` the others'.
_TOLD = ("models", "figures", "materials", "pictures", "lands?", "cells?", "things?")


def _engine(given: object) -> str:
    """The engine to send to: the one given, or the last time's."""
    if given is None:
        given = remembered().get("engine") or _ENGINES[0]
    if not isinstance(given, str) or given.upper() not in _ENGINES:
        raise ValueError(f"engine must be one of {', '.join(_ENGINES)}, not {shown(given)}")
    return given.upper()


@returns("engine", "name", "folder", "script", "command", "revision", "changed", "written", "sent", "unchanged", "gone",
         "renamed", "approximate", "drawn", "waiting", "kept", "failed", "skipped", "next",
         nested={"sent": _TOLD, "unchanged": _TOLD, "gone": _TOLD, "renamed": ("*",), "approximate": ("*",),
                 "kept": ("*",), "failed": ("*",), "skipped": ("*",)})
def send(collection: bpy.types.Collection | str | None = None, *, engine: str | None = None,
         folder: str | os.PathLike[str] | None = None, name: str | None = None, cell_size: float | None = None,
         terrain: str | None = None, solid: bool | None = None, options: Mapping[str, Mapping[str, Any]] | None = None,
         overwrite: bool = False, dry_run: bool = False, detail: str | None = None,
         patience: float | None = None) -> dict[str, Any]:
    """
    Write what changed in the scene since the last time to ``folder``, for the engine to take up (see the module).
    What is not given is as it was the last time; the scene remembers it, for each engine by itself.

    The scene is left as it was. A model that cannot be exported does not stop the rest: ``failed`` says why.

    :param collection: Send only what is in this collection, and what that puts in the scene; ``""``, and the first
        time by default: all that is seen. A level is for one collection, or the whole scene.
    :param engine: ``UNREAL`` (the first time by default), ``GODOT`` or ``UNITY``.
    :param folder: Where to; ``//`` at its start is beside the .blend file. Unreal: any folder, by default
        ``//<name>_unreal``. Godot and Unity: the project's own (or one in it), the first time always.
    :param name: What the level is called in the engine: its assets go to ``/Game/<name>``, ``res://blender/<name>`` or
        ``Assets/Blender/<name>``. By default the file's name.
    :param cell_size: How wide (m) the squares are that things are put together in: in Unreal all of them, 128 by
        default, as wide as its own streaming cells; in the others only what is scattered in great numbers, 64 by
        default. Another width sends them all again.
    :param terrain: Unreal only. ``LANDSCAPE``: a landscape's ground becomes an Unreal landscape, closed over the
        mouths of its caves. ``MESH``: a static mesh, open there, in one colour.
    :param solid: Godot and Unity only: whether one can walk on the models and bump into them, by default yes. A model
        with collision of its own (``make_collision``) has that; what is scattered in great numbers is never solid in
        Godot.
    :param options: How ``export_asset`` is to export one thing, by the name of its mesh, object or armature:
        ``{"Hero": {"toon": True, "textures": {...}, "physics": True}}``. Of its settings, ``lods``, ``collision``,
        ``animations``, ``check_first`` and ``springs``; for Unreal also ``textures``, ``toon``, ``physics``,
        ``cloth``, ``chains`` and ``unit_bones``, for the others ``solid``.
    :param overwrite: Godot only: write also the materials somebody changed there (``kept``). Unreal has a word for
        that after the command; in Unity the materials are Blender's.
    :param dry_run: Only say what would be sent.
    :param detail: Godot and Unity only: how finely materials that only Blender can draw (noise, wood grain, wear along edges) are drawn onto
        pictures for the engine: ``LOW``, ``NORMAL`` (by default: 256 pixels per metre, up to 2048 wide) or ``HIGH``
        (512, up to 4096). A model's are drawn again only when something that shows on them changes. ``NONE``: not at
        all; the engine gets one colour, as in the viewport.
    :param patience: The most seconds to spend on that now, one model at least. What is left is in ``waiting``, looks as
        it did or in one colour meanwhile, and is drawn when this is called again. By default, as long as it takes.
    :return: ``sent``, ``unchanged`` (how many) and ``gone``, each by kind: ``models``, ``figures``, ``materials``,
        ``pictures``, and Unreal's ``lands`` and ``cells`` or the others' ``things`` (what stands in the level, by its
        name); ``renamed`` (what it was called: what it is called now; the engine keeps its name); ``approximate``
        (materials with nodes only Blender can draw that are not drawn onto pictures, and the inputs those feed: the
        engine gets their viewport colour); ``drawn`` (the models and materials pictures were drawn of now) and
        ``waiting`` (those still to be); ``kept`` (materials left as somebody changed them in Godot); ``failed`` (what could not be exported,
        and why); ``skipped`` (why: which objects); ``changed`` and ``written`` (whether anything was, and whether
        files were); ``command``, to run in Unreal; ``next``: what the person has to do in the engine, "" when it
        follows by itself.
    :raises ValueError: For a folder that holds something else, a bad setting, or a scene without metres.
    :raises TypeError: For ``options`` that are none.
    """
    for what, value in (("dry_run", dry_run), ("overwrite", overwrite)):
        if not isinstance(cast(object, value), bool):  # MCP callers send any JSON type
            raise TypeError(f"{what} must be true or false, not {shown(value)}")
    if patience is not None:
        patience = number(patience, "patience", low=0.0)
    engine = _engine(engine)
    if bpy.context.mode != 'OBJECT':
        raise ValueError("leave Edit, Sculpt or Paint mode first: what is changed there is not in the scene yet")
    _unit_settings(bpy.context.scene)
    if engine != "UNREAL":
        return send_to_project(engine, overwrite=overwrite, dry_run=dry_run, collection=collection, folder=folder,
                               name=name, cell_size=cell_size, terrain=terrain, solid=solid, options=options,
                               detail=detail, patience=patience)
    for what, given in (("overwrite", overwrite), ("solid", solid is not None), ("detail", detail is not None)):
        if given:
            raise ValueError(f"{what} is not for Unreal"
                             + (': write "overwrite" after the command there' if overwrite else ""))
    plan = _planned(_setting(folder, name, collection, cell_size, terrain, options))
    gone = {kind: sorted(each for each in plan.before[kind] if each not in plan.state[kind]) for kind in _KINDS}
    changed = any(plan.todo.values()) or any(gone.values()) or _otherwise(plan)
    if not dry_run:
        remember(plan.setting.remembered)
        if changed:
            _write(plan)
    script = plan.setting.folder / f"sync_{plan.setting.name}.py"
    command = f'py "{script}"'
    return {
        "engine": engine, "name": plan.setting.name, "folder": str(plan.setting.folder), "script": str(script),
        "command": command, "revision": plan.state["revision"], "changed": changed, "written": changed and not dry_run,
        "sent": {kind: [each for each in plan.todo[kind] if each not in plan.failed] for kind in _KINDS},
        "unchanged": {kind: len(plan.state[kind]) - sum(each in plan.state[kind] for each in plan.todo[kind])
                      for kind in _KINDS},
        "gone": gone, "renamed": plan.renamed,
        "approximate": {plan.materials[each].name: entry["approximate"]
                        for each, entry in plan.state["materials"].items() if entry["approximate"]},
        "drawn": [], "waiting": [], "kept": {}, "failed": plan.failed, "skipped": plan.skipped,
        "next": _next(command),
    }


def _otherwise(plan: _Plan) -> bool:
    """Whether the state says anything else than before, though no file but its own is written for that: a figure
    stands elsewhere, a mesh wears another material, something was renamed."""
    def said(state: Mapping[str, Any]) -> str:
        return json.dumps({key: value for key, value in state.items() if key != "revision" and not key.startswith("_")},
                          sort_keys=True)

    return said(plan.before) != said(plan.state)


@returns("engine", "name", "folder", "script", "command", "revision", "holds", "unused", "waiting", "answer", "next",
         nested={"holds": _TOLD, "answer": ("*",)})
def status(folder: str | os.PathLike[str] | None = None, *, engine: str | None = None,
           name: str | None = None) -> dict[str, Any]:
    """
    What was sent to an engine, and what the engine last made of it.

    :param folder: Unreal's sync folder, or the Godot or Unity project. By default, where the scene is sent to.
    :param engine: By default, the one the scene was last sent to.
    :param name: Godot and Unity: which level of the project, by default the scene's.
    :return: ``holds`` (how many of each kind), ``unused`` (assets the scene has no more; they stay in Unreal),
        ``waiting`` (what of materials is still to be drawn onto pictures: ``send`` again) and
        ``answer``: what the engine's side last wrote, {} before it ran: the ``revision`` it took and its ``problems``;
        of Unreal also the ``level``, what it ``imported``, ``placed``, ``updated`` and ``removed``, what it ``kept``
        because it was changed there, and ``advice``; of the others the ``editor``'s version. ``next``: what the person
        has to do in the engine, "" when it follows by itself.
    :raises ValueError: For a folder without a sync in it.
    """
    engine = _engine(engine)
    if engine != "UNREAL":
        return status_of_project(engine, folder, name)
    if folder is None:
        folder = str(remembered().get("folder") or "")
        if not folder:
            raise ValueError("this scene was not sent anywhere yet: send it first, or name a folder")
    path = Path(os.path.normpath(bpy.path.abspath(str(folder))))
    state = _read_state(path)
    if not state["revision"]:
        raise ValueError(f"{path} holds no sync: send the scene there first")
    answer = path / _ANSWER
    said: object = {}
    if answer.is_file():
        with contextlib.suppress(OSError, UnicodeDecodeError, json.JSONDecodeError):  # Unreal is writing it
            said = json.loads(answer.read_text(encoding="utf-8"))
    script = path / f"sync_{state['name']}.py"
    return {"engine": engine, "name": state["name"], "folder": str(path), "script": str(script),
            "command": f'py "{script}"', "revision": state["revision"],
            "holds": {kind: len(state[kind]) for kind in _KINDS},
            "unused": sorted(entry["asset"] for entry in state["unused"].values()), "waiting": [],
            "answer": said if isinstance(said, dict) else {}, "next": _next(f'py "{script}"')}


def _next(command: str) -> str:
    return f"Open the level in Unreal and run {command} in its Output Log; with watch after it, once is enough."
