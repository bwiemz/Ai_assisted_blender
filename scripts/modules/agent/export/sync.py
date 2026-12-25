# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The bpy stubs leave custom properties and collections untyped.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
A scene kept the same in Unreal: ``send`` writes what changed since the last time, and nothing else, to a folder, and
the script beside it brings an open level up to date from there::

    agent.export.sync.send(folder="//unreal", name="Harbour")   # the first time; then just send()

and in Unreal's Output Log, ``py "<folder>/sync_Harbour.py"``, or with ``watch`` after it, once: Unreal then takes
each ``send`` by itself.

- **What goes.** Every mesh the viewport shows, once however often it is seen; where each of them is, in square cells
  that World Partition streams; armatures with the meshes they deform, as skeletal meshes; materials, as colours,
  numbers and image files; and a landscape's ground, as an Unreal landscape. Lights, cameras, volumes and particles do
  not.
- **What a change costs.** Moving a tree sends the cell it is in; painting a material sends that material; sculpting
  a rock sends the rock. A mesh, material or object that is renamed keeps the name it has in Unreal.
- **What Unreal does with it.** It changes only what was sent, loading only the actors of the cells concerned. What
  somebody changed, added or deleted in Unreal stays as it is and is told of (``status``), also where Blender changed
  the same thing; ``py "<script>" overwrite`` takes Blender's instead. It never deletes an asset.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import number, shown
from .._result import returns
from ._fingerprint import Print, digest
from ._gathered import EXPORTED, Figure, Land, Model, gather, snapshot
from ._lands import COLOURS, HEIGHTS, write_land
from ._looks import look, stamp
from ._records import KEYS, owned, record
from .engines import _unit_settings, export_asset  # pyright: ignore[reportPrivateUsage]

__all__ = ("SYNC_FORMAT", "send", "status")

#: The ``format`` of the file a folder's state is in, and that file's name.
SYNC_FORMAT = "AGENT_SYNC"
_STATE = "sync.json"
#: What the Unreal script writes beside it.
_ANSWER = "unreal.json"
#: The scene's custom property that remembers how it is sent.
_REMEMBERED = "agent_sync"
_SCRIPT = Path(__file__).with_name("_sync_ue.py")
_TERRAINS = ("LANDSCAPE", "MESH")
#: What of ``export_asset`` can be set for one model or figure.
_OPTIONS = ("lods", "collision", "animations", "textures", "check_first", "toon", "physics", "springs", "cloth",
            "chains", "unit_bones")
_SIDE = 128.0

Floats = npt.NDArray[np.float64]


# ---------------------------------------------------------------------------------------------
# Names that last


def _clean(name: str) -> str:
    """``name`` as an Unreal asset can be called."""
    for prefix in ("SM_", "SK_", "MI_", "T_"):
        name = name.removeprefix(prefix)
    return re.sub(r"[^A-Za-z0-9_]", "_", name).strip("_") or "Thing"


class _Names:
    """
    The names things have in Unreal. Each keeps the one it had, by what it comes from (its ``sources``), or by being
    the same as something that is not there any more under what it was called, which is a thing renamed; else it gets
    a new one.

    :param before: What had a name: each entry's ``sources`` and ``print``.
    """

    def __init__(self, before: Mapping[str, Mapping[str, Any]], prefix: str = "") -> None:
        self.before: Mapping[str, Mapping[str, Any]] = before
        self.prefix: str = prefix
        self.prints: dict[str, Print] = {name: _compared(entry) for name, entry in before.items()}
        self.by_source: dict[str, list[str]] = {}
        self.by_form: dict[str, list[str]] = {}
        for name, entry in before.items():
            for source in entry["sources"]:
                self.by_source.setdefault(source, []).append(name)
            self.by_form.setdefault(self.prints[name].form, []).append(name)

    def __call__(self, found: Sequence[tuple[Sequence[str], Print]]) -> list[str]:
        """The names of ``found``: the sources and the print of each."""
        names: list[str | None] = [None] * len(found)
        given: set[str] = set()

        def give(likely: Callable[[Sequence[str], Print], Iterable[str]]) -> None:
            for index, (sources, made) in enumerate(found):
                if names[index] is None:
                    names[index] = next((name for name in likely(sources, made) if name not in given), None)
                    given.add(names[index] or "")

        def known(sources: Sequence[str]) -> list[str]:
            return [name for source in sources for name in self.by_source.get(source, ())]

        give(lambda sources, made: (name for name in known(sources) if self.prints[name].same(made)))
        give(lambda sources, _made: (name for name in known(sources[:1])
                                     if self.before[name]["sources"][0] == sources[0]))
        give(lambda sources, _made: known(sources))
        give(lambda _sources, made: (name for name in self.by_form.get(made.form, ()) if self.prints[name].same(made)))
        taken = {name.lower() for name in self.before}
        out: list[str] = []
        for (sources, _made), name in zip(found, names, strict=True):
            if name is None:
                stem = self.prefix + _clean(sources[0].rsplit(":", 1)[-1])
                name, count = stem, 1
                while name.lower() in taken:  # Unreal and Windows take "rock" and "Rock" for one name
                    count += 1
                    name = f"{stem}_{count}"
                taken.add(name.lower())
            out.append(name)
        return out


# ---------------------------------------------------------------------------------------------
# Where things are


def _quaternions(turned: Floats) -> Floats:
    """The unit quaternions (x, y, z, w), w >= 0, of N x 3 x 3 rotation matrices."""
    m = turned
    xx, yy, zz = m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]
    # Four times each component times each other: the row of the largest component divides well.
    rows = np.stack([
        np.stack([1.0 + xx - yy - zz, m[:, 0, 1] + m[:, 1, 0], m[:, 0, 2] + m[:, 2, 0], m[:, 2, 1] - m[:, 1, 2]], 1),
        np.stack([m[:, 0, 1] + m[:, 1, 0], 1.0 - xx + yy - zz, m[:, 1, 2] + m[:, 2, 1], m[:, 0, 2] - m[:, 2, 0]], 1),
        np.stack([m[:, 0, 2] + m[:, 2, 0], m[:, 1, 2] + m[:, 2, 1], 1.0 - xx - yy + zz, m[:, 1, 0] - m[:, 0, 1]], 1),
        np.stack([m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1], 1.0 + xx + yy + zz], 1),
    ], axis=1)
    best = np.argmax(np.stack([rows[:, i, i] for i in range(4)], axis=1), axis=1)
    q = rows[np.arange(len(m)), best]
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    return np.where(q[:, 3:4] < 0.0, -q, q)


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
    out = np.concatenate([np.round(location, 2), np.round(_quaternions(turned), 6), np.round(scale, 5)], axis=1) + 0.0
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


@contextlib.contextmanager
def _aside() -> Generator[bpy.types.Scene]:
    """A scene of its own to export from, with the context set to it, so that the scene somebody works in need not be
    worked out again for each model."""
    scene = bpy.data.scenes.new("Agent Sync")
    try:
        with bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
            yield scene
    finally:
        bpy.data.scenes.remove(scene)


@contextlib.contextmanager
def _stand_in(scene: bpy.types.Scene, name: str, mesh: bpy.types.Mesh,
              owner: str | None) -> Generator[bpy.types.Object]:
    """
    An object ``name`` at the origin of ``scene`` showing ``mesh``, with copies of the LOD levels, collision and
    sockets of the object ``owner``, for as long as the block runs. Where an object stands is part of what it exports,
    and here its cell says that.
    """
    renamed: list[tuple[bpy.types.Object, str]] = []
    made: list[bpy.types.Object] = []
    of = None if owner is None else bpy.data.objects[owner]
    parts = [] if of is None else [(key, part) for key in KEYS for part in owned(of.name, key) if part is not of]
    # What belongs to an object that is called so goes on naming that one.
    others = [cast(Any, part[key]) for key in KEYS for part in owned(name, key)]

    def called(obj: bpy.types.Object, wanted: str) -> bpy.types.Object:
        """``obj`` with the very name ``wanted``, by which Unreal goes: who has it gives it up until the end."""
        other = bpy.data.objects.get(wanted)
        if other is not None:
            renamed.append((other, wanted))
            other.name = f"{wanted}.agent_sync"
        obj.name = wanted
        made.append(obj)
        scene.collection.objects.link(obj)
        return obj

    try:
        for held in others:
            held["of"] = f"{name}.agent_sync"
        stand = called(bpy.data.objects.new("Agent Sync", mesh), name)
        if of is not None:
            back = of.matrix_world.inverted_safe()
            first = record(of, "agent_lod")
            if first is not None:
                stand["agent_lod"] = {**first, "of": stand.name}
            for key, part in parts:
                wanted = part.name
                copy = cast(bpy.types.Object, part.copy())
                if part.data is not None:
                    copy.data = part.data.copy()
                copy[key] = {**(record(part, key) or {}), "of": stand.name}
                world = back @ part.matrix_world
                copy.parent = stand if key == "agent_socket" else None
                copy.matrix_parent_inverse.identity()
                copy.matrix_basis = world
                _ = called(copy, wanted)
        yield stand
    finally:
        meshes = [obj.data for obj in made if isinstance(obj.data, bpy.types.Mesh)]
        bpy.data.batch_remove(made)
        bpy.data.batch_remove([each for each in meshes if each.users == 0])
        for obj, was in reversed(renamed):
            obj.name = was
        for held in others:
            held["of"] = name


@contextlib.contextmanager
def _at_origin(figure: Figure) -> Generator[None]:
    """The figure stood at the origin, unturned, its size kept, for as long as the block runs."""
    from mathutils import Matrix

    parts = [figure.armature, *figure.meshes]
    roots = [obj for obj in parts if obj.parent is None or obj.parent not in parts]
    where = figure.armature.matrix_world.copy()
    back = Matrix.LocRotScale(None, None, cast(Any, where.to_scale())) @ where.inverted_safe()
    kept = [(obj, obj.matrix_basis.copy(), back @ obj.matrix_world) for obj in roots]
    try:
        for obj, _basis, moved in kept:
            obj.matrix_world = moved
        if bpy.context.view_layer is not None:
            bpy.context.view_layer.update()
        yield
    finally:
        for obj, basis, _moved in kept:
            obj.matrix_basis = basis
        if bpy.context.view_layer is not None:
            bpy.context.view_layer.update()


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
    try:
        state = cast(object, json.loads(path.read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as ex:
        raise ValueError(f"{path} cannot be read ({ex}): move the folder away to send everything afresh") from ex
    if not isinstance(state, dict) or cast(dict[str, Any], state).get("format") != SYNC_FORMAT:
        raise ValueError(f"{path} is not what sync wrote: choose another folder")
    return cast(dict[str, Any], state)


def _setting(folder: object, name: object, given: object, cell_size: object, terrain: object,
             options: object) -> _Setting:
    """The settings given, those not given as they were the last time."""
    held: Any = bpy.context.scene.get(_REMEMBERED)
    was: dict[str, Any] = {} if held is None else dict(held.to_dict())
    scope: str | None = None
    if isinstance(given, str) and not given:
        pass  # all that is seen, whatever it was before
    elif given is None:
        scope = str(was.get("collection") or "") or None
        if scope is not None and scope not in bpy.data.collections:
            raise ValueError(f"the collection that was sent, {scope!r}, is gone: say what to send with collection")
    elif isinstance(given, bpy.types.Collection):
        scope = given.name
    elif isinstance(given, str) and given in bpy.data.collections:
        scope = given
    else:
        raise ValueError(f"collection must be a collection or the name of one, not {shown(given)}")
    if name is None:
        name = was.get("name") or (Path(bpy.data.filepath).stem if bpy.data.filepath else "Level")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"name must be what the level is called, not {shown(name)}")
    name = _clean(name)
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
    chosen = _options(json.loads(was.get("options") or "{}") if options is None else options)
    path = Path(os.path.normpath(bpy.path.abspath(str(folder))))
    if not path.is_absolute():
        raise ValueError(f"folder must be a whole path, or begin with // for one beside the .blend file, not "
                         f"{str(folder)!r}")
    remembered = {"folder": str(folder), "name": name, "cell_size": side, "terrain": ground.upper(),
                  "collection": scope or "", "options": json.dumps(chosen, default=str)}
    remembered = {**was, **remembered}  # with what the add-on's panel keeps there
    return _Setting(path, name, side, ground.upper(), scope, chosen, remembered)


def _options(given: object) -> dict[str, dict[str, Any]]:
    if not isinstance(given, Mapping):
        raise TypeError("options must say, by the name of a mesh, object or armature, how to export it, not "
                        f"{shown(given)}")
    out: dict[str, dict[str, Any]] = {}
    for name, each in cast(Mapping[object, object], given).items():
        if not isinstance(name, str) or not isinstance(each, Mapping):
            raise TypeError(f"options[{shown(name)}] must be settings of export_asset, not {shown(each)}")
        bad = [key for key in cast(Mapping[object, object], each) if key not in _OPTIONS]
        if bad:
            raise ValueError(f"options[{name!r}] has {shown(bad[0])}; what can be set is {', '.join(_OPTIONS)}")
        out[name] = {str(key): value for key, value in cast(Mapping[object, Any], each).items()}
    return out


def _chosen(plan: _Setting, sources: Iterable[str]) -> dict[str, Any]:
    """The options for what comes from ``sources``."""
    for source in sources:
        found = plan.options.get(source.split(":", 1)[-1])
        if found is not None:
            return found
    return {}


def _compared(entry: Mapping[str, Any]) -> Print:
    return Print(**entry["print"])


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
        *((model.sources, model.print.joined(_chosen(setting, model.sources))) for model in seen.models),
        *((sources, figure.print.joined(_chosen(setting, sources)))
          for sources, figure in zip(figure_sources, seen.figures, strict=True))]
    known = {**before["unused"], **before["models"], **before["figures"]}
    names = _Names(known)(assets)
    models = dict(zip(names[:len(seen.models)], seen.models, strict=True))
    figures = dict(zip(names[len(seen.models):], seen.figures, strict=True))
    lands = dict(zip(_Names(before["lands"])([([f"land:{land.terrain.name}"], land.print.joined(land.place))
                                              for land in seen.lands]), seen.lands, strict=True))
    used: dict[str, bpy.types.Material] = {}
    for material in (*(each for model in seen.models for each in model.materials),
                     *(slot.material for figure in seen.figures for mesh in figure.meshes
                       for slot in mesh.material_slots
                       if not _chosen(setting, [f"armature:{figure.armature.name}"]).get("toon"))):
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
            if was is not None and _compared(was).same(made) and (folder / entry["script"]).is_file():
                entry["print"], entry["hash"] = was["print"], was["hash"]  # noise in the last bits is no change
            else:
                plan.todo[kind].append(name)
            if kind == "models":
                shown_with = plan.models[name].materials
            else:
                figure = plan.figures[name]
                shown_with = [slot.material for mesh in figure.meshes for slot in mesh.material_slots]
                entry["place"] = _rows([_unscaled(figure.place)])[0].tolist()
            entry["toon"] = bool(_chosen(plan.setting, sources).get("toon"))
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


def _unscaled(place: Floats) -> Floats:
    """``place`` without its scale, which is in a figure's file (its bones and its animations need it there)."""
    out = place.copy()
    out[:3, :3] /= np.linalg.norm(place[:3, :3], axis=0)
    return out


def _as_print(*parts: object) -> Print:
    """The fingerprint of what is compared to the last digit."""
    made = digest(*parts)
    return Print(made, made)


def _plan_materials(plan: _Plan, materials: Sequence[bpy.types.Material]) -> None:
    """Each material as a plain surface, and the images those take."""
    before, state = plan.before, plan.state
    seen_behind = {material.name_full for model in plan.models.values() for index, material in enumerate(model.materials)
                   if material is not None and index in model.open}
    looks = [look(material) for material in materials]
    images = {picture.image.name_full: picture for each in looks for picture in each.pictures.values()}
    normals = {each.pictures["normal"].image.name_full for each in looks if "normal" in each.pictures}
    held: dict[str, tuple[bytes, str]] = {}
    with tempfile.TemporaryDirectory(prefix="agent_sync_") as spare:
        for name, picture in sorted(images.items()):
            try:
                held[name] = picture.contents(Path(spare))
            except (OSError, RuntimeError, ValueError) as ex:
                plan.failed[f"image {name}"] = str(ex)
    shows = {name: _as_print(stamp(contents), images[name].srgb, name in normals)
             for name, (contents, _suffix) in held.items()}
    files = _Names(before["pictures"], "T_")([([f"image:{name}"], made) for name, made in shows.items()])
    by_image = dict(zip(shows, files, strict=True))
    pictures: dict[str, dict[str, Any]] = {
        file: {"sources": [f"image:{name}"], "print": shows[name].as_dict(), "hash": shows[name].exact,
               "file": f"pictures/{file}{held[name][1]}", "srgb": images[name].srgb and name not in normals,
               "normal": name in normals}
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
        made = _as_print(entry)
        entries.append({**entry, "print": made.as_dict(), "hash": made.exact, "approximate": seen.approximate,
                        "sources": [f"material:{source.name_full}"]})
    names = _Names(before["materials"], "MI_")([(entry["sources"], Print(entry["hash"], entry["hash"]))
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
            with _aside() as scene:
                for source, name in wanted.items():
                    with _stand_in(scene, name, meshes.pop(source), plan.models[name].owner) as stand:
                        _export(plan, "models", name, [stand], folder)
        finally:
            bpy.data.batch_remove(list(meshes.values()))
    for name in plan.todo["figures"]:
        figure = plan.figures[name]
        with _at_origin(figure):
            _export(plan, "figures", name, [figure.armature, *figure.meshes], folder)


def _export(plan: _Plan, kind: str, name: str, objects: list[bpy.types.Object], folder: Path) -> None:
    chosen = _chosen(plan.setting, plan.state[kind][name]["sources"])
    try:
        _ = export_asset(objects, target="UE5", out_dir=str(folder / kind / name), name=name, **chosen)
    except (OSError, RuntimeError, TypeError, ValueError) as ex:
        plan.failed[name] = str(ex)
        was = plan.before[kind].get(name)
        if was is None:
            del plan.state[kind][name]
        else:  # as it was the last time, and tried again the next
            plan.state[kind][name] = {**plan.state[kind][name], "print": was["print"], "hash": was["hash"]}


def _put(path: Path, contents: bytes) -> None:
    """A file written whole or not at all."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, spare = tempfile.mkstemp(prefix=".agent_", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as file:
            _ = file.write(contents)
        Path(spare).chmod(0o644)
        os.replace(spare, path)
    except BaseException:
        with contextlib.suppress(OSError):
            Path(spare).unlink()
        raise


def _write(plan: _Plan) -> None:
    """All that changed, the state last: until it is there, Unreal sees the folder as it was."""
    folder, state = plan.setting.folder, plan.state
    folder.mkdir(parents=True, exist_ok=True)
    contents, cells = state.pop("_contents"), state.pop("_cells")
    _write_assets(plan)
    for name in plan.todo["pictures"]:
        _put(folder / state["pictures"][name]["file"], contents[name])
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
        _put(folder / state["cells"][key]["file"], json.dumps(cells[key], separators=(",", ":")).encode())
    state["revision"] = plan.before["revision"] + 1
    script = _SCRIPT.read_text(encoding="utf-8").replace('\nWRITTEN_IN = ""\n', f"\nWRITTEN_IN = {str(folder)!r}\n", 1)
    _put(folder / f"sync_{plan.setting.name}.py", script.encode())
    _put(folder / _STATE, json.dumps(state, indent=1).encode())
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


@returns("name", "folder", "script", "command", "revision", "changed", "written", "sent", "unchanged", "gone", "renamed",
         "approximate", "failed", "skipped",
         nested={"sent": _KINDS, "unchanged": _KINDS, "gone": _KINDS, "renamed": ("*",), "approximate": ("*",),
                 "failed": ("*",), "skipped": ("*",)})
def send(collection: bpy.types.Collection | str | None = None, *, folder: str | os.PathLike[str] | None = None,
         name: str | None = None, cell_size: float | None = None, terrain: str | None = None,
         options: Mapping[str, Mapping[str, Any]] | None = None, dry_run: bool = False) -> dict[str, Any]:
    """
    Write what changed in the scene since the last time to ``folder``, for Unreal to take up (see the module). What
    is not given is as it was the last time; the scene remembers it.

    The scene is left as it was. A model that cannot be exported does not stop the rest: ``failed`` says why.

    :param collection: Send only what is in this collection, and what that puts in the scene; ``""``, and the first
        time by default: all that is seen. A folder is for one collection, or the whole scene.
    :param folder: Where to; ``//`` at its start is beside the .blend file. By default ``//<name>_unreal``.
    :param name: What the level is called in Unreal: its assets go to ``/Game/<name>``. By default the file's name.
    :param cell_size: How wide (m) the squares are that things are put together in, 128 by default: as wide as
        Unreal's own streaming cells. Another width sends every cell again.
    :param terrain: ``LANDSCAPE``: a landscape's ground becomes an Unreal landscape, closed over the mouths of its
        caves. ``MESH``: a static mesh, open there, in one colour.
    :param options: How ``export_asset`` is to export one thing, by the name of its mesh, object or armature:
        ``{"Hero": {"toon": True, "textures": {...}, "physics": True}}``. Of its settings, ``lods``, ``collision``,
        ``animations``, ``textures``, ``check_first``, ``toon``, ``physics``, ``springs``, ``cloth``, ``chains`` and
        ``unit_bones``.
    :param dry_run: Only say what would be sent.
    :return: ``sent``, ``unchanged`` (how many) and ``gone``, each by kind: ``models``, ``figures``, ``materials``,
        ``pictures``, ``lands`` and ``cells``; ``renamed`` (what it was called: what it is called now; Unreal keeps
        its name); ``approximate`` (materials with nodes only Blender can draw, and the inputs those feed: Unreal gets
        their viewport colour); ``failed`` (what could not be exported, and why); ``skipped`` (why: which objects);
        ``changed`` and ``written`` (whether anything was, and whether files were); ``command``, to run in Unreal.
    :raises ValueError: For a folder that holds something else, a bad setting, or a scene without metres.
    :raises TypeError: For ``options`` that are none.
    """
    if not isinstance(cast(object, dry_run), bool):  # MCP callers send any JSON type
        raise TypeError(f"dry_run must be true or false, not {shown(dry_run)}")
    if bpy.context.mode != 'OBJECT':
        raise ValueError("leave Edit, Sculpt or Paint mode first: what is changed there is not in the scene yet")
    _unit_settings(bpy.context.scene)
    plan = _planned(_setting(folder, name, collection, cell_size, terrain, options))
    gone = {kind: sorted(each for each in plan.before[kind] if each not in plan.state[kind]) for kind in _KINDS}
    changed = any(plan.todo.values()) or any(gone.values()) or _otherwise(plan)
    if not dry_run:
        held: Any = bpy.context.scene.get(_REMEMBERED)
        if held is None or dict(held.to_dict()) != plan.setting.remembered:
            bpy.context.scene[_REMEMBERED] = plan.setting.remembered
        if changed:
            _write(plan)
    script = plan.setting.folder / f"sync_{plan.setting.name}.py"
    return {
        "name": plan.setting.name, "folder": str(plan.setting.folder), "script": str(script), "command": f'py "{script}"',
        "revision": plan.state["revision"], "changed": changed, "written": changed and not dry_run,
        "sent": {kind: [each for each in plan.todo[kind] if each not in plan.failed] for kind in _KINDS},
        "unchanged": {kind: len(plan.state[kind]) - sum(each in plan.state[kind] for each in plan.todo[kind])
                      for kind in _KINDS},
        "gone": gone, "renamed": plan.renamed,
        "approximate": {plan.materials[each].name: entry["approximate"]
                        for each, entry in plan.state["materials"].items() if entry["approximate"]},
        "failed": plan.failed, "skipped": plan.skipped,
    }


def _otherwise(plan: _Plan) -> bool:
    """Whether the state says anything else than before, though no file but its own is written for that: a figure
    stands elsewhere, a mesh wears another material, something was renamed."""
    def said(state: Mapping[str, Any]) -> str:
        return json.dumps({key: value for key, value in state.items() if key != "revision" and not key.startswith("_")},
                          sort_keys=True)

    return said(plan.before) != said(plan.state)


@returns("name", "folder", "script", "command", "revision", "holds", "unused", "unreal",
         optional=(), nested={"holds": _KINDS, "unreal": ("*",)})
def status(folder: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """
    What a sync folder holds and what Unreal last made of it.

    :param folder: By default, the one the scene is sent to.
    :return: ``holds`` (how many of each kind), ``unused`` (assets the scene has no more, which stay in Unreal) and
        ``unreal``: what the Unreal script last wrote, {} before it ran: the ``revision`` it took, the ``level``, what
        it ``imported``, ``placed``, ``updated`` and ``removed``, what it ``kept`` because it was changed in Unreal,
        ``problems`` and ``advice``.
    :raises ValueError: For a folder without a sync in it.
    """
    if folder is None:
        held: Any = bpy.context.scene.get(_REMEMBERED)
        folder = "" if held is None else str(held.to_dict().get("folder") or "")
        if not folder:
            raise ValueError("this scene was not sent anywhere yet: send it first, or name a folder")
    path = Path(os.path.normpath(bpy.path.abspath(str(folder))))
    state = _read_state(path)
    if not state["revision"]:
        raise ValueError(f"{path} holds no sync: send the scene there first")
    answer = path / _ANSWER
    unreal: object = {}
    if answer.is_file():
        with contextlib.suppress(OSError, UnicodeDecodeError, json.JSONDecodeError):  # Unreal is writing it
            unreal = json.loads(answer.read_text(encoding="utf-8"))
    script = path / f"sync_{state['name']}.py"
    return {"name": state["name"], "folder": str(path), "script": str(script), "command": f'py "{script}"',
            "revision": state["revision"], "holds": {kind: len(state[kind]) for kind in _KINDS},
            "unused": sorted(entry["asset"] for entry in state["unused"].values()),
            "unreal": unreal if isinstance(unreal, dict) else {}}
