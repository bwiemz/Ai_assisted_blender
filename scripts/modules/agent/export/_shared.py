# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The bpy stubs leave custom properties and collections untyped.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
What keeping a scene the same in an engine takes whichever engine it is: names that last, what the scene remembers of
how it is sent, single assets stood apart to be exported, and files written whole.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import tempfile
import time
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import shown
from ._fingerprint import Print, digest
from ._gathered import Figure
from ._records import KEYS, owned, record

__all__ = (
    "SYNC_FORMAT",
    "Names",
    "as_print",
    "aside",
    "at_origin",
    "chosen",
    "clean",
    "compared",
    "detail_of",
    "name_of",
    "options_of",
    "put",
    "quaternions",
    "read_state",
    "remember",
    "remembered",
    "scope_of",
    "stand_in",
    "unscaled",
)

#: The ``format`` of the file a folder's state is in.
SYNC_FORMAT = "AGENT_SYNC"
#: How finely materials that only Blender can draw are drawn onto pictures: ``_drawn.DETAIL`` says what each means.
DETAILS = ("LOW", "NORMAL", "HIGH", "NONE")
#: The scene's custom property that remembers how it is sent.
_REMEMBERED = "agent_sync"

Floats = npt.NDArray[np.float64]


# ---------------------------------------------------------------------------------------------
# What the scene remembers


def remembered() -> dict[str, Any]:
    """How the scene was last sent, and what the add-on's panel keeps beside that."""
    held: Any = bpy.context.scene.get(_REMEMBERED)
    return {} if held is None else dict(held.to_dict())


def remember(settings: Mapping[str, Any]) -> None:
    """Keep ``settings`` in the scene, if they are not there already."""
    if remembered() != settings:
        bpy.context.scene[_REMEMBERED] = settings


def scope_of(given: object, was: Mapping[str, Any]) -> str | None:
    """The name of the collection to send, None for all that is seen: the one given, or ``was`` the last time."""
    if isinstance(given, str) and not given:
        return None  # all that is seen, whatever it was before
    if given is None:
        scope = str(was.get("collection") or "") or None
        if scope is not None and scope not in bpy.data.collections:
            raise ValueError(f"the collection that was sent, {scope!r}, is gone: say what to send with collection")
        return scope
    if isinstance(given, bpy.types.Collection):
        return given.name
    if isinstance(given, str) and given in bpy.data.collections:
        return given
    raise ValueError(f"collection must be a collection or the name of one, not {shown(given)}")


def name_of(given: object, was: Mapping[str, Any]) -> str:
    """What the level is called: the name given, or ``was`` the last time, or the file's."""
    if given is None:
        given = was.get("name") or (Path(bpy.data.filepath).stem if bpy.data.filepath else "Level")
    if not isinstance(given, str) or not given.strip():
        raise ValueError(f"name must be what the level is called, not {shown(given)}")
    return clean(given)


def detail_of(given: object, was: Mapping[str, Any]) -> str:
    """How finely materials that only Blender can draw are drawn: as given, or as ``was`` the last time."""
    if given is None:
        given = was.get("detail") or "NORMAL"
    if not isinstance(given, str) or given.upper() not in DETAILS:
        raise ValueError(f"detail must be one of {', '.join(DETAILS)}, not {shown(given)}")
    return given.upper()


def options_of(given: object, known: Sequence[str]) -> dict[str, dict[str, Any]]:
    """How single things are to be exported: what of ``export_asset``'s settings, those in ``known``, by their name."""
    if not isinstance(given, Mapping):
        raise TypeError("options must say, by the name of a mesh, object or armature, how to export it, not "
                        f"{shown(given)}")
    out: dict[str, dict[str, Any]] = {}
    for name, each in cast(Mapping[object, object], given).items():
        if not isinstance(name, str) or not isinstance(each, Mapping):
            raise TypeError(f"options[{shown(name)}] must be settings of export_asset, not {shown(each)}")
        bad = [key for key in cast(Mapping[object, object], each) if key not in known]
        if bad:
            raise ValueError(f"options[{name!r}] has {shown(bad[0])}; what can be set is {', '.join(known)}")
        out[name] = {str(key): value for key, value in cast(Mapping[object, Any], each).items()}
    return out


def chosen(options: Mapping[str, dict[str, Any]], sources: Iterable[str]) -> dict[str, Any]:
    """The options for what comes from ``sources``."""
    for source in sources:
        found = options.get(source.split(":", 1)[-1])
        if found is not None:
            return found
    return {}


def compared(entry: Mapping[str, Any]) -> Print:
    """The fingerprint in an entry of a state."""
    return Print(**entry["print"])


# ---------------------------------------------------------------------------------------------
# Names that last


def clean(name: str) -> str:
    """``name`` as an Unreal asset can be called."""
    for prefix in ("SM_", "SK_", "MI_", "T_"):
        name = name.removeprefix(prefix)
    return re.sub(r"[^A-Za-z0-9_]", "_", name).strip("_") or "Thing"


class Names:
    """
    The names things have in Unreal. Each keeps the one it had, by what it comes from (its ``sources``), or by being
    the same as something that is not there any more under what it was called, which is a thing renamed; else it gets
    a new one.

    :param before: What had a name: each entry's ``sources`` and ``print``.
    """

    def __init__(self, before: Mapping[str, Mapping[str, Any]], prefix: str = "") -> None:
        self.before: Mapping[str, Mapping[str, Any]] = before
        self.prefix: str = prefix
        self.prints: dict[str, Print] = {name: compared(entry) for name, entry in before.items()}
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
                stem = self.prefix + clean(sources[0].rsplit(":", 1)[-1])
                name, count = stem, 1
                while name.lower() in taken:  # Unreal and Windows take "rock" and "Rock" for one name
                    count += 1
                    name = f"{stem}_{count}"
                taken.add(name.lower())
            out.append(name)
        return out


def quaternions(turned: Floats) -> Floats:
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


def unscaled(place: Floats) -> Floats:
    """``place`` without its scale, which is in a figure's file (its bones and its animations need it there)."""
    out = place.copy()
    out[:3, :3] /= np.linalg.norm(place[:3, :3], axis=0)
    return out


@contextlib.contextmanager
def aside(*, in_window: bool = False) -> Generator[bpy.types.Scene]:
    """
    A scene of its own to export from, with the context set to it, so that the scene somebody works in need not be
    worked out again for each model.

    :param in_window: Have the window show it meanwhile. Blender's glTF exporter sets the window to the scene it
        exports, and crashes where only the context was.
    """
    scene = bpy.data.scenes.new("Agent Sync")
    window = bpy.context.window if in_window else None
    try:
        if window is None:
            with bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
                yield scene
        else:
            was, layer, views = window.scene, window.view_layer, _views(was_in=window.scene)
            window.scene = scene
            try:
                yield scene
            finally:
                window.scene = was
                window.view_layer = layer
                for space, camera, regions in views:
                    space.camera = camera
                    for region, looks in regions:
                        region.view_perspective = looks
    finally:
        bpy.data.scenes.remove(scene)


def _views(was_in: bpy.types.Scene) -> list[tuple[bpy.types.SpaceView3D, Any, list[tuple[Any, Any]]]]:
    """The 3D views that show the scene, with the camera of each and whether it looks through that: a window that is
    given a scene without cameras steps out of it."""
    manager = bpy.context.window_manager
    spaces = [area.spaces.active for window in (manager.windows if manager is not None else ())
              if window.scene == was_in for area in window.screen.areas if area.type == 'VIEW_3D']
    return [(space, space.camera, [(region, region.view_perspective)
                                   for region in (space.region_3d, *space.region_quadviews) if region is not None])
            for space in spaces if isinstance(space, bpy.types.SpaceView3D)]


@contextlib.contextmanager
def stand_in(scene: bpy.types.Scene, name: str, mesh: bpy.types.Mesh,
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
def at_origin(figure: Figure) -> Generator[None]:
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
# Files


def as_print(*parts: object) -> Print:
    """The fingerprint of what is compared to the last digit."""
    made = digest(*parts)
    return Print(made, made)


def read_state(path: Path) -> dict[str, Any]:
    """
    The state in the file ``path``.

    :raises ValueError: For a file that cannot be read, or is none of these.
    """
    try:
        state = cast(object, json.loads(path.read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as ex:
        raise ValueError(f"{path} cannot be read ({ex}): move the folder away to send everything afresh") from ex
    if not isinstance(state, dict) or cast(dict[str, Any], state).get("format") != SYNC_FORMAT:
        raise ValueError(f"{path} is not what sync wrote: choose another folder")
    return cast(dict[str, Any], state)


def patiently(do: Callable[[], object]) -> None:
    """``do`` to a file what Windows refuses while an engine reads it: tried for a second."""
    for wait in (0.02, 0.05, 0.1, 0.2, 0.3, 0.4):
        try:
            _ = do()
            return
        except PermissionError:
            time.sleep(wait)
    _ = do()


def put(path: Path, contents: bytes) -> None:
    """A file written whole or not at all."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, spare = tempfile.mkstemp(prefix=".agent_", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as file:
            _ = file.write(contents)
        Path(spare).chmod(0o644)
        patiently(lambda: os.replace(spare, path))
    except BaseException:
        with contextlib.suppress(OSError):
            Path(spare).unlink()
        raise
