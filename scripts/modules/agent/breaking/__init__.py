# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Break things: a wall, a window, a crate, a vase or a whole building into closed pieces that fit each other, and
how they come down.

How something breaks goes by what it is made of (``KINDS``), which its materials tell or you say: stone into rough
lumps, panes in a web around the blow, brick walls along their bricks, wood in splinters, while metal and cloth only
come apart into the parts they were made of. Pieces keep the materials, and get ones of their own for the broken faces.
The original is hidden, not changed: ``mend`` puts it back.

What holds what is worked out from what touches: struck pieces fly, others follow where the blow is stronger than
their joints, and what nothing holds up any more comes down. The movement is ordinary keyframes.

Typical use::

    broken = agent.breaking.shatter("Wall", pieces=200, at=(0, 0, 1.5))["broken"]
    agent.breaking.simulate(broken, "HIT", at=(0, 0, 1.5), direction=(0, 1, 0), frame=20)
    agent.breaking.film(broken, "/tmp/wall.png")
    agent.breaking.smash("Vase", "DROP", pieces=60)
    agent.breaking.export(broken, "/tmp/wall", target="UE5")
    agent.breaking.mend(broken)
"""

from __future__ import annotations

__all__ = ("KINDS", "WAYS", "WHAT", "broken_things", "export", "film", "mend", "shatter", "simulate", "smash")

import json
import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector

from .._breakage import KINDS, PIECE, RECORD, WAYS, WHOLE
from .._numbers import number, shown, whole
from .._result import returns
from ..job import _resolve  # pyright: ignore[reportPrivateUsage]
from ..landscape._make import all_or_nothing
from ..schema import suggest
from . import _cut, _film, _game, _out, _sim, _solids
from ._game import WHAT

Floats = npt.NDArray[np.float64]
_SURFACES = frozenset({"MESH", "CURVE", "SURFACE", "META", "FONT"})
#: What can hold something: see ``simulate``.
HOLDS = ("AUTO", "GROUND", "TOUCHING", "EDGES", "NOTHING")
_MOST_PIECES = 3000


# -- What it is about ------------------------------------------------------------------------------


def _several(of: bpy.types.Object | str | Iterable[bpy.types.Object | str]) -> list[bpy.types.Object]:
    given = [of] if isinstance(of, (str, bpy.types.Object)) else list(of)
    return list(dict.fromkeys(_resolve(item) for item in given))


def _empty_of(obj: bpy.types.Object) -> bpy.types.Object | None:
    """The empty of something broken, from it, one of its pieces, or an original it hides."""
    if RECORD in obj:
        return obj
    if (PIECE in obj or WHOLE in obj) and obj.parent is not None and RECORD in obj.parent:
        return obj.parent
    return next((empty for empty in bpy.data.objects if RECORD in empty and obj.name in _record(empty)["hidden"]), None)


def _record(empty: bpy.types.Object) -> dict[str, Any]:
    return json.loads(cast(str, cast(Any, empty)[RECORD]))


def _broken(item: bpy.types.Object | str) -> _out.Broken:
    obj = _resolve(item)
    empty = _empty_of(obj)
    if empty is None:
        raise ValueError(f"{obj.name!r} is not broken: shatter it first")
    broken = _out.read(empty)
    if not broken.pieces:
        raise ValueError(f"{empty.name!r} has no pieces left")
    return broken


def _place(value: Sequence[float] | None, arg: str) -> Floats | None:
    if value is None:
        return None
    if len(value) != 3:
        raise ValueError(f"{arg} must be 3 numbers, not {shown(value)}")
    return np.array([number(v, arg) for v in value])


def _choice(value: str, arg: str, choices: Iterable[str]) -> str:
    names = list(choices)
    if value not in names:
        raise ValueError(f"{arg}: no {value!r}{suggest(str(value), names)}; there are {', '.join(names)}")
    return value


# -- Pieces ----------------------------------------------------------------------------------------


@returns("broken", "pieces", "joints", "kinds", "mass", "size", "uncut")
def shatter(of: bpy.types.Object | str | Iterable[bpy.types.Object | str], pieces: int = 150, *,
            material: str | None = None, at: Sequence[float] | None = None, rough: float | None = None, seed: int = 0,
            name: str | None = None) -> dict[str, Any]:
    """
    Break objects into closed pieces that fit each other. They stay in place, and the originals are hidden.

    :param of: Objects; with an empty, all that is under it. Something broken already is broken anew.
    :param pieces: About how many. What is made of many parts gives at least one for each larger part.
    :param material: What all of it is made of, one of ``KINDS``; None: what each part's material says, else stone.
    :param at: Where it is struck, in the world: pieces are smaller there, and the cracks of glass run out from it.
    :param rough: How uneven broken faces are, 0 to 1; None: as its material breaks.
    :param seed: Another number breaks it another way.
    :param name: What to call it.
    :return: ``broken``: the empty that holds the pieces; ``pieces``: how many there are; ``joints``: how many of them
        hold on to each other; ``kinds``: pieces by what they are made of; ``mass``: in kilograms; ``size``: how large
        across a piece is, in metres; ``uncut``: how many parts stayed whole.
    :raises ValueError: For an object without a surface, or a number out of range.
    """
    count = whole(pieces, "pieces", low=2, high=_MOST_PIECES)
    seed = whole(seed, "seed", low=0, high=2**31 - 1)
    if material is not None:
        _ = _choice(material, "material", KINDS)
    if rough is not None:
        rough = number(rough, "rough", low=0.0, high=1.0)
    struck = _place(at, "at")
    chosen: list[bpy.types.Object] = []
    old: list[bpy.types.Object] = []
    for obj in _several(of):
        empty = _empty_of(obj)
        if empty is not None:
            old.append(empty)
            chosen.extend(bpy.data.objects[n] for n in _record(empty)["hidden"] if n in bpy.data.objects)
        else:
            chosen.extend(o for o in (obj, *obj.children_recursive) if o.type in _SURFACES)
    if not chosen:
        raise ValueError("of: nothing there has a surface to break")
    for empty in dict.fromkeys(old):
        _ = mend(empty)
    chosen = [obj for obj in dict.fromkeys(chosen) if obj.visible_get()]
    if not chosen:
        raise ValueError("of: all of it is hidden: show it first")
    with all_or_nothing():
        return _shatter(chosen, count, material, struck, rough, seed, name or chosen[0].name)


def _shatter(objects: list[bpy.types.Object], count: int, material: str | None, struck: Floats | None,
             rough: float | None, seed: int, name: str) -> dict[str, Any]:
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    corners = np.array([(obj.matrix_world @ Vector(corner))[:] for obj in objects for corner in obj.bound_box])
    low, high = corners.min(axis=0), corners.max(axis=0)
    origin = Vector(((low[0] + high[0]) / 2.0, (low[1] + high[1]) / 2.0, low[2]))
    sources = [_solids.source_of(obj, depsgraph, origin) for obj in objects]
    solids = [solid for source in sources if source is not None for solid in _solids.solids_of(source, material)]
    if not solids:
        raise ValueError(f"{objects[0].name!r} has no faces to break")
    at = None if struck is None else struck - np.array(origin[:])
    shares, size = _cut.shares(solids, count, at)
    pieces, joints = _cut.joints_of(_cut.cut(solids, shares, size, at, rough, seed), size)
    if len(pieces) > 2 * _MOST_PIECES:
        raise ValueError(f"{objects[0].name!r} is made of so many parts that it would be {len(pieces)} pieces: "
                         "shatter some of its objects at a time")
    record = {"material": material, "asked": count, "seed": seed, "rough": rough, "size": round(size, 5),
              "at": None if struck is None else [round(float(v), 5) for v in struck]}
    used = [obj for obj, source in zip(objects, sources, strict=True) if source is not None]
    empty = _out.build(name, used, solids, pieces, joints, origin, record)
    _out.show_whole(empty, False)
    bpy.context.view_layer.update()  # so that each piece says where it is
    kinds: dict[str, int] = {}
    for piece in pieces:
        kinds[piece.kind] = kinds.get(piece.kind, 0) + 1
    return {"broken": empty.name, "pieces": len(pieces), "joints": len(joints), "kinds": kinds,
            "mass": round(sum(piece.mass for piece in pieces), 3), "size": round(size, 4),
            "uncut": sum(not piece.cut for piece in pieces)}


@returns("restored", "removed")
def mend(broken: bpy.types.Object | str) -> dict[str, Any]:
    """
    Put something back together: its pieces and their movement go, and the original is shown again.

    :param broken: It, one of its pieces, or the original.
    :return: ``restored``: the objects shown again; ``removed``: how many pieces went.
    """
    obj = _resolve(broken)
    empty = _empty_of(obj)
    if empty is None:
        raise ValueError(f"{obj.name!r} is not broken")
    record = _record(empty)
    restored: list[str] = []
    for name, (viewport, render) in record["hidden"].items():
        original = bpy.data.objects.get(name)
        if original is not None:
            original.hide_viewport, original.hide_render = viewport, render
            restored.append(name)
    own = [child for child in empty.children if PIECE in child or WHOLE in child]
    pieces = sum(PIECE in child for child in own)
    _forget(own)
    materials = {slot.material for child in own if PIECE in child for slot in child.material_slots}
    meshes = [cast(bpy.types.Mesh, child.data) for child in own if PIECE in child]
    homes = [collection for collection in empty.users_collection if collection.name.startswith(empty.name)]
    bpy.data.batch_remove(cast(Any, [*own, empty]))
    bpy.data.batch_remove(cast(Any, [mesh for mesh in meshes if mesh.users == 0]))
    for collection in homes:
        if not collection.all_objects and not collection.children:
            bpy.data.collections.remove(collection)
    _drop_materials([material for material in materials if material is not None and material.users == 0
                     and material.name.split(".")[0].endswith((" Broken", " Inside"))])
    return {"restored": restored, "removed": pieces}


def _drop_materials(materials: Sequence[bpy.types.Material]) -> None:
    """Remove materials that were made for pieces, and the node groups only they used."""
    trees: list[bpy.types.NodeTree] = []
    queue = [material.node_tree for material in materials]
    while queue:
        tree = queue.pop()
        for node in tree.nodes if tree is not None else ():
            inner = getattr(node, "node_tree", None)
            if inner is not None and inner not in trees:
                trees.append(inner)
                queue.append(inner)
    bpy.data.batch_remove(cast(Any, list(materials)))
    while unused := [tree for tree in trees if tree.users == 0]:
        trees = [tree for tree in trees if tree not in unused]
        bpy.data.batch_remove(cast(Any, unused))


def _forget(objects: Iterable[bpy.types.Object]) -> None:
    """Remove the movement that was made for some objects."""
    actions: set[bpy.types.Action] = set()
    for obj in objects:
        animation = obj.animation_data
        if animation is not None and animation.action is not None:
            actions.add(animation.action)
            obj.animation_data_clear()
    for action in actions:
        if action.users == 0:
            bpy.data.actions.remove(action)


def _listed(empty: bpy.types.Object) -> dict[str, Any]:
    record = _record(empty)
    return {"name": empty.name, "pieces": sum(PIECE in child for child in empty.children), "of": list(record["hidden"]),
            "material": record["material"], "way": record.get("way"), "frames": record.get("frames")}


def broken_things() -> list[dict[str, Any]]:
    """
    All that is broken in the file.

    :return: For each its ``name``, how many ``pieces`` it has, the objects it is ``of``, the ``material`` that was
        given, and the ``way`` it was broken and the ``frames`` of that when it moves.
    """
    return [_listed(obj) for obj in bpy.data.objects if RECORD in obj]


# -- Movement --------------------------------------------------------------------------------------


@returns("broken", "way", "loose", "pieces", "frames", "breaks_at", "at", "direction", "lifted")
def simulate(broken: bpy.types.Object | str, way: str = "HIT", *, at: Sequence[float] | None = None,
             direction: Sequence[float] | None = None, strength: float = 1.0, frame: int | None = None,
             seconds: float = 4.0, by: bpy.types.Object | str | Iterable[bpy.types.Object | str] | None = None,
             held: str = "AUTO", height: float | None = None, floor: float | None = None, around: bool = True,
             seed: int = 0) -> dict[str, Any]:
    """
    Make something broken come apart, as keyframes. Before it does, the whole is seen, not the pieces.

    :param broken: What ``shatter`` made, or one of its pieces, or the original.
    :param way: One of ``WAYS``: ``HIT``, ``BLAST``, ``DROP``, ``COLLAPSE``, or ``RAM``, which needs ``by``.
    :param at: Where the blow is, in the world. Default: where ``shatter`` was told, else in the middle.
    :param direction: Which way a blow goes, or from where a collapse runs. Default: across what is thin, from the
        camera's side.
    :param strength: 1 is a blow that suits its size; more breaks more of it, and faster.
    :param frame: When it starts. Default: the current frame.
    :param seconds: How long it is followed.
    :param by: For ``RAM``: animated objects that go through it. They are not slowed down.
    :param held: What it is fixed to: ``GROUND`` (its lowest pieces), ``TOUCHING`` (whatever it touches), ``EDGES`` (as
        a pane in a frame), ``NOTHING`` (it only stands there), or ``AUTO``: by its size and what is around it.
    :param height: For ``DROP``: how high its underside is over what is below. Default: where it is, or if it stands
        on something, about half its height more than a table's.
    :param floor: The height of level ground. Default: that of the scene, or its own underside.
    :param around: Whether pieces meet the rest of the scene.
    :param seed: Another number scatters the pieces another way.
    :return: ``loose``: how many pieces came loose; ``frames``: the first and the last; ``breaks_at``: the frame its
        pieces are first seen, None when nothing broke; ``at`` and ``direction``: of the blow; ``lifted``: how much
        higher than it stood it starts, in metres.
    :raises ValueError: For something not broken, an unknown way, or a number out of range.
    """
    _ = _choice(way, "way", WAYS)
    _ = _choice(held, "held", HOLDS)
    strength = number(strength, "strength", low=0.0, high=20.0, above=True)
    seconds = number(seconds, "seconds", low=0.1, high=60.0)
    seed = whole(seed, "seed", low=0, high=2**31 - 1)
    height = None if height is None else number(height, "height", low=0.0)
    floor = None if floor is None else number(floor, "floor")
    where, toward = _place(at, "at"), _place(direction, "direction")
    if toward is not None and not np.linalg.norm(toward) > 0.0:
        raise ValueError("direction must not be all 0")
    movers = [] if by is None else [o for obj in _several(by) for o in (obj, *obj.children_recursive)
                                    if o.type in _SURFACES]
    if way == "RAM" and not movers:
        raise ValueError("by: RAM needs an animated object with a surface that goes through it")
    scene = bpy.context.scene
    assert scene is not None
    start = scene.frame_current if frame is None else whole(frame, "frame", low=-(10**6), high=10**6)
    found = _broken(broken)
    _forget([*found.pieces, *found.wholes])
    _to_rest(found)
    bpy.context.view_layer.update()
    stage = _sim.stage_of(found, movers, floor, around)
    if where is None:
        where = np.array(found.record["at"]) if found.record.get("at") else None
    where, toward = _aim(found, stage, way, where, toward)
    fps = scene.render.fps / scene.render.fps_base
    frames = max(math.ceil(seconds * fps) + 1, 2)
    paths = _sim.matrices_of(movers, start, frames)
    motion: _sim.Motion | None = None
    blow = _sim.blow_of(way, stage, where, toward, strength, held, height, seed)
    for _try in range(6):
        motion = _sim.run(stage, blow, paths, frames=frames, fps=fps, seed=seed)
        # It was asked to break: something too strong for its fall is made weaker until it does.
        if way != "DROP" or motion.breaks:
            break
        blow.weak *= 0.35
    assert motion is not None
    breaks_at = _sim.bake(found, stage, motion, start)
    _out.show_whole(found.empty, breaks_at is None or scene.frame_current < breaks_at)
    record = found.record | {"way": way, "frames": [start, start + frames - 1], "breaks_at": breaks_at,
                             "toward": [round(float(v), 5) for v in toward]}
    found.empty[RECORD] = json.dumps(record)
    scene.frame_set(scene.frame_current)
    return {"broken": found.empty.name, "way": way, "loose": int(np.sum(motion.freed >= 0)) if breaks_at is not None else 0,
            "pieces": len(found.pieces), "frames": [start, start + frames - 1], "breaks_at": breaks_at,
            "at": [round(float(v), 4) for v in where], "direction": [round(float(v), 4) for v in toward],
            "lifted": round(blow.lift, 4)}


def _to_rest(broken: _out.Broken) -> None:
    for obj in [*broken.pieces, *broken.wholes]:
        rest = _out.rest_of(obj)
        obj.rotation_mode = 'QUATERNION'
        obj.location, obj.rotation_quaternion = rest.to_translation(), rest.to_quaternion()


def _aim(broken: _out.Broken, stage: _sim.Stage, way: str, at: Floats | None, toward: Floats | None
         ) -> tuple[Floats, Floats]:
    """Where a blow lands and which way it goes, for what was not said."""
    size, middle = stage.size, stage.middle
    camera = None if bpy.context.scene is None else bpy.context.scene.camera
    eye = None if camera is None else np.array(camera.matrix_world.translation[:])
    if toward is None:
        flat = np.sort(size)
        axis = np.zeros(3)
        if flat[0] < 0.5 * flat[1] and way != "COLLAPSE":  # a wall, a pane: across it
            axis[int(np.argmin(size))] = 1.0
        else:
            axis[int(np.argmin(size[:2])) if way != "COLLAPSE" else int(np.argmax(size[:2]))] = 1.0
        side = 1.0 if eye is None else float(np.sign((middle - eye) @ axis)) or 1.0
        toward = axis * (side if axis[2] == 0.0 else -1.0)
    toward = toward / np.linalg.norm(toward)
    if at is None:
        at = middle.copy()
        if way == "BLAST":
            at[2] -= 0.3 * size[2]
        elif way == "HIT":
            # On the surface of it, seen from where the blow comes.
            start = middle - toward * 2.0 * float(np.linalg.norm(size))
            surface = _out.surface_of(broken)
            home = np.array(cast(Any, broken.empty.matrix_world.inverted_safe()))
            hits, far = surface.cast((home[:3, :3] @ start + home[:3, 3])[None], (home[:3, :3] @ toward)[None])
            at = start + toward * float(far[0]) if hits[0] >= 0 else middle
    return at, toward


@returns("broken", "pieces", "joints", "kinds", "mass", "size", "uncut", "way", "loose", "frames", "breaks_at", "at",
         "direction", "lifted")
def smash(of: bpy.types.Object | str | Iterable[bpy.types.Object | str], way: str = "HIT", *, pieces: int = 150,
          material: str | None = None, at: Sequence[float] | None = None, direction: Sequence[float] | None = None,
          strength: float = 1.0, frame: int | None = None, seconds: float = 4.0, rough: float | None = None,
          seed: int = 0, **options: Any) -> dict[str, Any]:
    """
    ``shatter`` and ``simulate`` in one: pieces are smallest where the blow lands.

    :param options: ``by``, ``held``, ``height``, ``floor`` and ``around`` of ``simulate``.
    :return: What both return.
    """
    _ = _choice(way, "way", WAYS)
    unknown = set(options) - {"by", "held", "height", "floor", "around"}
    if unknown:
        raise TypeError(f"smash has no {min(unknown)!r}")
    first = shatter(of, pieces, material=material, at=at, rough=rough, seed=seed)
    then = simulate(first["broken"], way, at=at, direction=direction, strength=strength, frame=frame, seconds=seconds,
                    seed=seed, **options)
    if way == "HIT" and at is None and any(KINDS[kind].pattern == "WEB" for kind in first["kinds"]):
        # The cracks of a pane run out from the blow: now it is known where that is.
        first = shatter(first["broken"], pieces, material=material, at=then["at"], rough=rough, seed=seed)
        then = simulate(first["broken"], way, at=then["at"], direction=then["direction"], strength=strength, frame=frame,
                        seconds=seconds, seed=seed, **options)
    return {**first, **then}


@returns("path", "frames", "camera")
def film(broken: bpy.types.Object | str, filepath: str, *, count: int = 4, size: int = 480, samples: int = 16
         ) -> dict[str, Any]:
    """
    Show how it breaks as one PNG: the frame before, and more after it. Look at this instead of guessing.

    :param count: How many frames.
    :param size: The longer side of each, in pixels.
    :param samples: Cycles samples for each pixel.
    :return: ``frames``: those that are shown; ``camera``: ``SCENE``, or ``OWN`` when the scene has none and it is seen
        from where the blow came.
    """
    found = _broken(broken)
    count = whole(count, "count", low=1, high=12)
    size = whole(size, "size", low=64, high=2048)
    if not filepath.strip():
        raise ValueError("filepath must name a file")
    path = Path(bpy.path.abspath(filepath))
    frames, camera = _film.strip(found, path, count, size, whole(samples, "samples", low=1, high=4096))
    return {"path": str(path), "frames": frames, "camera": camera}


# -- For a game --------------------------------------------------------------------------------------


@returns("broken", "what", "target", "name", "pieces", "joints", "frames", "files", "manifest_path", "facts", "notes")
def export(broken: bpy.types.Object | str, out_dir: str, target: str = "UE5", *, what: str = "ANIMATION",
           name: str | None = None, pictures: int | None = 2048) -> dict[str, Any]:
    """
    Write something broken as files for a game engine, by ``agent.export``.

    With them comes ``<name>.pieces.json``: per piece its name in the files, what it is made of, its mass in kg, its
    middle, friction and bounce, and per joint the pieces it joins, where, its area (square metres) and the blow
    (``impulse``, N s) that breaks it. Places are in the engine's axes and units.

    :param out_dir: The folder for them; ``//`` is the .blend file's. One thing for each folder.
    :param target: ``UE5``, ``UNITY`` or ``GODOT``.
    :param what: One of ``WHAT``. ``ANIMATION`` plays the break as it was simulated: a skeletal mesh with a bone for
        each piece. ``PIECES`` has each piece as an object of its own with convex colliders, for the game's physics.
    :param name: What the asset is called. Default: what was broken.
    :param pictures: The side in pixels of the pictures its materials are baked to, one set for all pieces; None: none,
        its materials are left to the engine.
    :return: ``files``: all that was written; ``facts``: the ``.pieces.json``; ``frames``: how many the animation has;
        ``notes``: what is left to do in the engine.
    :raises ValueError: For something not broken, an unknown target, or an ``ANIMATION`` of what was not simulated.
    """
    found = _broken(broken)
    what = _choice(what, "what", WHAT)
    target = _choice(target, "target", ("UE5", "UNITY", "GODOT"))
    size = None if pictures is None else whole(pictures, "pictures", low=64, high=8192)
    if not out_dir.strip():
        raise ValueError("out_dir must name a folder")
    if what == "ANIMATION" and found.record.get("breaks_at") is None:
        raise ValueError(f"{found.empty.name!r} has no break to show: simulate it first, or export PIECES")
    folder = Path(bpy.path.abspath(out_dir))
    stem = bpy.path.clean_name(name or found.empty.name.removesuffix(" Broken"))
    manifest = _game.write(found, folder, target, what, stem, size)
    notes: list[str] = []
    if target == "UE5" and what == "PIECES":
        notes.append("In Unreal, import the .fbx with Combine Meshes off, place the pieces, and make a Geometry "
                     "Collection of them in Fracture Mode (New), which then breaks by itself")
    if any(KINDS[kind].pattern == "WEB" for kind in found.kinds):
        notes.append("Glass comes with its own material slot: give it a see-through material in the engine")
    frames = found.record.get("frames")
    return {"broken": found.empty.name, "what": what, "target": target, "name": manifest["name"],
            "pieces": len(found.pieces), "joints": len(found.links),
            "frames": frames[1] - frames[0] + 1 if what == "ANIMATION" and frames else 0,
            "files": sorted(path.name for path in folder.iterdir() if path.is_file()),
            "manifest_path": manifest["manifest_path"], "facts": manifest["facts"], "notes": notes}
