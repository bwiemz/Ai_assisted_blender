# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The bpy stubs leave custom properties, nodes and collections untyped.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The pieces of what breaks in the game: a model as the project has it, with the pictures drawn for it, broken up by
``agent.breaking``, as one file of pieces that wear the project's own materials.
"""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._breakage import KINDS, MADE_OF
from ..breaking import _out, _sim, shatter
from ..breaking._paint import colour_of
from ..breaking._solids import kind_of
from ..export._fingerprint import digest
from ..export._gathered import snapshot
from ..export._glb import Glb
from ..export._project import Sent
from ..export._shared import aside
from ..export.engines import EXPORT_SETTINGS
from ..landscape._make import all_or_nothing, made_since

__all__ = ("Broken", "break_up", "print_of")

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int32]

#: Counted in the print of pieces: raised when the same thing is broken up otherwise, so that all are made anew.
_PIECED = 1
#: What stays of a window when its glass is gone.
_REST = "Rest"
#: On a material here: what the project calls it.
_CALLED = "agent_called"

#: What a file of pieces comes with, as the game reads it: ``mass``, ``list`` (the pieces) and ``joints`` (two of them
#: and the blow, in N s, that parts them).
Broken = dict[str, Any]


def print_of(sent: Sent, name: str, count: int, only_glass: bool) -> str:
    """What the pieces of a model depend on."""
    return digest(_PIECED, sent.state["models"][name]["hash"], count, only_glass)


def break_up(sent: Sent, name: str, count: int, *, only_glass: bool, into: Path) -> Broken:
    """
    Break a model of the project up.

    :param name: What the project calls it.
    :param count: About how many pieces.
    :param only_glass: Break the glass in it, and leave the rest whole where it is: a window.
    :param into: The file of the pieces.
    :raises ValueError: When it cannot be broken, or is not drawn yet as the project is to have it.
    """
    source = sent.models[name].sources[0]
    with all_or_nothing() as before:
        try:
            mesh = snapshot([source]).get(source)
            if mesh is None:
                raise ValueError(f"{name} is not seen any more")
            _wear(sent, name, mesh)
            with aside(in_window=True) as scene:
                return _pieces(scene, name, mesh, count, only_glass, into)
        finally:
            bpy.data.batch_remove(made_since(before))


def _slots(mesh: bpy.types.Mesh) -> Ints:
    out = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("material_index", out)
    return np.clip(out, 0, max(len(mesh.materials) - 1, 0))


def _wear(sent: Sent, name: str, mesh: bpy.types.Mesh) -> None:
    """Have a copy of a model's mesh wear what the project has for it. Where several materials are one there, each
    still is one by itself here, as they may break differently."""
    had, was = list(mesh.materials), _slots(mesh)
    if sent.painter.wraps(name):
        _ = sent.painter.dress(name, mesh)
    elif any(slot.startswith(f"{name} (drawn") for slot in sent.state["models"][name]["slots"]):
        raise ValueError(f"{name} waits to be drawn")  # and what the project has of it is from before
    now, is_ = list(mesh.materials), _slots(mesh)
    at = sent.level.rsplit("/", 1)[0]
    slots = sent.state["models"][name]["slots"]
    pairs, faces = np.unique(np.stack([is_, was], axis=1), axis=0, return_inverse=True)
    mesh.materials.clear()
    for wears, of in pairs.tolist():
        shown = now[wears] if wears < len(now) else None
        first = had[of] if of < len(had) else None
        made = bpy.data.materials.new("Piece")
        made.diffuse_color = (*colour_of(first), 1.0)
        made[MADE_OF] = kind_of(first) or ""
        made[_CALLED] = "" if shown is None or shown.name not in slots else f"{at}/materials/{slots[shown.name]}.tres"
        mesh.materials.append(made)
    if len(pairs):
        mesh.polygons.foreach_set("material_index", np.asarray(faces, dtype=np.int32).ravel())


def _kinds(mesh: bpy.types.Mesh) -> list[str]:
    return ["" if material is None else str(material.get(MADE_OF) or "") for material in mesh.materials]


def _keep(mesh: bpy.types.Mesh, keep: npt.NDArray[np.bool_]) -> None:
    """Only some faces of a mesh."""
    import bmesh

    work = bmesh.new()
    try:
        work.from_mesh(mesh)
        bmesh.ops.delete(work, geom=[face for face, stays in zip(work.faces, keep.tolist(), strict=True) if not stays],
                         context='FACES')
        work.to_mesh(mesh)
    finally:
        work.free()


def _pieces(scene: bpy.types.Scene, name: str, mesh: bpy.types.Mesh, count: int, only_glass: bool, into: Path) -> Broken:
    rest: bpy.types.Object | None = None
    if only_glass:
        glass = np.array([kind == "GLASS" for kind in _kinds(mesh)] or [False])[_slots(mesh)]
        if not glass.any():
            raise ValueError(f"{name} has no glass")
        if not glass.all():
            frame = cast(bpy.types.Mesh, mesh.copy())
            _keep(frame, ~glass)
            _keep(mesh, glass)
            rest = bpy.data.objects.new(_REST, frame)
            scene.collection.objects.link(rest)
    whole = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(whole)
    layer = scene.view_layers[0]
    layer.update()
    broken = _out.read(bpy.data.objects[shatter(whole, count, name="Broken")["broken"]])
    layer.update()
    held = _at_edges(broken) if only_glass else np.zeros(len(broken.pieces), dtype=np.bool_)
    listed: list[dict[str, Any]] = []
    for k, (piece, kind, mass) in enumerate(zip(broken.pieces, broken.kinds, broken.masses, strict=True)):
        where = piece.matrix_world.copy()
        piece.parent = None
        piece.matrix_world = where
        piece.name = f"Piece {k}"
        listed.append({"name": piece.name, "mass": round(float(mass), 5), "held": bool(held[k]), "fixed": False,
                       "friction": KINDS[kind].friction, "bounce": KINDS[kind].bounce})
        _plain(piece, kind)
    longest = np.array([max(piece.dimensions[:]) for piece in broken.pieces])
    bonds = _sim.strengths(broken, longest)[:, 0] if len(broken.links) else np.empty(0)
    joints = [[int(a), int(b), round(float(bond), 3)] for (a, b), bond in zip(broken.links, bonds, strict=True)]
    objects = list(broken.pieces)
    if rest is not None:
        rest.name = _REST
        objects.append(rest)
        listed.append({"name": rest.name, "mass": 1.0, "held": True, "fixed": True, "friction": 0.6, "bounce": 0.1})
    layer.update()
    into.parent.mkdir(parents=True, exist_ok=True)
    into.write_bytes(_file(objects))
    return {"mass": round(float(broken.masses.sum()), 4), "list": listed, "joints": joints}


def _at_edges(broken: _out.Broken) -> npt.NDArray[np.bool_]:
    """The pieces of panes that reach the edge of theirs, where the frame holds them."""
    points = [np.concatenate(broken.hulls(k)) + broken.centers[k] for k in range(len(broken.pieces))]
    low, high = np.array([each.min(axis=0) for each in points]), np.array([each.max(axis=0) for each in points])
    pane = list(range(len(points)))  # pieces that hang together are of one pane

    def first(k: int) -> int:
        while pane[k] != k:
            pane[k] = k = pane[pane[k]]
        return k

    for a, b in broken.links.tolist():
        pane[first(a)] = first(b)
    of = np.array([first(k) for k in range(len(points))])
    out = np.zeros(len(points), dtype=np.bool_)
    for each in np.unique(of):
        mine = of == each
        bottom, top = low[mine].min(axis=0), high[mine].max(axis=0)
        margin = 0.01 * float((top - bottom).max())
        for axis in np.argsort(top - bottom)[1:]:
            out |= mine & ((low[:, axis] < bottom[axis] + margin) | (high[:, axis] > top[axis] - margin))
    return out


def _plain(piece: bpy.types.Object, kind: str) -> None:
    """The broken faces of a piece in one colour: the pattern they have in Blender is not one an engine draws."""
    for slot in piece.material_slots:
        material = slot.material
        if material is None or _CALLED in material:
            continue
        material[_CALLED] = ""
        tree = material.node_tree
        assert tree is not None
        tree.nodes.clear()
        shader, output = tree.nodes.new("ShaderNodeBsdfPrincipled"), tree.nodes.new("ShaderNodeOutputMaterial")
        _ = tree.links.new(output.inputs["Surface"], shader.outputs[0])
        inputs: Any = shader.inputs
        inputs["Base Color"].default_value = tuple(material.diffuse_color)
        inputs["Roughness"].default_value = 0.2 if kind in ("GLASS", "ICE") else 0.85


def _file(objects: Sequence[bpy.types.Object]) -> bytes:
    """Objects as a file Godot reads, with the materials called as they are there."""
    layer = bpy.context.view_layer
    for obj in layer.objects:
        obj.select_set(obj in objects)
    layer.objects.active = objects[0]
    called = {slot.material.name: str(slot.material.get(_CALLED) or "") for obj in objects for slot in obj.material_slots
              if slot.material is not None}
    with tempfile.TemporaryDirectory(prefix="agent_play_") as spare:
        path = Path(spare) / "pieces.glb"
        with bpy.context.temp_override(selected_objects=list(objects)):
            done = bpy.ops.export_scene.gltf(filepath=str(path), use_selection=True, export_animations=False,
                                             **EXPORT_SETTINGS["GODOT"]["gltf"])
        if 'FINISHED' not in done or not path.is_file():
            raise ValueError("the pieces could not be written")
        made = Glb(path.read_bytes())
    for scene in made.data.get("scenes", ()):
        scene["name"] = "Pieces"
    made.call("materials", {name: there for name, there in called.items() if there})
    return bytes(made)
