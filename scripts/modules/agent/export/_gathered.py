# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The bpy stubs leave the depsgraph's instances and many collection members untyped.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
A scene as an engine holds it: the models in it, each once however often it is seen and whatever puts it there (a
linked duplicate, a collection instance, scattered points), where each of them is, its figures and its lands.
"""

from __future__ import annotations

import contextlib
from collections.abc import Generator, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from ._fingerprint import Print, of_figure, of_mesh, open_materials
from ._looks import is_volume, look
from ._records import KEYS, armature_of, record

__all__ = ("EXPORTED", "Figure", "Land", "Model", "Placed", "Seen", "gather", "laid_first", "lay_first", "snapshot")

Floats = npt.NDArray[np.float64]
Floats32 = npt.NDArray[np.float32]

#: Counted in every fingerprint: raised when what an export writes for the same content changes, so that all is sent
#: again. 2: each face keeps its slot, and its pictures' UVs come first.
EXPORTED = 2
#: Kinds of object that stand for nothing an engine draws, or, from CURVE on, whose surface comes beside them as a
#: mesh: not told of.
_SILENT = ('EMPTY', 'ARMATURE', 'LATTICE', 'SPEAKER', 'LIGHT_PROBE', 'CURVE', 'SURFACE', 'FONT', 'META')
#: Records of objects that stand in for others from far off.
_STAND_INS = ("agent_hlod", "agent_impostor")


@dataclass
class Model:
    """A mesh the scene shows, once or many times."""

    #: What it comes from, the first by name first: ``mesh:<name>``, ``object:<name>`` for a mesh that is shown
    #: otherwise than it is (by modifiers, or with materials, LOD levels or collision of the object's own) and for a
    #: curve, text or metaball, ``loose:<object>:<mesh>`` for one that geometry nodes make.
    sources: list[str]
    print: Print
    #: Its material slots' materials.
    materials: list[bpy.types.Material | None]
    #: The slots some face of which is seen from behind.
    open: set[int]
    #: Where it is, as Blender's world matrices.
    places: list[Floats] = field(default_factory=list[Floats])
    #: What stands at each of those: the object, and the one that put it there ("" for one that stands by itself).
    who: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])
    #: The object whose LOD levels, collision and sockets come with it, None without any.
    owner: str | None = None


@dataclass
class Figure:
    """An armature with the meshes it deforms, and those its bones carry, such as eyes."""

    armature: bpy.types.Object
    meshes: list[bpy.types.Object]
    print: Print
    place: Floats
    #: The names of the materials some face of which is seen from behind.
    open: set[str]


@dataclass
class Land:
    """A landscape's ground (``agent.landscape``)."""

    terrain: bpy.types.Object
    print: Print
    #: Where its middle is.
    place: tuple[float, float, float]


@dataclass
class Placed:
    """A light or an empty, and where it is."""

    obj: bpy.types.Object
    place: Floats
    #: The object that put it there; "" for one that stands by itself.
    holder: str = ""


@dataclass
class Seen:
    """What ``gather`` found."""

    models: list[Model] = field(default_factory=list[Model])
    figures: list[Figure] = field(default_factory=list[Figure])
    lands: list[Land] = field(default_factory=list[Land])
    #: The lights, which are in ``skipped`` too: an engine gets either the one or the other.
    lights: list[Placed] = field(default_factory=list[Placed])
    #: The empties that stand by themselves and show nothing, such as a mark for where somebody starts.
    empties: list[Placed] = field(default_factory=list[Placed])
    #: What an engine does not get from here, and why.
    skipped: dict[str, list[str]] = field(default_factory=dict[str, list[str]])


def _within(scope: bpy.types.Collection | None) -> set[bpy.types.Object] | None:
    return None if scope is None else set(scope.all_objects)


def _parts() -> dict[str, list[tuple[str, bpy.types.Object, dict[str, Any]]]]:
    """Each object's LOD levels, collision hulls and sockets: (record's key, object, record) by the object's name."""
    found: dict[str, list[tuple[str, bpy.types.Object, dict[str, Any]]]] = {}
    for obj in bpy.data.objects:
        for key in KEYS:
            held = record(obj, key)
            if held is not None and not (key == "agent_lod" and int(held.get("level", 0)) == 0):
                found.setdefault(str(held.get("of", "")), []).append((key, obj, held))
    return found


def _is_part(obj: bpy.types.Object) -> bool:
    lod = record(obj, "agent_lod")
    return (record(obj, "agent_collision") is not None or record(obj, "agent_socket") is not None
            or (lod is not None and int(lod.get("level", 0)) > 0))


def _parts_print(name: str, parts: Mapping[str, list[tuple[str, bpy.types.Object, dict[str, Any]]]]) -> list[object]:
    """What makes the LOD levels, hulls and sockets of the object ``name``: each one's mesh, record and place on it."""
    owner = bpy.data.objects[name]
    out: list[object] = []
    for key, obj, held in sorted(parts.get(name, ()), key=lambda each: (each[0], each[1].name)):
        beside = np.round(np.array(owner.matrix_world.inverted_safe() @ obj.matrix_world), 4).ravel().tolist()
        mesh = of_mesh(obj.data).exact if isinstance(obj.data, bpy.types.Mesh) else ""
        kept = {name: value for name, value in held.items() if name not in ("of", "lost_attributes")}
        out.append((key, mesh, beside, repr(sorted(kept.items(), key=lambda each: each[0]))))
    own = record(owner, "agent_lod")
    out.append(None if own is None else own.get("screen_size"))
    return out


def _owned(graph: Any, shown: Any, obj: bpy.types.Object) -> bool:
    """Whether an instance shows the mesh of the object ``obj``, not one its nodes or its curve make beside it."""
    return obj.type == 'MESH' and shown.data is not None and graph.id_eval_get(obj).data == shown.data


def _where(each: Any, shown: Any) -> Floats:
    """Where an instance is, as a world matrix."""
    return np.array(each.matrix_world if each.is_instance else shown.matrix_world, dtype=np.float64)


def _slots(shown: Any, *, owned: bool) -> list[bpy.types.Material | None]:
    """The materials an instance is drawn with."""
    held: Iterable[Any] = ((slot.material for slot in shown.material_slots) if owned and len(shown.material_slots)
                           else shown.data.materials)
    return [None if each is None else each.original for each in held]


class _Sources:
    """What each instance's mesh comes from (``Model.sources``), the same each time a scene is read."""

    def __init__(self, parts: Iterable[str]) -> None:
        #: The objects with LOD levels, collision or sockets of their own.
        self.parts: set[str] = set(parts)
        self.told: dict[str, tuple[object, ...]] = {}

    def __call__(self, shown: Any, obj: Any, *, owned: bool,
                 slots: Sequence[bpy.types.Material | None]) -> tuple[tuple[object, ...], str]:
        """What tells the mesh an instance shows from others, and what it comes from."""
        if obj.type != 'MESH':
            base = f"object:{obj.name}"
        elif not owned:
            base = f"loose:{obj.name}:{shown.data.name}"
        elif (obj.name in self.parts or any(each.show_viewport for each in obj.modifiers)
                or any(slot.link == 'OBJECT' for slot in obj.material_slots)):
            base = f"object:{obj.name}"
        else:
            base = f"mesh:{obj.data.name_full}"
        # Each object has a copy of its mesh here, also where the scene's objects share one.
        key = (base if owned else shown.data.as_pointer(),
               tuple(None if slot is None else slot.name_full for slot in slots))
        source, count = base, 1
        while self.told.setdefault(source, key) != key:  # nodes give all their meshes one name
            count += 1
            source = f"{base}#{count}"
        return key, source


class _Reader:
    """The scene's instances read one by one."""

    def __init__(self, scope: bpy.types.Collection | None, terrain: str) -> None:
        self.inside: set[bpy.types.Object] | None = _within(scope)
        self.terrain: str = terrain
        self.graph: Any = bpy.context.evaluated_depsgraph_get()
        self.parts: dict[str, list[tuple[str, bpy.types.Object, dict[str, Any]]]] = _parts()
        self.source: _Sources = _Sources(self.parts)
        self.seen: Seen = Seen()
        self.found: dict[tuple[object, ...], Model] = {}
        self.skinned: dict[bpy.types.Object, list[bpy.types.Object]] = {}
        #: The meshes that hang on a bone.
        self.carried: list[bpy.types.Object] = []

    def skip(self, why: str, name: str) -> None:
        told = self.seen.skipped.setdefault(why, [])
        if name not in told:
            told.append(name)

    def read(self) -> None:
        for each in self.graph.object_instances:
            shown: Any = each.object
            obj: bpy.types.Object = shown.original
            holder: bpy.types.Object = each.parent.original if each.is_instance and each.parent is not None else obj
            if (self.inside is not None and holder not in self.inside) or not each.show_self:
                continue
            self.one(each, shown, obj, holder)
        for obj in self.carried:
            assert obj.parent is not None
            if obj.parent in self.skinned:
                self.skinned[obj.parent].append(obj)
            else:  # on bones that deform nothing: a thing like any other
                shown = self.graph.id_eval_get(obj)
                self.stands(shown, obj, "", np.array(shown.matrix_world, dtype=np.float64), owned=True)

    def one(self, each: Any, shown: Any, obj: bpy.types.Object, holder: bpy.types.Object) -> None:
        """One instance: ``shown`` evaluated of ``obj``, put there by ``holder``."""
        owned = _owned(self.graph, shown, obj)
        if shown.type != 'MESH' or shown.data is None:
            self.unseen(each, shown, obj, holder)
            if shown.type not in _SILENT:
                self.skip(f"{str(shown.type).replace('_', ' ').lower()}s are made in the engine", obj.name)
            return
        if owned and _is_part(obj):
            return
        if holder.hide_render:  # a cutter, a guide: there to work with
            self.skip("hidden in renders", holder.name)
            return
        if owned and any(obj.get(key) is not None for key in _STAND_INS):
            self.skip("stands in for others from far off: the engine makes its own", obj.name)
            return
        armature = armature_of(obj) if owned else None
        if armature is not None:
            if each.is_instance:
                self.skip("a figure in a collection instance: put the figure itself in the scene", holder.name)
            else:
                self.skinned.setdefault(armature, []).append(obj)
            return
        matrix = _where(each, shown)
        if owned and self.land(each, obj, matrix):
            return
        if owned and not each.is_instance and obj.parent is not None and obj.parent_type == 'BONE':
            self.carried.append(obj)
            return
        self.stands(shown, obj, holder.name if each.is_instance else "", matrix, owned=owned)

    def stands(self, shown: Any, obj: bpy.types.Object, holder: str, matrix: Floats, *, owned: bool) -> None:
        """A model noted where it is; ``holder``: what put it there, "" for one that stands by itself."""
        if abs(float(np.linalg.det(matrix[:3, :3]))) < 1e-12:
            return  # scaled to nothing: nothing to see
        found = self.model(shown, obj, owned=owned)
        if found is not None:
            found.places.append(matrix)
            found.who.append((obj.name, holder))

    def unseen(self, each: Any, shown: Any, obj: bpy.types.Object, holder: bpy.types.Object) -> None:
        """Note a light or an empty."""
        if holder.hide_render:
            return
        if shown.type == 'LIGHT':
            self.seen.lights.append(Placed(obj, _where(each, shown), holder.name if each.is_instance else ""))
        elif (shown.type == 'EMPTY' and not each.is_instance and obj.instance_type == 'NONE'
                and obj.empty_display_type != 'IMAGE' and not _is_part(obj)):
            self.seen.empties.append(Placed(obj, _where(each, shown)))

    def land(self, each: Any, obj: bpy.types.Object, matrix: Floats) -> bool:
        """Whether ``obj`` is a landscape's ground that goes as an engine's landscape: then it is noted."""
        if self.terrain != "LANDSCAPE" or obj.get("agent_field") is None or each.is_instance:
            return False
        if np.abs(matrix[:3, :3] - np.eye(3)).max() > 1e-4:
            self.skip("turned or scaled ground: sent as a mesh", obj.name)
            return False
        data = obj.data
        assert isinstance(data, bpy.types.Mesh)
        x, y, z = (float(value) for value in matrix[:3, 3])
        self.seen.lands.append(Land(obj, of_mesh(data, "land", EXPORTED), (x, y, z)))
        return True

    def model(self, shown: Any, obj: bpy.types.Object, *, owned: bool) -> Model | None:
        """The model an instance shows, read the first time it is met; None for one without faces."""
        slots = _slots(shown, owned=owned)
        key, source = self.source(shown, obj, owned=owned, slots=slots)
        found = self.found.get(key)
        if found is not None:
            if source not in found.sources:
                found.sources.append(source)
            return found
        mesh: Any = shown.data
        if not len(mesh.polygons):
            return None
        if slots and all(is_volume(slot) for slot in slots):
            self.skip("fog and smoke are made in the engine", obj.name)
            return None
        parts = _parts_print(obj.name, self.parts) if obj.name in self.parts and owned else []
        made = of_mesh(mesh, "model", EXPORTED, [None if slot is None else slot.name_full for slot in slots],
                       _laid(mesh, slots), parts)
        found = Model([source], made, slots, open_materials(mesh), owner=obj.name if parts else None)
        self.found[key] = found
        return found

    def models(self) -> list[Model]:
        """The models, those of the same content made one."""
        by_form: dict[str, list[Model]] = {}
        out: list[Model] = []
        for found in self.found.values():
            found.sources.sort()
        for found in sorted(self.found.values(), key=lambda each: each.sources[0]):
            like = by_form.setdefault(found.print.form, [])
            same = next((each for each in like if each.print.same(found.print)), None)
            if same is None:
                like.append(found)
                out.append(found)
            else:
                same.sources.extend(found.sources)
                same.places.extend(found.places)
                same.who.extend(found.who)
        return out

    def figures(self) -> list[Figure]:
        from .engines import _actions, _gather  # pyright: ignore[reportPrivateUsage]

        out: list[Figure] = []
        for armature, meshes in sorted(self.skinned.items(), key=lambda each: each[0].name):
            whole = [mesh for mesh in sorted(meshes, key=lambda each: each.name)
                     if not any(mesh.get(key) is not None for key in _STAND_INS)]
            asset = _gather([armature, *whole])
            actions = [action for action, _slot in _actions(asset, None)]
            looks = [None if slot.material is None else slot.material.name_full
                     for mesh in whole for slot in mesh.material_slots]
            parts = [_parts_print(each.name, self.parts) for each in (armature, *whole) if each.name in self.parts]
            laid = [_laid(mesh.data, [slot.material for slot in mesh.material_slots]) for mesh in whole]
            made = of_figure(armature, whole, actions, "figure", EXPORTED, looks, laid, parts)
            behind = {look.name_full for mesh in whole for index in open_materials(cast(bpy.types.Mesh, mesh.data))
                      if index < len(mesh.material_slots) and (look := mesh.material_slots[index].material) is not None}
            out.append(Figure(armature, whole, made, np.array(armature.matrix_world, dtype=np.float64), behind))
        return out


def gather(scope: bpy.types.Collection | None = None, *, terrain: str = "LANDSCAPE") -> Seen:
    """
    What the viewport shows of ``scope`` (None: the scene).

    :param terrain: ``LANDSCAPE``: a landscape's ground is a ``Land``; ``MESH``: a model like any other.
    """
    if bpy.context.view_layer is not None:
        bpy.context.view_layer.update()
    reader = _Reader(scope, terrain)
    reader.read()
    reader.seen.models = reader.models()
    reader.seen.figures = reader.figures()
    return reader.seen


def _laid(mesh: Any, slots: Sequence[bpy.types.Material | None]) -> list[tuple[int, str]]:
    """The slots whose pictures are laid by another UV map than the mesh's first, the one an engine reads; and by
    which."""
    if len(mesh.uv_layers) < 2:
        return []
    active = next((layer.name for layer in mesh.uv_layers if layer.active_render), mesh.uv_layers[0].name)
    laid = [(slot, look(material).uv_map) for slot, material in enumerate(slots)]
    return [(slot, name or active) for slot, name in laid
            if name is not None and (name or active) in mesh.uv_layers and (name or active) != mesh.uv_layers[0].name]


def lay_first(mesh: bpy.types.Mesh) -> None:
    """Write the UVs the faces of a mesh (a copy) are laid by into its first UV map, the one an engine reads."""
    if laid := _laid(mesh, list(mesh.materials)):
        _ = _written_first(mesh, laid)


def _written_first(mesh: Any, laid: Sequence[tuple[int, str]]) -> Floats32:
    """The same for the slots of ``_laid``; what the first UV map held."""
    first = np.empty((len(mesh.loops), 2), dtype=np.float32)
    mesh.uv_layers[0].uv.foreach_get("vector", first.ravel())
    was = first.copy()
    index = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("material_index", index)
    sides = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", sides)
    of_corner = np.repeat(index, sides)
    for slot, name in laid:
        other = np.empty_like(first)
        mesh.uv_layers[name].uv.foreach_get("vector", other.ravel())
        first[of_corner == slot] = other[of_corner == slot]
    mesh.uv_layers[0].uv.foreach_set("vector", first.ravel())
    return was


@contextlib.contextmanager
def laid_first(figure: Figure) -> Generator[None]:
    """The figure's meshes with the UVs their pictures are laid by in their first UV map, the one an engine reads, for
    as long as the block runs."""
    kept: list[tuple[Any, Floats32]] = []
    try:
        for mesh in figure.meshes:
            laid = _laid(mesh.data, [slot.material for slot in mesh.material_slots])
            if laid:
                kept.append((mesh.data, _written_first(mesh.data, laid)))
                cast(Any, mesh.data).update()
        yield
    finally:
        for data, was in reversed(kept):
            data.uv_layers[0].uv.foreach_set("vector", was.ravel())
            data.update()


def snapshot(sources: Sequence[str]) -> dict[str, bpy.types.Mesh]:
    """A copy of each of the models with ``sources`` (the first of each), as the scene shows it, by its source; what an
    engine is given needs ``lay_first`` too. The caller removes them."""
    wanted = set(sources)
    out: dict[str, bpy.types.Mesh] = {}
    graph: Any = bpy.context.evaluated_depsgraph_get()
    tell = _Sources(_parts())
    for each in graph.object_instances:
        shown: Any = each.object
        if shown.type != 'MESH' or shown.data is None or len(out) == len(wanted):
            continue
        obj: Any = shown.original
        owned = _owned(graph, shown, obj)
        slots = _slots(shown, owned=owned)
        _key, source = tell(shown, obj, owned=owned, slots=slots)
        if source in wanted and source not in out:
            made = bpy.data.meshes.new_from_object(shown, preserve_all_data_layers=True, depsgraph=graph)
            # Not cleared: that would give every face the first of them.
            while len(made.materials) < len(slots):
                made.materials.append(None)
            for index, slot in enumerate(slots):
                made.materials[index] = slot
            out[source] = made
    return out
