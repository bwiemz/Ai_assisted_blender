# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The bpy stubs leave slots, modifiers and UV maps untyped.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Which of a scene's materials are drawn onto pictures (``_drawn``) for an engine, and when: again only where something
that shows on them changed, and with a ``patience`` as many as it lasts for, the others the next time.
"""

from __future__ import annotations

import contextlib
import tempfile
import time
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np

from .. import _file_summary as summary
from ._drawn import (
    DETAIL,
    Group,
    Pixels,
    Prints,
    Reads,
    Sheet,
    Wrap,
    dressed,
    kept_apart,
    lay_on,
    put_away,
    reads,
    sheet_of,
    sheet_pictures,
    worn_by,
    wrap_pictures,
    wraps_of,
)
from ._fingerprint import Print, digest
from ._gathered import Figure, Model, snapshot
from ._layout import Laid
from ._looks import Look, look
from ._shared import aside, compared

__all__ = ("Asked", "Painter", "numbers_of", "waiting_of")

#: What a surface that is told by the viewport alone, or by the inputs of a shader group, is named.
_GUESSED = frozenset({"Surface"})
#: How many times as finely figures are drawn as things are.
_FACE = 4.0


@dataclass
class Asked:
    """Something to be drawn."""

    #: Once for all, or onto a model: onto one set of pictures, or several.
    what: Sheet | tuple[Wrap, ...]
    #: Of what it is drawn, the mesh too.
    print: str
    #: For a figure's mesh, its object.
    obj: bpy.types.Object | None = None


@dataclass
class Painter:
    """
    What is drawn for one scene.

    :ivar detail: One of ``DETAIL``; ``NONE`` draws nothing.
    :ivar before: What was drawn before: the print of each by its key.
    :ivar through: How one sees through each of the sets of pictures of what is drawn (see ``blend``), those of before
        too.
    """

    detail: str
    before: Mapping[str, str]
    through: dict[str, list[str]] = field(default_factory=dict[str, list[str]])
    #: Whether ``surface`` is wanted as Unity's pipelines take it: metallic, and how smooth in the fourth channel.
    smooth: bool = False
    looks: dict[str, Look] = field(default_factory=dict[str, Look])
    read: dict[str, Reads] = field(default_factory=dict[str, Reads])
    prints: Prints = field(default_factory=Prints)
    #: What there is to draw: a material's by ``material:<name>``, a model's or a figure's mesh's by the key given.
    asked: dict[str, Asked] = field(default_factory=dict[str, Asked])
    #: What each looks like now, as PNG files, where it was drawn now; and where a model's faces lie on them.
    drawn: dict[str, dict[str, bytes]] = field(default_factory=dict[str, dict[str, bytes]])
    laid: dict[str, list[Laid]] = field(default_factory=dict[str, list[Laid]])
    #: What is left for another time, and what could not be drawn.
    waiting: list[str] = field(default_factory=list[str])
    failed: dict[str, str] = field(default_factory=dict[str, str])
    _sheets: dict[str, Sheet | None] = field(default_factory=dict[str, Sheet | None])
    #: What scatters things that wear a material.
    _wearers: dict[str, set[str]] = field(default_factory=dict[str, set[str]])

    def look(self, material: bpy.types.Material) -> Look:
        """What ``material`` looks like, worked out once."""
        name = material.name_full
        if name not in self.looks:
            self.looks[name] = look(material)
        return self.looks[name]

    def _alone(self, material: bpy.types.Material) -> Sheet | bool:
        """How ``material`` is drawn: once for all, or (True) onto what wears it, or (False) not at all."""
        name, seen = material.name_full, self.look(material)
        if self.detail == "NONE" or seen.surface is None or not set(seen.approximate) - _GUESSED:
            return False
        if name not in self.read:
            self.read[name] = reads(seen.surface)
            self._sheets[name] = sheet_of(material, seen, self.read[name], self.prints, DETAIL[self.detail])
        sheet = self._sheets[name]
        if sheet is None:
            return True
        _ = self.asked.setdefault(f"material:{name}", Asked(sheet, sheet.print))
        return sheet

    def _ask(self, key: str, source: str, materials: Sequence[bpy.types.Material | None], behind: Iterable[int],
             places: Sequence[Any], owner: bpy.types.Object | None, holders: Sequence[str], mesh: str, *,
             figure: bool) -> None:
        slots: list[int] = []
        for index, material in enumerate(materials):
            alone = material is not None and self._alone(material)
            if alone is True:
                slots.append(index)
            elif isinstance(alone, Sheet):
                name = alone.material.name_full
                self._wearers.setdefault(name, set()).update(holders)
                worn = worn_by(alone, self.read[name], owner, sorted(self._wearers[name]), self.prints)
                self.asked[f"material:{name}"] = Asked(worn, worn.print)
        if slots:
            detail = DETAIL[self.detail]
            if figure:  # one looks them in the face
                detail = replace(detail, density=detail.density * _FACE)
            wraps = wraps_of(source, materials, self.looks, self.read, slots, behind, places, owner, holders,
                             self.prints, detail, split=not figure)
            self.asked[key] = Asked(wraps, digest([wrap.print for wrap in wraps], mesh), owner if figure else None)

    def model(self, key: str, model: Model, made: Print, was: Mapping[str, Any] | None) -> None:
        """
        A model that is sent.

        :param made: Its fingerprint, and ``was``: its entry of the last time, for what differs in the last bits alone.
        """
        same = was is not None and compared(was).same(made)
        owner = bpy.data.objects.get(model.who[0][0]) if model.who else None
        self._ask(key, model.sources[0], model.materials, model.open, model.places, owner,
                  sorted({holder for _name, holder in model.who if holder}),
                  cast(Mapping[str, Any], was)["print"]["exact"] if same else made.exact, figure=False)

    def figure(self, name: str, figure: Figure) -> None:
        """A figure that is sent: each of its meshes by ``part_of``."""
        for obj in figure.meshes:
            materials = [slot.material for slot in obj.material_slots]
            if any(material is not None and self._alone(material) is True for material in materials):
                mesh = digest(summary.data_fingerprint(cast(bpy.types.Mesh, obj.data)),
                              [(each.type, each.name) for each in obj.modifiers])
                behind = [index for index, each in enumerate(materials) if each is not None and each.name_full in figure.open]
                self._ask(self.part_of(name, figure, obj), obj.name, materials, behind,
                          [np.array(obj.matrix_world, dtype=np.float64)], obj, (), mesh, figure=True)

    @staticmethod
    def part_of(name: str, figure: Figure, obj: bpy.types.Object) -> str:
        """What a mesh of a figure is called here."""
        return name if len(figure.meshes) == 1 else f"{name} {obj.name}"

    def wraps(self, key: str) -> tuple[Wrap, ...]:
        """How the model ``key`` is drawn: none for one that is not."""
        found = self.asked.get(key)
        return found.what if found is not None and isinstance(found.what, tuple) else ()

    def slots(self, key: str) -> frozenset[int]:
        """Which of the material slots of the model ``key`` are drawn."""
        return frozenset[int]().union(*(wrap.slots for wrap in self.wraps(key)))

    def groups(self, key: str) -> list[tuple[str, int, Group]]:
        """What of the model ``key`` is one material in the engine: what that is called in the model's file, on which of
        its sets of pictures it is, and what it shows."""
        found = [(index, group) for index, wrap in enumerate(self.wraps(key)) for group in wrap.groups]
        return [(f"{key} (drawn)" if number == 0 else f"{key} (drawn {number + 1})", index, group)
                for number, (index, group) in enumerate(found)]

    def pictures(self, key: str, index: int = 0) -> list[tuple[str, str]]:
        """The pictures of something that is drawn, or of one of a model's sets: for what each is (``base``, ``normal``,
        ``emission``, ``surface``), and its key in ``drawn``."""
        what = self.asked[key].what
        channels = what.channels if isinstance(what, Sheet) else what[index].channels
        out = [file for file, channel in (("base", "color"), ("normal", "normal"), ("emission", "emission"))
               if channel in channels]
        if channels & {"roughness", "metallic"}:
            out.append("surface")
        return [(file, file if index == 0 else f"{index + 1} {file}") for file in out]

    def files(self, key: str) -> list[str]:
        """All of its keys in ``drawn``."""
        return [file for index in range(max(len(self.wraps(key)), 1)) for _what, file in self.pictures(key, index)]

    def sheet(self, material: str) -> Sheet | None:
        """How the material called so is drawn once for all, None for one that is not."""
        found = self.asked.get(f"material:{material}")
        return found.what if found is not None and isinstance(found.what, Sheet) else None

    def blend(self, key: str, index: int, seen: Look) -> str:
        """How one sees through ``seen``, one of the materials of a set of pictures: as an engine is to show it."""
        if seen.surface is None or isinstance(seen.surface.opacity, tuple) or "opacity" in seen.pictures:
            return seen.blend
        found = self.through.get(key, [])
        return found[index] if index < len(found) else seen.blend

    def held(self, key: str) -> bool:
        """Whether something waits, or failed, that was drawn before: it stays as it is until its turn."""
        return key not in self.asked and key in self.before and (key in self.waiting or key in self.failed)

    def draw(self, there: Callable[[str], bool], patience: float | None) -> None:
        """
        Draw what changed. What there is no time for, or cannot be drawn, is not ``asked`` any more after this.

        :param there: Whether the pictures of something that did not change are where they were put.
        :param patience: Seconds; one at least is drawn, unless it is 0. None: as long as it takes.
        """
        todo = [key for key, each in self.asked.items() if self.before.get(key) != each.print or not there(key)]
        # First what somebody works on, which they have seen drawn; then what is soon done, which most things are.
        todo.sort(key=lambda key: (key not in self.before, isinstance(self.asked[key].what, tuple), key))
        until = None if patience is None else time.perf_counter() + patience
        if patience == 0.0:
            self._leave(todo)
            return
        sources = [self.wraps(key)[0].source for key in todo if self.wraps(key) and self.asked[key].obj is None]
        meshes = snapshot(sources) if sources else {}
        drafts: dict[str, Any] = {}
        try:
            for index, key in enumerate(todo):
                if index and until is not None and time.perf_counter() > until:
                    self._leave(todo[index:])
                    break
                try:
                    self._one(key, meshes, drafts)
                except (OSError, RuntimeError, ValueError) as ex:
                    self.failed[key] = str(ex)
                    del self.asked[key]
        finally:
            put_away(drafts)
            bpy.data.batch_remove(list(meshes.values()))

    def told(self) -> dict[str, list[str]]:
        """What of this ``sync.send`` tells: what was drawn, and what waits to be."""
        return {"drawn": sorted(key.removeprefix("material:") for key in self.drawn),
                "waiting": waiting_of({"waiting": self.waiting})}

    def _leave(self, keys: Iterable[str]) -> None:
        for key in keys:
            self.waiting.append(key)
            del self.asked[key]

    def _one(self, key: str, meshes: Mapping[str, bpy.types.Mesh], drafts: dict[str, Any]) -> None:
        asked = self.asked[key]
        if isinstance(asked.what, Sheet):
            made = sheet_pictures(asked.what)
            self.drawn[key], self.through[key] = _files(made.pictures, asked.what.channels, self.smooth), [made.through]
            return
        wraps = asked.what
        out: dict[str, bytes] = {}
        laid: list[Laid] = []
        through: list[str] = []
        with contextlib.nullcontext(meshes.get(wraps[0].source)) if asked.obj is None else _at_rest(asked.obj) as mesh:
            if mesh is None:
                raise ValueError(f"{wraps[0].source} is not seen any more")
            for index, wrap in enumerate(wraps):
                laid.append(kept_apart(wrap, mesh))
                name = lay_on(mesh, laid[-1])
                with contextlib.nullcontext(mesh) if asked.obj is None else _modified(asked.obj, mesh) as whole:
                    made = wrap_pictures(wrap, whole, laid[-1], drafts)
                through.append(made.through)
                files = _files(made.pictures, wrap.channels, self.smooth)
                out |= {file: files[what] for what, file in self.pictures(key, index)}
                mesh.uv_layers.remove(mesh.uv_layers[name])
        self.laid[key] = laid
        self.drawn[key], self.through[key] = out, through

    def dress(self, key: str, mesh: bpy.types.Mesh) -> list[bpy.types.Material]:
        """``mesh``, a copy of the model's, given its places on the pictures and one material for each of ``groups``. The
        caller removes them."""
        wraps = self.wraps(key)
        laid = self.laid.get(key) or [kept_apart(wrap, mesh) for wrap in wraps]
        made = [bpy.data.materials.new(name) for name, _index, _group in self.groups(key)]
        dressed(mesh, wraps, laid, made)
        return made

    @contextlib.contextmanager
    def dressed(self, name: str, figure: Figure) -> Generator[None]:
        """The figure's own objects wearing what is drawn, for as long as the block runs."""
        kept: list[tuple[Any, Any, list[tuple[str, Any]]]] = []
        made: list[bpy.types.ID] = []
        try:
            for obj in figure.meshes:
                key = self.part_of(name, figure, obj)
                if not self.wraps(key):
                    continue
                kept.append((obj, obj.data, [(slot.link, slot.material) for slot in obj.material_slots]))
                mesh = _worn(obj)
                made += [mesh, *self.dress(key, mesh)]
                for slot in obj.material_slots:
                    slot.link = 'DATA'
                obj.data = mesh
            yield
        finally:
            for obj, data, slots in kept:
                obj.data = data
                for slot, (link, material) in zip(obj.material_slots, slots, strict=False):
                    slot.link = link
                    if link == 'OBJECT':
                        slot.material = material
            bpy.data.batch_remove(made)


def waiting_of(state: Mapping[str, Any]) -> list[str]:
    """What waits to be drawn, by the name of the material or model."""
    return sorted(key.removeprefix("material:") for key in state.get("waiting", ()))


def _worn(obj: bpy.types.Object) -> bpy.types.Mesh:
    """A copy of an object's mesh in the materials the object wears."""
    mesh = cast(bpy.types.Mesh, cast(bpy.types.Mesh, obj.data).copy())
    for index, slot in enumerate(obj.material_slots):
        mesh.materials[index] = slot.material
    return mesh


@contextlib.contextmanager
def _at_rest(obj: bpy.types.Object) -> Generator[bpy.types.Mesh]:
    """A copy of a figure's mesh, as it is before its modifiers."""
    mesh = _worn(obj)
    try:
        yield mesh
    finally:
        bpy.data.meshes.remove(mesh)


@contextlib.contextmanager
def _modified(obj: bpy.types.Object, mesh: bpy.types.Mesh) -> Generator[bpy.types.Mesh]:
    """``mesh`` as ``obj`` would show it at rest: with its modifiers but for the skeleton, in its first shape."""
    copy = cast(bpy.types.Object, obj.copy())
    whole = None
    try:
        copy.data = mesh
        copy.parent = None
        copy.animation_data_clear()
        copy.constraints.clear()
        for modifier in [each for each in copy.modifiers if each.type == 'ARMATURE' or not each.show_viewport]:
            copy.modifiers.remove(modifier)
        if mesh.shape_keys is not None:
            copy.shape_key_clear()
        with aside() as scene:
            scene.collection.objects.link(copy)
            layer = scene.view_layers[0]
            layer.update()
            graph = cast(bpy.types.Depsgraph, layer.depsgraph)
            whole = bpy.data.meshes.new_from_object(copy.evaluated_get(graph), preserve_all_data_layers=True,
                                                    depsgraph=graph)
            scene.collection.objects.unlink(copy)
        yield whole
    finally:
        bpy.data.objects.remove(copy)
        if whole is not None:
            bpy.data.meshes.remove(whole)


def _files(made: Mapping[str, Pixels], channels: frozenset[str], smooth: bool) -> dict[str, bytes]:
    """
    What was drawn as PNG files: ``base`` (colours, and how much shows through in the fourth channel where that is
    drawn), ``normal``, ``emission``, and ``surface``: how rough in the second channel and how metallic in the third, or
    with ``smooth`` how metallic in the first and how smooth in the fourth.
    """
    from ..texture._png import write_png

    planes = dict(made)
    out: dict[str, Pixels] = {}
    numbers = planes.pop("surface", None)
    for what, pixels in planes.items():
        out["base" if what == "color" else what] = pixels
    if numbers is not None:
        if "opacity" in channels:
            out["base"] = np.concatenate([out["base"], numbers[:, :, :1]], axis=2)
        if channels & {"roughness", "metallic"}:
            whole = np.ones_like(numbers[:, :, :1])
            out["surface"] = np.concatenate([numbers[:, :, 2:], whole, whole, 1.0 - numbers[:, :, 1:2]]
                                            if smooth else [whole, numbers[:, :, 1:]], axis=2)
    with tempfile.TemporaryDirectory(prefix="agent_drawn_") as spare:
        return {what: write_png(Path(spare) / f"{what}.png", pixels, bit_depth=8).read_bytes()
                for what, pixels in out.items()}


def numbers_of(seen: Look, channels: frozenset[str]) -> Look:
    """``seen`` as what its pictures are multiplied with: 1 for what is on one."""
    one = (1.0, 1.0, 1.0)
    return Look(one if "color" in channels else seen.color, 1.0 if "roughness" in channels else seen.roughness,
                1.0 if "metallic" in channels else seen.metallic, one if "emission" in channels else seen.emission,
                1.0 if "opacity" in channels else seen.opacity, seen.culled, seen.blend)
