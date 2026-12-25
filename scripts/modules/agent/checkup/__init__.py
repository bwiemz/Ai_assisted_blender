# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
A checkup: one list of what is wrong with models, in plain words, worst first, and how to mend each.

::

    from agent import checkup

    report = checkup.look(use="GAME")
    for finding in report["findings"]:
        print(finding["level"], finding["id"], finding["title"], "->", finding["fix"])
    checkup.fix("SAFE")                  # all that takes nothing away that could have been meant
    checkup.fix(["STRAY:Statue"])        # one of the others; "NGONS" for all of a kind
    checkup.show("HOLES:Statue")         # select it, to see where it is
    checkup.ignore("FLOATING:Balloon")   # it is meant

It gathers what ``health``, ``contact`` and ``export.checks`` measure, and what nothing else looks for: faces
that look the wrong way in part of a mesh, holes told from openings, corners smeared by smooth shading, walls
too thin to print, a scene in the wrong unit.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Any

import bpy

from .._checks import BUDGETS, CHECKS, LEVELS, USES, Check
from .._numbers import number, shown, whole
from .._outline import outline_off
from .._result import returns
from ..schema import suggest

__all__ = ("BUDGETS", "CHECKS", "IGNORED", "LEVELS", "USES", "Check", "fix", "ignore", "look", "show")

#: The custom property that holds what is meant to be so, on an object, or on the scene for what is about it all.
IGNORED = "agent_checkup_ignored"
_ENGINES = ("UE5", "UNITY", "GODOT")
#: The most triangles a mesh is looked at closely with, and the most objects held against each other.
_MOST, _TOGETHER = 4_000_000, 1500
#: The landmarks of a face that lie on the rims of its mouth and eyes.
_ON_THE_RIM = ("mouth_corner_L", "mouth_corner_R", "lip_top", "lip_bottom",
               "eye_outer_L", "eye_outer_R", "eye_inner_L", "eye_inner_R")


@dataclass
class _Finding:
    """What is wrong, with what its fix needs to know."""

    code: str
    object: str
    count: int
    data: dict[str, Any] = field(default_factory=dict)
    shows: bool = False
    fixable: bool = True
    #: Of the objects that share the mesh it is on, how many more there are.
    more: int = 0
    why: str = ""

    @property
    def id(self) -> str:
        return f"{self.code}:{self.object}"

    def as_dict(self, use: str) -> dict[str, Any]:
        check = CHECKS[self.code]
        words = {"n": f"{self.count:,}", "s": "" if self.count == 1 else "s", **self.data}
        note = check.note
        if self.more:
            note += f". {self.more} more object{'' if self.more == 1 else 's'} share{'s' if self.more == 1 else ''} it"
        if self.why:
            note += f". {self.why}"
        can = bool(check.fix) and self.fixable
        return {"id": self.id, "code": self.code, "level": check.levels[use], "object": self.object,
                "title": check.title.format(**words), "note": note.format(**words), "count": self.count,
                "fix": check.fix.format(**words) if can else "", "safe": can and self.data.get("safe", check.safe),
                "shows": self.shows}


@dataclass
class _Asked:
    """What a checkup was asked to look at, and how."""

    scene: bpy.types.Scene
    objects: list[bpy.types.Object]
    whole: bool
    use: str
    budget: int
    least: float
    engine: str

    @property
    def unit(self) -> float:
        """The metres a unit of the scene is long."""
        return self.scene.unit_settings.scale_length or 1.0


def _scene() -> bpy.types.Scene:
    scene = bpy.context.scene
    if scene is None:
        raise ValueError("there is no scene")
    return scene


def _objects(given: object) -> tuple[list[bpy.types.Object], bool]:
    from ._things import airy

    layer = bpy.context.view_layer
    assert layer is not None
    kinds = {'MESH', 'CURVE', 'SURFACE', 'FONT', 'META', 'ARMATURE'}
    if given is None:
        return [obj for obj in layer.objects if obj.type in kinds and obj.visible_get() and not airy(obj)], True
    if isinstance(given, (str, bpy.types.Object)):
        given = [given]
    if not isinstance(given, Iterable):
        raise TypeError(f"objects must be objects or their names, not {shown(given)}")
    chosen: list[bpy.types.Object] = []
    for item in given:
        obj = item if isinstance(item, bpy.types.Object) else layer.objects.get(item) if isinstance(item, str) else None
        if obj is None:
            hint = suggest(item, [o.name for o in layer.objects]) if isinstance(item, str) else ""
            raise ValueError(f"no object {shown(item)} in this view layer{hint}")
        if obj.type in kinds and obj not in chosen and not airy(obj):
            chosen.append(obj)
    if not chosen:
        raise ValueError("none of those has a shape to look at")
    return chosen, False


def _asked(objects: object, use: str, budget: int | None, least: float, engine: str) -> _Asked:
    for name, value, known in (("use", use, tuple(USES)), ("engine", engine, _ENGINES)):
        if value not in known:
            raise ValueError(f"{name} must be one of {', '.join(known)}, not {shown(value)}"
                             f"{suggest(value, known) if isinstance(value, str) else ''}")
    if bpy.context.mode != 'OBJECT':
        raise ValueError("go to Object Mode first")
    chosen, everything = _objects(objects)
    return _Asked(_scene(), chosen, everything, use,
                  BUDGETS[use] if budget is None else whole(budget, "budget", low=1),
                  number(least, "least_wall", low=0.0), engine)


def _ignored(owner: bpy.types.ID) -> set[str]:
    raw = owner.get(IGNORED)
    return set(raw.split()) if isinstance(raw, str) else set()


def _find(asked: _Asked, only: set[str] | None = None) -> tuple[list[_Finding], list[str], list[str]]:
    """
    All there is to say, the objects that were too large to look at closely, and what was left out as it is meant.
    ``only`` some checks are asked about: what takes long and has no part in them is left out.
    """
    with ExitStack() as cleanup:  # a drawn outline is a second shell round the surface, not a fault in it
        for obj in asked.objects:
            _ = outline_off(obj, cleanup)
        return _find_in(asked, only)


def _find_in(asked: _Asked, only: set[str] | None) -> tuple[list[_Finding], list[str], list[str]]:
    """:func:`_find` in the scene as it is evaluated."""
    from ._things import object_checks, scene_checks, together

    use, found, large = asked.use, [], []
    depsgraph = bpy.context.evaluated_depsgraph_get()
    meshes: dict[int, tuple[bpy.types.Object, list[_Finding]]] = {}
    for obj in asked.objects:
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.data if isinstance(evaluated.data, bpy.types.Mesh) else None
        found += [_Finding(item.code, obj.name, item.count, item.data, fixable=item.data.get("fixable", True))
                  for item in object_checks(obj, mesh if obj.type == 'MESH' else None, use, asked.budget)]
        if mesh is None or obj.type != 'MESH' or not (len(mesh.polygons) or len(mesh.vertices)):
            continue
        key = mesh.as_pointer()
        if key in meshes:
            for finding in meshes[key][1]:
                finding.more += 1
            continue
        if len(mesh.loops) - 2 * len(mesh.polygons) > _MOST:
            large.append(obj.name)
            continue
        found += _closely(asked, obj, evaluated, mesh, meshes)
    _rooms(asked, found)
    if len(asked.objects) <= _TOGETHER and (only is None or only & {"TWICE", "FLOATING", "FLICKER"}):
        found += [_Finding(item.code, obj.name, item.count, item.data, fixable=item.data.get("fixable", True))
                  for obj, item in together(asked.objects)]
    if use == "GAME":
        found += _for_engine(asked)
    found += [_Finding(item.code, "", item.count, {**item.data, "objects": asked.objects})
              for item in scene_checks(asked.scene, asked.objects, whole=asked.whole)]
    found = [finding for finding in found if use in CHECKS[finding.code].levels]
    meant = {finding.id for finding in found if _is_meant(asked, finding)}
    return [finding for finding in found if finding.id not in meant], large, sorted(meant)


def _rooms(asked: _Asked, findings: list[_Finding]) -> None:
    """What looks inwards and has other things in it is a room: that is how it is meant."""
    import numpy as np

    inwards = [finding for finding in findings if finding.code == "INSIDE_OUT" and finding.data["shells"]]
    if not inwards:
        return
    things = [obj for obj in asked.scene.objects if obj.type in {'MESH', 'CAMERA', 'LIGHT', 'ARMATURE'}]
    for finding in inwards:
        obj = bpy.data.objects[finding.object]
        into = obj.matrix_world.inverted_safe()
        places = np.array([into @ other.matrix_world.translation for other in things if other
                           is not obj]).reshape(-1, 3)
        found = finding.data["found"]
        for data in {id(d): d for d in (finding.data, found.data)}.values():
            data["shells"] = [shell for shell in data["shells"]
                              if not ((places > shell[1] - 1e-3) & (places < shell[2] + 1e-3)).all(axis=1).any()]
        found.which = np.sort(np.concatenate([found.data["some"], *(shell[0] for shell in found.data["shells"])]))
        finding.count = sum(len(shell[0]) for shell in finding.data["shells"]) + len(finding.data["some"])
    findings[:] = [finding for finding in findings if finding.count]


def _openings(obj: bpy.types.Object) -> list[int]:
    """The corners of a face's mouth and eyes, which are open so that they can move (``agent.retopo.templates``)."""
    marks = getattr(obj.get("agent_landmarks"), "to_dict", dict)()
    return [marks[name] for name in _ON_THE_RIM if isinstance(marks.get(name), int)]


def _is_meant(asked: _Asked, finding: _Finding) -> bool:
    owner = bpy.data.objects.get(finding.object) if finding.object else asked.scene
    return owner is not None and finding.code in _ignored(owner)


def _closely(asked: _Asked, obj: bpy.types.Object, evaluated: bpy.types.Object, mesh: bpy.types.Mesh,
             meshes: dict[int, tuple[bpy.types.Object, list[_Finding]]]) -> list[_Finding]:
    """What is wrong with a mesh as it is seen, and whether it is so in its own mesh, where it can be mended."""
    from ._mesh import MESH_CHECKS, Surface
    from ._things import thin

    own = obj.data
    assert isinstance(own, bpy.types.Mesh)
    openings = _openings(obj)
    surface = Surface(mesh, openings)
    made = [modifier.name for modifier in obj.modifiers if modifier.show_viewport]
    base = Surface(own, openings) if made and len(own.polygons) else None
    findings: list[_Finding] = []
    for code, check in MESH_CHECKS.items():
        if asked.use not in CHECKS[code].levels:
            continue
        item = check(surface)
        if not item.count:
            continue
        there = item if base is None else check(base)
        editable = own.library is None
        why = "" if there.count else f"It comes from its modifiers ({', '.join(made)})"
        findings.append(_Finding(code, obj.name, item.count, {**item.data, "found": there, "least": asked.least},
                                 shows=CHECKS[code].shows and bool(there.count), fixable=bool(there.count) and editable,
                                 why=why if editable else "It is in another file"))
    if asked.use == "PRINT" and len(mesh.polygons):
        import _agent

        crossing = _agent.mesh_health(mesh, self_intersections=True, max_pairs=1)["self_intersections"]["pairs"]
        if crossing:
            findings.append(_Finding("CROSSING", obj.name, crossing, fixable=not made))
        item = thin(evaluated, mesh, asked.least, asked.unit)
        if item is not None:
            findings.append(_Finding("THIN", obj.name, item.count, {**item.data, "found": item}, shows=not made))
    meshes[mesh.as_pointer()] = obj, findings
    return findings


def _for_engine(asked: _Asked) -> list[_Finding]:
    from ..export import checks
    from ._things import ENGINE_CHECKS

    objects = [obj for obj in asked.objects if obj.type in {'MESH', 'ARMATURE'}]
    seen: dict[str, _Finding] = {}
    for issue in checks.check(objects, target=asked.engine) if objects else ():
        if issue.code in ENGINE_CHECKS:
            finding = _Finding(issue.code, issue.object,
                               int(issue.data.get("count", len(issue.data.get("bones", "1")))),
                               {"issue": issue}, fixable=issue.fix is not None)
            _ = seen.setdefault(finding.id, finding)
    return list(seen.values())


@returns("use", "objects", "findings", "counts", "safe", "left_out", "ignored",
         nested={"counts": LEVELS, "findings": ("*",)})
def look(objects: Iterable[bpy.types.Object | str] | bpy.types.Object | str | None = None, *, use: str = "RENDER",
         budget: int | None = None, least_wall: float = 0.8, engine: str = "UE5") -> dict[str, Any]:
    """
    Look models over. Nothing is changed.

    What is seen is looked at, modifiers applied. What only a modifier brings about is told, but has no fix. What
    several objects share is told once.

    :param objects: What to look at. Default: everything seen, and whether the scene has a camera and light.
    :param use: What it is for, which decides what matters: ``RENDER``, ``GAME`` or ``PRINT``.
    :param budget: The triangles one object may have. Default: ``BUDGETS`` for ``use``.
    :param least_wall: For ``PRINT``: the thinnest wall that prints, in millimetres.
    :param engine: For ``GAME``: ``UE5``, ``UNITY`` or ``GODOT``.
    :return: ``findings``, worst first: ``[{"id", "code" (of ``CHECKS``), "level" (of ``LEVELS``), "object" ("" for
        the scene), "title", "note", "count", "fix" (what it would do, "" when it needs a person), "safe" (Fix All
        does it), "shows" (``show`` can select it)}]``; how many of each level, and how many are ``safe``;
        ``left_out``: objects over 4 million triangles, whose mesh was not looked at closely; ``ignored``: the ids
        of what was found but is meant (``ignore``).
    :raises TypeError: For something that is no object, name or number.
    :raises ValueError: For an unknown object or option, or outside Object Mode.
    """
    asked = _asked(objects, use, budget, least_wall, engine)
    found, large, meant = _find(asked)
    order = list(CHECKS)
    listed = [finding.as_dict(use) for finding in found]
    listed.sort(key=lambda item: (LEVELS.index(item["level"]), order.index(item["code"]), item["object"]))
    return {"use": use, "objects": len(asked.objects), "findings": listed,
            "counts": {level: sum(item["level"] == level for item in listed) for level in LEVELS},
            "safe": sum(item["safe"] for item in listed), "left_out": large, "ignored": meant}


def _codes(which: object) -> set[str] | None:
    """The checks some ids are of; None when it may be any."""
    if isinstance(which, str) and which not in {"SAFE", "ALL"}:
        which = [which]
    if isinstance(which, (list, tuple)):
        return {str(name).partition(":")[0] for name in which}
    return None


def _chosen(which: object, found: Sequence[_Finding], use: str) -> list[_Finding]:
    """The findings asked for by their ids, or those that are safe to mend."""
    if which in {"SAFE", "ALL"} if isinstance(which, str) else False:
        listed = [(finding, finding.as_dict(use)) for finding in found]
        return [finding for finding, item in listed if item["safe"] or (which == "ALL" and item["fix"])]
    names = [which] if isinstance(which, str) else which
    if not isinstance(names, (list, tuple, set, frozenset)):
        raise TypeError(f'which must be "SAFE", "ALL" or ids of findings, not {shown(which)}')
    known = {finding.id: finding for finding in found}
    chosen: list[_Finding] = []
    for name in names:
        if isinstance(name, str) and name in CHECKS:
            chosen += [finding for finding in found if finding.code == name and finding not in chosen]
            if any(finding.code == name for finding in found):
                continue
        if name not in known:
            raise ValueError(f"nothing found by the id {shown(name)}"
                             f"{suggest(name, list(known)) if isinstance(name, str) else ''}; look again")
        if known[name] not in chosen:
            chosen.append(known[name])
    return chosen


@returns("fixed", "failed", "report", nested={"failed": ("*",), "report": ("*",)})
def fix(which: Iterable[str] | str = "SAFE", *,
        objects: Iterable[bpy.types.Object | str] | bpy.types.Object | str | None = None, use: str = "RENDER",
        budget: int | None = None, least_wall: float = 0.8, engine: str = "UE5") -> dict[str, Any]:
    """
    Mend what ``look`` found, and look again.

    :param which: The ids of findings, or a code (``HOLES``) for all of its kind; ``SAFE``: all whose fix takes
        nothing away that could have been meant; ``ALL``: all that have a fix.
    :param objects: As given to ``look``, like all that follow.
    :return: ``fixed`` (the ids that are gone), ``failed`` (``{id: why}``: those still there) and ``report``, what
        ``look`` finds now.
    :raises ValueError: For an id nothing was found by, one that has no fix, and as ``look``.
    """
    asked = _asked(objects, use, budget, least_wall, engine)
    chosen = _chosen(which, _find(asked, _codes(which))[0], use)
    for finding in chosen:
        if not finding.as_dict(use)["fix"] and finding.code not in ([which] if isinstance(which, str) else which):
            raise ValueError(f"{finding.id} needs a person: {finding.as_dict(use)['note']}")
    chosen = [finding for finding in chosen if finding.as_dict(use)["fix"]]
    order = list(CHECKS)
    chosen.sort(key=lambda finding: order.index(finding.code))
    names = [obj.name for obj in asked.objects]
    failed: dict[str, str] = {}
    for finding in chosen:
        try:
            _mend(finding, asked)
        except (AssertionError, MemoryError, RuntimeError, TypeError, ValueError) as error:
            failed[finding.id] = str(error).strip() or type(error).__name__
    layer = bpy.context.view_layer
    assert layer is not None
    layer.update()
    there = None if asked.whole else [name for name in names if name in layer.objects]
    if there is not None and not there:
        after: dict[str, Any] = {"use": use, "objects": 0, "findings": [], "counts": dict.fromkeys(LEVELS, 0),
                                 "safe": 0,
                                 "left_out": [], "ignored": []}
    else:
        after = look(there, use=use, budget=budget, least_wall=least_wall, engine=engine)
    still = {item["id"] for item in after["findings"]}
    for finding in chosen:
        if finding.id in still:
            _ = failed.setdefault(finding.id, "it is still there; some of it needs a person")
    return {"fixed": [finding.id for finding in chosen if finding.id not in failed], "failed": failed, "report": after}


def _mend(finding: _Finding, asked: _Asked) -> None:
    from ._fixes import FIXES, MESH_FIXES
    from ._mesh import MESH_CHECKS, Surface

    code = finding.code
    obj = bpy.data.objects.get(finding.object)
    if finding.object and obj is None:
        return  # it went with another fix
    data = {**finding.data, "objects": finding.data.get("objects", asked.objects)}
    if code in MESH_CHECKS and obj is not None:
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        # Looked at anew: fixes before this one may have changed which faces it is.
        data["found"] = MESH_CHECKS[code](Surface(mesh, _openings(obj)))
        anew = _Finding(code, obj.name, data["found"].count, {**data["found"].data, "found": data["found"]})
        if code == "INSIDE_OUT":
            _rooms(asked, held := [anew])
            anew.count = len(held) and anew.count
        if not anew.count:
            return
        if code in MESH_FIXES:
            MESH_FIXES[code](mesh, data["found"])
            return
    FIXES[code](obj, data)


@returns("object", "kind", "count", "side")
def show(which: str, *, objects: Iterable[bpy.types.Object | str] | bpy.types.Object | str | None = None,
         use: str = "RENDER", budget: int | None = None, least_wall: float = 0.8,
         engine: str = "UE5") -> dict[str, Any]:
    """
    Select what a finding is about: its faces, edges or points, in Edit Mode, or its objects.

    :param which: The id of one finding, or a code for the objects of all of its kind; the rest as given to
        ``look``.
    :return: ``kind``: ``FACE``, ``EDGE``, ``VERT`` or ``OBJECT``, how many were selected, and the ``side`` of the
        object they are on: the way out from its middle, or None.
    :raises ValueError: As ``fix``.
    """
    asked = _asked(objects, use, budget, least_wall, engine)
    found = _chosen([which], _find(asked, _codes([which]))[0], use)
    finding = found[0]
    layer = bpy.context.view_layer
    assert layer is not None
    names = finding.data.get("objects") or [finding.object, finding.data.get("other", finding.object)]
    if len(found) > 1:
        names = [one.object for one in found]
    chosen = [obj for obj in layer.objects if obj.name in names or obj in names]
    for obj in layer.objects:
        obj.select_set(obj in chosen)
    first = layer.objects.get(finding.object) or (chosen[0] if chosen else None)
    layer.objects.active = first
    if not finding.shows or first is None or len(found) > 1:
        return {"object": finding.object, "kind": "OBJECT", "count": len(chosen), "side": None}
    found = finding.data["found"]
    mesh = first.data
    assert isinstance(mesh, bpy.types.Mesh)
    _select(mesh, found.kind, found.which)
    side = _side(first, mesh, found.kind, found.which)
    _ = bpy.ops.object.mode_set(mode='EDIT')
    return {"object": finding.object, "kind": found.kind, "count": len(found.which), "side": side}


def _side(obj: bpy.types.Object, mesh: bpy.types.Mesh, kind: str, which: Any) -> list[float] | None:
    """Which way out from the middle of an object some of its elements are, in the world."""
    from mathutils import Vector

    items: Any = {"VERT": mesh.vertices, "EDGE": mesh.edges, "FACE": mesh.polygons}[kind]
    some = [items[int(i)] for i in which[::max(1, len(which) // 500)]]
    verts = [item.index for item in some] if kind == "VERT" else [vert for item in some for vert in item.vertices]
    if not verts:
        return None
    place = sum((mesh.vertices[vert].co for vert in verts), Vector()) / len(verts)
    middle = sum((Vector(corner) for corner in obj.bound_box), Vector()) / 8.0
    way = obj.matrix_world.to_3x3() @ (place - middle)
    return list(way.normalized()) if way.length > 0.05 * obj.dimensions.length else None


def _select(mesh: bpy.types.Mesh, kind: str, which: Any) -> None:
    import numpy as np

    for obj in bpy.context.selected_objects:
        if obj.data is not mesh:
            obj.select_set(False)
    settings = _scene().tool_settings
    settings.mesh_select_mode = (kind == "VERT", kind == "EDGE", kind == "FACE")
    for name, items in (("VERT", mesh.vertices), ("EDGE", mesh.edges), ("FACE", mesh.polygons)):
        chosen = np.zeros(len(items), dtype=np.bool_)
        if name == kind:
            chosen[which] = True
        items.foreach_set("select", chosen)
    # What the chosen ones are made of is selected with them.
    if kind != "VERT":
        items = mesh.polygons if kind == "FACE" else mesh.edges
        for i in which[:200_000]:
            for vert in items[int(i)].vertices:
                mesh.vertices[vert].select = True
    if kind == "FACE":
        for i in which[:200_000]:
            for corner in mesh.polygons[int(i)].loop_indices:
                mesh.edges[mesh.loops[corner].edge_index].select = True


@returns("id", "ignored")
def ignore(which: str, *, on: bool = True) -> dict[str, Any]:
    """
    Say that a finding is meant to be so: checkups leave it out from now on. It is kept with the object.

    :param which: The id of a finding.
    :param on: False: tell it again.
    :raises ValueError: For an id that is none, or an object in another file.
    """
    code, _, name = str(which).partition(":")
    owner = bpy.data.objects.get(name) if name else _scene()
    if code not in CHECKS or owner is None:
        raise ValueError(f"{shown(which)} is no finding's id, such as HOLES:Cube")
    if owner.library is not None:
        raise ValueError(f"{name} is in another file; say it there")
    codes = _ignored(owner)
    codes = codes | {code} if on else codes - {code}
    if codes:
        owner[IGNORED] = " ".join(sorted(codes))
    elif IGNORED in owner:
        del owner[IGNORED]
    return {"id": which, "ignored": on}
