# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false

"""
Dressing the hero with the existing generators: hair (``agent.hair.strands``), garments from the
pattern templates (``agent.garment``), details (``agent.garment.details``) and accessories the
agent made, sized from :func:`agent.hero.measure` and the landmarks, every object stamped with
parts (``agent.parts``) and bound to the hero's rig. The agent then polishes each part with the
Phase B loop.

Typical use::

    found = agent.hero.outfit.fit(hero, {
        "hair": {"guides": bpy.data.objects["HairGuides"], "kind": "CLUMP", "width": 0.03},
        "garments": [{"template": "skirt", "flare": 0.4}, {"template": "top"}],
        "details": [{"generator": "belt", "on": "Skirt"}],
        "accessories": [{"object": "Ribbon", "bone": "head"}],
    })
    found["parts"]   # {object name: [its parts]}
"""

from __future__ import annotations

__all__ = ("DETAILS", "TEMPLATES", "fit")

import math
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from typing import Any, cast

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector

from .._numbers import number, shown, whole
from .._outline import outline_off
from .._result import returns
from ..checkpoint import transaction
from ..garment import (
    arrange,
    bind_to_avatar,
    build_pattern,
    drape,
    pants,
    pattern_of,
    skirt,
    top,
    weld_seams,
)
from ..garment.details import belt, bow, buttons, frill, lace, ruffle_on_edge
from ..garment.layers import clear, tuck, untuck
from ..garment.pattern import _garment_part  # pyright: ignore[reportPrivateUsage]  # a garment's part from its name
from ..hair import chains, strands
from ..parts import check_name, has_parts, stamp
from ..parts import mask as _part_mask
from ..parts import names as _part_names
from ..rig.joints import follow
from ..schema import suggest
from ..skin import attach
from .base import (
    _landmarks_of,  # pyright: ignore[reportPrivateUsage]  (the hero modules' one landmark reader)
    _mesh_object,  # pyright: ignore[reportPrivateUsage]  (the hero modules' one mesh-object check)
)
from .fit import (  # the hero's positions and rest pose, as fit reads them
    _at_rest,  # pyright: ignore[reportPrivateUsage]
    _positions,  # pyright: ignore[reportPrivateUsage]
    measure,
)

Floats = npt.NDArray[np.float64]
Template = Callable[..., tuple[list[Any], list[Any]]]

#: The garment templates ``fit`` drapes, and the name each garment gets by default.
TEMPLATES: dict[str, str] = {"skirt": "Skirt", "top": "Top", "pants": "Pants"}
#: The detail generators ``fit`` calls (``agent.garment.details``), each bound to what it is on.
DETAILS = ("belt", "bow", "buttons", "frill", "lace", "ruffle_on_edge")

_SECTIONS = ("hair", "garments", "details", "accessories")
_MAKERS: dict[str, Template] = {"skirt": skirt, "top": top, "pants": pants}
_GENERATORS: dict[str, Callable[..., bpy.types.Object]] = {
    "belt": belt, "bow": bow, "buttons": buttons, "frill": frill, "lace": lace, "ruffle_on_edge": ruffle_on_edge}
#: Parts the garments are draped and bound without, where they reach beyond the torso: the base
#: stands with its hands beside its hips.
_LIMBS = ("arm_L", "arm_R", "hand_L", "hand_R")
#: Per template, its panels' axes: (panel, side in radians from the front, span in radians, axis).
_PANELS: dict[str, tuple[tuple[str, float, float, str], ...]] = {
    "skirt": (("front", 0.0, math.pi, "hips"), ("back", math.pi, math.pi, "hips")),
    "top": (("front", 0.0, math.pi, "torso"), ("back", math.pi, math.pi, "torso")),
    "pants": (("front_r", 0.0, math.pi, "leg_R"), ("back_r", math.pi, math.pi, "leg_R"),
              ("front_l", 0.0, math.pi, "leg_L"), ("back_l", math.pi, math.pi, "leg_L")),
}
#: An edge longer by this many of the cloth's usual edges was pulled through something (3 and more), and not only drawn
#: tight (up to 1.8, at the crotch of very short trousers).
_TANGLED = 2.0
#: A drape with a larger share of its points inside what it lies on was caught there; `clear` presses out a few.
_INSIDE = 0.01
_APART = 0.004  # how far each trouser leg starts from the plane between the legs, in metres
_GAP, _TUCKED = 0.003, 0.002  # the room left under a garment, at rest and when the hero moves, in metres
#: A usual figure's measurements, for which the templates' own neck, armholes, crotch and hem are drawn.
_NECK, _SHOULDERS, _TORSO, _HIPS = 0.092, 0.28, 0.38, 0.85
_NEEDED = ("waist_L", "waist_R", "hip_L", "hip_R", "knee_L", "knee_R", "ankle_L", "ankle_R", "crotch", "neck_front",
           "neck_back", "shoulder_L", "shoulder_R", "elbow_L", "elbow_R", "wrist_L", "wrist_R")


class _Hero:
    """The hero being dressed: its body, rig, landmarks (world space, as evaluated) and front."""

    def __init__(self, body: bpy.types.Object, armature: bpy.types.Object, marks: Mapping[str, int]) -> None:
        self.body: bpy.types.Object = body
        self.armature: bpy.types.Object = armature
        self.co: Floats = _positions(body)
        self.marks: Mapping[str, int] = marks
        matrix = body.matrix_world.to_3x3()
        self.up: Vector = (matrix @ Vector((0.0, 0.0, 1.0))).normalized()
        self.front: Vector = (matrix @ Vector((0.0, -1.0, 0.0))).normalized()

    def at(self, *names: str) -> Vector:
        """The mean of landmarks ``names``."""
        return Vector(np.mean([self.co[self.marks[name]] for name in names], axis=0).tolist())

    def height(self, *names: str) -> float:
        """How high the mean of landmarks ``names`` stands, along the hero's up."""
        return float(self.at(*names).dot(self.up))


def _section(spec: Mapping[str, object], key: str) -> list[Mapping[str, object]]:
    """``spec[key]``: a list of generator calls, each a mapping."""
    given = spec.get(key, [])
    if isinstance(given, (str, bytes)) or not isinstance(given, Sequence):
        raise TypeError(f"spec: {key} must be a list of {key[:-1]} calls, not {shown(given)}")
    calls: list[Mapping[str, object]] = []
    for index, call in enumerate(given):
        if not isinstance(call, Mapping):
            raise TypeError(f"spec: {key}[{index}] must be a mapping of arguments, not {shown(call)}")
        calls.append(cast(Mapping[str, object], call))
    return calls


def _choice(call: Mapping[str, object], key: str, where: str, options: Sequence[str]) -> str:
    value = call.get(key)
    if not isinstance(value, str) or value not in options:
        hint = suggest(value, options) if isinstance(value, str) else ""
        raise ValueError(f"spec: {where} needs {key} one of {', '.join(options)}, not {shown(value)}{hint}")
    return value


def _hair_options(hair: Mapping[str, object], armature: bpy.types.Object) -> None:
    """The chain options ``fit`` reads from ``spec["hair"]`` itself (``strands`` checks the rest)."""
    bones = cast(bpy.types.Armature, armature.data).bones
    bone = hair.get("bone", "head")
    if not isinstance(bone, str) or bone not in bones:
        hint = suggest(bone, [b.name for b in bones]) if isinstance(bone, str) else ""
        raise ValueError(f"spec: hair.bone: {armature.name!r} has no bone {shown(bone)}{hint}")
    _ = whole(hair.get("bones_per_chain", 4), "spec: hair.bones_per_chain", low=1)
    prefix = hair.get("prefix", "hair")
    if not isinstance(prefix, str):
        raise TypeError(f"spec: hair.prefix must be a string, not {shown(prefix)}")
    if not prefix:
        raise ValueError("spec: hair.prefix must not be empty")


def _garment_options(call: Mapping[str, object], where: str) -> None:
    """The options ``fit`` reads from a garment call itself (the template checks the rest)."""
    if "clearance" in call:
        _ = number(call["clearance"], f"spec: {where}.clearance", low=0.0)
    if "edge_length" in call:
        _ = number(call["edge_length"], f"spec: {where}.edge_length", low=0.0, above=True)
    if "length_scale" in call:
        _ = number(call["length_scale"], f"spec: {where}.length_scale", low=0.1, high=3.0)
    over = call.get("over", ())
    if isinstance(over, str) or not isinstance(over, Sequence):
        raise TypeError(f"spec: {where}.over must be a list of mesh objects' names, not {shown(over)}")
    for key in cast(Sequence[object], over):
        found = bpy.data.objects.get(key) if isinstance(key, str) else None
        if found is None or found.type != 'MESH':
            raise ValueError(f"spec: {where}.over: no mesh object {shown(key)}")
    settle = call.get("drape", {})
    if not isinstance(settle, Mapping):
        raise TypeError(f"spec: {where}.drape must be a mapping of agent.garment.drape arguments, not {shown(settle)}")
    for key in cast(Mapping[object, object], settle):
        if not isinstance(key, str):
            raise TypeError(f"spec: {where}.drape's keys must be argument names, not {shown(key)}")
        if key in ("colliders", "layer"):
            raise ValueError(f"spec: {where}.drape: {key} is fit's to set (the garments before this one, and its "
                             "place among them)")


def _validate(spec: object, body: bpy.types.Object, armature: bpy.types.Object) -> dict[str, Any]:
    """The spec checked, every call's shape and every name it refers to, before anything is made."""
    if not isinstance(spec, Mapping):
        raise TypeError(f"spec must be a mapping of hair, garments, details and accessories, not {shown(spec)}")
    given = cast(Mapping[object, object], spec)
    for key in given:
        if key not in _SECTIONS:
            hint = suggest(key, _SECTIONS) if isinstance(key, str) else ""
            raise ValueError(f"spec: no section {shown(key)}{hint}; sections: {', '.join(_SECTIONS)}")
    sections = cast(Mapping[str, object], given)
    hair = sections.get("hair")
    if hair is not None:
        if not isinstance(hair, Mapping):
            raise TypeError(f"spec: hair must be a mapping of agent.hair.strands arguments, not {shown(hair)}")
        if "guides" not in hair:
            raise ValueError("spec: hair needs guides (a hair curves object or point lists, as agent.hair.guides "
                             "takes them)")
        _hair_options(cast(Mapping[str, object], hair), armature)
    garments = _section(sections, "garments")
    names: list[str] = []
    for index, call in enumerate(garments):
        if call.get("template") == "sleeve":
            # The base's elbows bend: a straight tube round its upper arm curls shut beside it.
            raise ValueError(f"spec: garments[{index}]: sleeves are not fitted here: agent.garment.arrange wraps a "
                             "straight tube, which the base's bent arms and shoulder caps keep off the arm")
        template = _choice(call, "template", f"garments[{index}]", tuple(TEMPLATES))
        _garment_options(call, f"garments[{index}]")
        name = _garment_name(call, template)
        if name in names:
            raise ValueError(f"spec: garments[{index}]: two garments named {name!r}; name them apart (name=...)")
        names.append(name)
    details = _section(sections, "details")
    for index, call in enumerate(details):
        generator = _choice(call, "generator", f"details[{index}]", DETAILS)
        on = call.get("on", "body")
        if on != "body" and on not in names:
            raise ValueError(f"spec: details[{index}] is on {shown(on)}: name 'body' or a garment of this outfit "
                             f"({', '.join(names) or 'none'})")
        if generator == "ruffle_on_edge" and on == "body":
            raise ValueError(f"spec: details[{index}]: a ruffle_on_edge goes on a garment's edge; name it (on=...)")
        if generator == "buttons" and call.get("mode", "SEPARATE") != "SEPARATE":
            raise ValueError(f"spec: details[{index}]: buttons are made SEPARATE, to be bound, not "
                             f"{shown(call.get('mode'))}")
        if generator == "belt":
            # fit reads these itself, for the belt's default height.
            _ = number(call.get("width", 0.04), f"spec: details[{index}].width", low=0.0, above=True)
            if "height" in call:
                _ = number(call["height"], f"spec: details[{index}].height")
    accessories = _section(sections, "accessories")
    bones = cast(bpy.types.Armature, armature.data).bones
    taken: list[str] = []
    for index, call in enumerate(accessories):
        name = call.get("object")
        found = bpy.data.objects.get(name) if isinstance(name, str) else None
        if found is None or found.type != 'MESH':
            raise ValueError(f"spec: accessories[{index}] needs object, a mesh object's name, not {shown(name)}")
        if found == body:
            raise ValueError(f"spec: accessories[{index}]: {found.name!r} is the hero's body, not an accessory")
        if found.name in taken:
            raise ValueError(f"spec: accessories[{index}]: {found.name!r} is given twice")
        taken.append(found.name)
        bone = call.get("bone")
        if bone is not None and (not isinstance(bone, str) or bone not in bones):
            hint = suggest(bone, [b.name for b in bones]) if isinstance(bone, str) else ""
            raise ValueError(f"spec: accessories[{index}]: {armature.name!r} has no bone {shown(bone)}{hint}")
        if bone is not None and not bones[bone].use_deform:
            raise ValueError(f"spec: accessories[{index}]: bone {bone!r} does not deform, so nothing weighted to it "
                             "would move")
        if call.get("part") is not None:
            _ = check_name(call.get("part"), f"accessories[{index}].part")
    return {"hair": cast(Mapping[str, object] | None, hair), "garments": garments, "details": details,
            "accessories": accessories}


def _garment_name(call: Mapping[str, object], template: str) -> str:
    name = call.get("name")
    if name is None:
        return TEMPLATES[template]
    if not isinstance(name, str) or not name:
        raise TypeError(f"spec: a garment's name must be a non-empty string, not {shown(name)}")
    return name


def _sizes(template: str, hero: _Hero, measured: Mapping[str, float]) -> dict[str, float]:
    """The template's measurements from the hero's: girths from ``measure``, lengths from the landmarks, and what neither
    tells (how deep an armhole is) as the template has it, in proportion."""
    waist = hero.height("waist_L", "waist_R")
    hip = hero.height("hip_L", "hip_R")
    if template == "skirt":
        return {"waist": measured["waist"], "hip": measured["hip"], "length": waist - hero.height("knee_L", "knee_R"),
                "hip_depth": waist - hip}
    if template == "top":
        length = hero.height("neck_front", "neck_back") - waist
        share = length / _TORSO
        neck = (hero.at("neck_front") - hero.at("neck_back")).length
        return {"chest": measured["chest"], "waist": measured["waist"], "length": length,
                "shoulder": 0.36 * measured["shoulder_width"] / _SHOULDERS,
                "neck": 0.16 / _NECK * min(neck, _NECK) + max(neck - _NECK, 0.0),
                "front_neck_depth": 0.08 * share, "back_neck_depth": 0.02 * share, "armhole_depth": 0.19 * share,
                "shoulder_slope": 0.04 * share}
    ankle = hero.height("ankle_L", "ankle_R")
    share = measured["hip"] / _HIPS
    return {"hem": 0.42 * share, "crotch_front": 0.04 * share, "crotch_back": 0.07 * share,
            "waist": measured["waist"], "hip": measured["hip"], "outseam": waist - ankle,
            "inseam": hero.height("crotch") - ankle, "hip_depth": waist - hip}


def _scaled(sizes: dict[str, float], share: float, hero: _Hero, measured: Mapping[str, float]) -> dict[str, float]:
    """The sizes with the garment's length ``share`` of its own, measured from its top."""
    if "outseam" in sizes:  # pants: the crotch stays where it is, the legs end higher or lower
        cut = (1.0 - share) * sizes["outseam"]
        return {**sizes, "outseam": sizes["outseam"] - cut, "inseam": sizes["inseam"] - cut}
    if "chest" in sizes and share > 1.0:  # a top past the waist, as wide at its hem as the body is there
        drop = (share - 1.0) * sizes["length"]
        depth = hero.height("waist_L", "waist_R") - hero.height("hip_L", "hip_R")
        hem = sizes["waist"] + min(drop / depth, 1.0) * max(0.0, measured["hip"] - sizes["waist"])
        return {**sizes, "length": sizes["length"] * share, "hem": hem, "hem_drop": drop}
    return {**sizes, "length": sizes["length"] * share}


def _axis(kind: str, hero: _Hero) -> tuple[Vector, Vector]:
    """An axis the panels wrap round: (from, to), the panels' tops at ``to``."""
    waist = hero.at("waist_L", "waist_R")
    if kind == "hips":
        return waist - hero.up, waist
    if kind == "torso":
        return waist, hero.at("neck_front", "neck_back")
    side = kind[-1]
    ankle = hero.at(f"ankle_{side}")
    thigh = (hero.at(f"hip_{side}") + hero.at("crotch")) / 2.0
    leg_up = (thigh - ankle).normalized()
    return ankle - leg_up * 0.05, ankle + leg_up * (waist - ankle).dot(leg_up)


def _arrange(obj: bpy.types.Object, template: str, call: Mapping[str, object], hero: _Hero,
             around: bpy.types.Object, under: Sequence[bpy.types.Object]) -> None:
    """Place the panels round the body and what is worn already. Each trouser leg goes round its own side of the body and
    stays on it: round both legs it would start inside the other one, and close through it."""
    clearance = cast(float, call.get("clearance", 0.03))
    panels = _PANELS[template]
    if template == "skirt":
        count = cast(int, call.get("panels", 2))
        names = ["front", "back"] if count == 2 else [f"gore_{k}" for k in range(count)]
        panels = tuple((name, 2.0 * math.pi * k / count, 2.0 * math.pi / count, "hips") for k, name in enumerate(names))
    middle = np.array(hero.at("waist_L", "waist_R"))
    left = np.array((hero.at("hip_L") - hero.at("hip_R")).normalized())
    with ExitStack() as cleanup:
        for panel, side, span, kind in panels:
            start, end = _axis(kind, hero)
            way = {"L": left, "R": -left}.get(kind[-1]) if kind.startswith("leg_") else None
            solid = _solid([around, *under], middle, way)
            cleanup.callback(_remove, solid)
            _ = arrange(obj, panel, around=solid, axis_from=start, axis_to=end, side=side, clearance=clearance,
                        span=span, front=hero.front)
            if way is not None:
                _keep_beside(obj, panel, middle, way)


def _longer(garment: bpy.types.Object) -> float:
    """How much longer than in the pattern the most stretched edge is, in usual edge lengths of the cloth. (As a share of
    its own length the shortest edge stands out, and that one is not what a tangle stretches.)"""
    mesh = cast(bpy.types.Mesh, garment.data)
    flat = np.empty(len(mesh.vertices) * 2)
    cast(bpy.types.Float2Attribute, mesh.attributes["pattern_co"]).data.foreach_get("vector", flat)
    panel = np.empty(len(mesh.vertices), dtype=np.int32)
    cast(bpy.types.IntAttribute, mesh.attributes["panel"]).data.foreach_get("value", panel)
    pairs = np.empty(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", pairs)
    a, b = pairs.reshape(-1, 2)[panel[pairs[::2]] == panel[pairs[1::2]]].T
    co = _positions(garment)
    rest = np.linalg.norm(flat.reshape(-1, 2)[a] - flat.reshape(-1, 2)[b], axis=1)
    return float((np.linalg.norm(co[a] - co[b], axis=1) - rest).max() / np.median(rest))


def _draped(obj: bpy.types.Object, torso: bpy.types.Object, under: Sequence[bpy.types.Object],
            settle: Mapping[str, Any]) -> None:
    """Drape the arranged garment. Seams that close fast can pull a panel through a limb, which leaves it stretched there
    for good, or under the hem of what is worn already: then start again from the arrangement in finer steps, and keep the
    best."""
    mesh = cast(bpy.types.Mesh, obj.data)
    start = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", start)
    substeps, sew = cast(int, settle.get("substeps", 20)), cast(int, settle.get("sew_steps", 120))
    best, least = start, math.inf
    for finer, slower in ((1, 1), (2, 1), (2, 2), (4, 2)):
        mesh.vertices.foreach_set("co", start)
        mesh.update()
        finest: dict[str, Any] = {**settle, "substeps": substeps * finer, "sew_steps": sew * slower}
        told = drape(obj, torso, colliders=under, layer=len(under), **finest)
        if (wrong := max(_longer(obj) / _TANGLED, told["penetrations"] / (_INSIDE * len(mesh.vertices)))) < least:
            least = wrong
            best = np.empty_like(start)
            mesh.vertices.foreach_get("co", best)
        if least <= 1.0:
            break
    mesh.vertices.foreach_set("co", best)
    mesh.update()


def _solid(objects: Sequence[bpy.types.Object], middle: Floats, way: Floats | None) -> bpy.types.Object:
    """The objects as they are shown, as one; with ``way``, only what of them lies that way from ``middle``."""
    points: list[Floats] = []
    faces: list[tuple[int, ...]] = []
    for obj in objects:
        co = _positions(obj)
        first = sum(len(part) for part in points)
        beside = np.ones(len(co), dtype=np.bool_) if way is None else (co - middle) @ way > 0.0
        faces += [tuple(first + v for v in face.vertices) for face in cast(bpy.types.Mesh, obj.data).polygons
                  if beside[list(face.vertices)].all()]
        points.append(co)
    mesh = bpy.data.meshes.new("_agent_outfit_solid")
    mesh.from_pydata(np.concatenate(points).tolist(), [], faces)
    made = bpy.data.objects.new(mesh.name, mesh)
    cast(bpy.types.Scene, bpy.context.scene).collection.objects.link(made)
    bpy.context.view_layer.update()
    return made


def _keep_beside(garment: bpy.types.Object, panel: str, middle: Floats, way: Floats) -> None:
    """Fold back what of ``panel`` reaches over the body's middle, onto the plane between the legs."""
    mesh = cast(bpy.types.Mesh, garment.data)
    panels, _seams = pattern_of(garment)
    ids = np.zeros(len(mesh.vertices), dtype=np.int32)
    cast(bpy.types.IntAttribute, mesh.attributes["panel"]).data.foreach_get("value", ids)
    matrix = np.array(cast(Any, garment.matrix_world), dtype=np.float64)
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    world = co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
    beyond = _APART - (world - middle) @ way
    beyond[(ids != [p.name for p in panels].index(panel)) | (beyond < 0.0)] = 0.0
    world += beyond[:, None] * way
    inverse = np.linalg.inv(matrix)
    mesh.vertices.foreach_set("co", (world @ inverse[:3, :3].T + inverse[:3, 3]).ravel())
    mesh.update()


def _stand_in(hero: _Hero, keep: npt.NDArray[np.bool_], name: str) -> bpy.types.Object:
    """A copy of the body as evaluated with only the vertices ``keep`` marks; its vertex groups are the body's."""
    body = hero.body
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(body.evaluated_get(depsgraph), preserve_all_data_layers=True,
                                           depsgraph=depsgraph)
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.verts[k] for k in np.flatnonzero(~keep).tolist()], context='VERTS')
        bm.to_mesh(mesh)
    finally:
        bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.matrix_world = body.matrix_world
    for group in body.vertex_groups:
        if obj.vertex_groups.get(group.name) is None:
            _ = obj.vertex_groups.new(name=group.name)
    cast(bpy.types.Scene, bpy.context.scene).collection.objects.link(obj)
    return obj


def _beyond(hero: _Hero) -> npt.NDArray[np.bool_]:
    """The arms' and hands' vertices beyond the torso's reach from the waist's axis, past the shoulder caps."""
    body = hero.body
    limbs = np.zeros(len(hero.co), dtype=np.bool_)
    for part in _LIMBS:
        limbs |= _part_mask(body, part, domain="POINT")
    up = np.array(hero.up)
    offset = hero.co - np.array(hero.at("waist_L", "waist_R"))
    across = np.linalg.norm(offset - (offset @ up)[:, None] * up[None, :], axis=1)
    torso = _part_mask(body, "torso", domain="POINT")
    reach = float(across[torso].max()) if torso.any() else 0.0
    beyond = limbs & (across > reach)
    for side in ("L", "R"):
        shoulder = np.array(hero.at(f"shoulder_{side}"))
        # A top hangs from the shoulders: keep the caps, half the upper arm's length round each.
        cap = 0.5 * float((hero.at(f"elbow_{side}") - hero.at(f"shoulder_{side}")).length)
        beyond &= np.linalg.norm(hero.co - shoulder, axis=1) > cap
    return beyond


def _remove(obj: bpy.types.Object) -> None:
    mesh = obj.data
    bpy.data.objects.remove(obj)
    if isinstance(mesh, bpy.types.Mesh) and mesh.users == 0:
        bpy.data.meshes.remove(mesh)


def _stamp_whole(obj: bpy.types.Object, part: str | None) -> None:
    """Every face of ``obj`` in ``part``, or, if it has no parts, in the part its name makes."""
    if part is not None:
        _ = stamp(obj, part)
    elif not has_parts(obj):
        _ = stamp(obj, _garment_part(obj.name))


def _dress(hero: _Hero, torso: bpy.types.Object, calls: Mapping[str, Any],
           measured: Mapping[str, float]) -> list[bpy.types.Object]:
    made: list[bpy.types.Object] = []
    hair = cast(Mapping[str, object] | None, calls["hair"])
    if hair is not None:
        options = dict(hair)
        guides = options.pop("guides")
        parent = cast(str, options.pop("bone", "head"))
        per_chain = cast(int, options.pop("bones_per_chain", 4))
        prefix = cast(str, options.pop("prefix", "hair"))
        options.setdefault("scalp", hero.body)
        made_hair = strands(cast(Any, guides), **cast(dict[str, Any], options))
        _ = chains(made_hair, hero.armature, parent, bones_per_chain=per_chain, prefix=prefix)
        made.append(made_hair)
    garments: dict[str, bpy.types.Object] = {}
    for call in cast(list[Mapping[str, object]], calls["garments"]):
        template = cast(str, call["template"])
        options = {key: value for key, value in call.items()
                   if key not in ("template", "name", "clearance", "edge_length", "drape", "length_scale", "over")}
        share = cast(float, call.get("length_scale", 1.0))
        for key, value in _scaled(_sizes(template, hero, measured), share, hero, measured).items():
            options.setdefault(key, value)
        name = _garment_name(call, template)
        panels, seams = _MAKERS[template](**options)
        obj = build_pattern(panels, seams, edge_length=cast(float, call.get("edge_length", 0.02)), name=name)
        worn = [bpy.data.objects[key] for key in cast(Sequence[str], call.get("over", ()))]
        under = [*worn, *garments.values()]
        _arrange(obj, template, call, hero, torso, under)
        settle = dict(cast(Mapping[str, Any], call.get("drape", {})))
        _draped(obj, torso, under, settle)
        _ = weld_seams(obj)
        _ = clear(obj, [torso, *under], gap=_GAP)
        _ = bind_to_avatar(obj, torso, hero.armature)
        _ = follow(obj, hero.body)
        garments[name] = obj
        made.append(obj)
    for call in cast(list[Mapping[str, object]], calls["details"]):
        made.append(_detail(call, hero, torso, garments))
    for call in cast(list[Mapping[str, object]], calls["accessories"]):
        obj = bpy.data.objects[cast(str, call["object"])]
        bone = cast(str | None, call.get("bone"))
        if bone is None:
            _ = bind_to_avatar(obj, torso, hero.armature)
            _ = follow(obj, hero.body)
        else:
            _rigid(obj, hero.armature, bone)
        _stamp_whole(obj, cast(str | None, call.get("part")))
        made.append(obj)
    return made


def _worn(calls: Mapping[str, Any]) -> list[bpy.types.Object]:
    """The garments worn already that the new ones go over, each once."""
    names = [name for call in cast(list[Mapping[str, object]], calls["garments"])
             for name in cast(Sequence[str], call.get("over", ()))]
    return [bpy.data.objects[name] for name in dict.fromkeys(names)]


def _detail(call: Mapping[str, object], hero: _Hero, torso: bpy.types.Object,
            garments: Mapping[str, bpy.types.Object]) -> bpy.types.Object:
    generator = cast(str, call["generator"])
    on = call.get("on", "body")
    target = torso if on == "body" else garments[cast(str, on)]
    options = cast(dict[str, Any], {key: value for key, value in call.items() if key not in ("generator", "on")})
    if generator == "belt":
        if "height" not in options:
            # The waist, kept within what the belt goes round (a cropped top stops above it).
            width = float(cast(float, options.get("width", 0.04)))
            heights = _positions(target) @ np.array(hero.up)
            low, high = float(heights.min()) + width / 2.0, float(heights.max()) - width / 2.0
            waist = hero.height("waist_L", "waist_R")
            options["height"] = min(max(waist, low), high) if low <= high else (low + high) / 2.0
        options.setdefault("forward", hero.front.to_tuple())
        obj = belt(target, **options)
    elif generator == "buttons":
        options["mode"] = "SEPARATE"
        obj = buttons(target, **options)
    elif generator == "ruffle_on_edge":
        obj = ruffle_on_edge(target, **options)
    else:
        obj = _GENERATORS[generator](**options)
    _ = bind_to_avatar(obj, target, hero.armature)
    _ = follow(obj, hero.body)
    _stamp_whole(obj, None)
    return obj


def _rigid(obj: bpy.types.Object, armature: bpy.types.Object, bone: str) -> None:
    """Every vertex of ``obj`` weighted wholly to ``bone``, and ``armature`` deforming it."""
    deform = {b.name for b in cast(bpy.types.Armature, armature.data).bones}
    for group in [g for g in obj.vertex_groups if g.name in deform]:
        obj.vertex_groups.remove(group)
    group = obj.vertex_groups.new(name=bone)
    group.add(list(range(len(cast(bpy.types.Mesh, obj.data).vertices))), 1.0, 'REPLACE')
    _ = attach(obj, armature)


@returns("objects", "parts", "measurements")
def fit(body: bpy.types.Object, spec: Mapping[str, Any]) -> dict[str, Any]:
    """
    Dress the hero with the existing generators, from the inside out: hair, then garments in
    the order given (each draped over those before it, one layer up), then details, then
    accessories. Every object is stamped with parts and bound to the hero's rig (an Armature
    modifier, parented to the rig). A posed hero is dressed at rest, where :func:`agent.hero.measure`
    measures it, and its pose is put back after: what is made follows the pose through the rig.

    ``spec`` names the calls:

    - ``hair``: ``agent.hair.strands`` arguments, ``guides`` among them (the scalp is the body
      unless given), and ``bone`` (``head``), ``bones_per_chain`` (4) and ``prefix`` (``hair``)
      for ``agent.hair.chains``, which binds a chain of bones along each strand.
    - ``garments``: a list of ``{"template": one of TEMPLATES, ...}``: the template's
      arguments, its measurements defaulting from :func:`agent.hero.measure` and the landmarks
      (a skirt from the waist to the knee, a top from the waist to the base of the neck, pants
      from the waist to the ankle); ``name`` (the template's), ``clearance`` (0.03, for
      ``agent.garment.arrange``), ``edge_length`` (0.02, for ``build_pattern``), ``length_scale``
      (its length as a share of the template's: 0.5 makes pants shorts), ``over`` (names of garments
      worn already, to go over) and ``drape`` (``agent.garment.drape`` arguments). Each is placed round the
      landmarks (sliders move them; the rig stays where it was built), draped, welded and skinned with ``bind_to_avatar``, on the
      body without its arms and hands where they reach beyond the torso (the shoulder caps kept),
      so seams do not close through them, and takes the shapes of the body's skin at the joints it covers
      (``agent.rig.joints.follow``). Where a body or a garment under it comes through, the cloth is pressed outward
      (``agent.garment.clear``); and what clothes cover, the skin and the garments under them, is drawn in as far as it
      would come through when the hero moves (``agent.garment.tuck``; ``agent.garment.untuck(body)`` puts the body back
      once the clothes are gone). Sleeves are refused: ``agent.garment.arrange`` wraps a
      straight tube, which the base's bent arms and shoulder caps keep off the arm.
    - ``details``: a list of ``{"generator": one of DETAILS, "on": "body" or a garment's name,
      ...}``: the generator's arguments; each is bound to what it is on. A belt's height defaults
      to the waist's, kept within what it goes round (a cropped top's), its front to the hero's;
      ``buttons`` go on the garment or body (``target``) as their own object.
    - ``accessories``: a list of ``{"object": a mesh object's name, "bone": a deform bone or None,
      "part": a part or None}``: objects the agent made (each once, not the body), weighted wholly to ``bone``, else
      skinned from the body, and put in ``part`` (else, without parts, the part their name makes).

    :param body: The hero's mesh object (:func:`agent.hero.base_character`), with its rig.
    :param spec: The calls, as above.
    :returns: ``objects`` (the names of what was made or bound, in order), ``parts`` ({name:
        sorted part names}) and ``measurements`` (:func:`agent.hero.measure`'s).
    :raises TypeError: For a body that is not a mesh object or a spec of the wrong shape.
    :raises ValueError: For a body without its rig or landmarks, an unknown section, template,
        generator, garment, object or bone, a sleeve, or two garments of one name; nothing is
        made then.
    :raises agent.checkpoint.RolledBack: When a generator refuses its arguments or a step fails
        (its error the cause); the file is restored as it was.
    """
    hero_obj = _mesh_object(body, "body")
    armature = next((m.object for m in hero_obj.modifiers
                     if isinstance(m, bpy.types.ArmatureModifier) and m.object is not None), None)
    if armature is None:
        raise ValueError(f"body: {hero_obj.name!r} has no Armature modifier with a rig; build the hero with "
                         "agent.hero.base_character")
    marks = _landmarks_of(hero_obj, _NEEDED, "body")
    calls = _validate(spec, hero_obj, armature)
    measured = measure(hero_obj)
    made: list[bpy.types.Object] = []
    with transaction(), ExitStack() as cleanup:
        worn = _worn(calls)
        for obj in (hero_obj, *worn):
            if calls["garments"]:
                _ = untuck(obj)  # what was drawn in for what it wore so far
            _ = outline_off(obj, cleanup)
        _at_rest(hero_obj, cleanup)  # the landmarks where measure sized the garments
        hero = _Hero(hero_obj, armature, marks)
        torso = _stand_in(hero, ~_beyond(hero), "_agent_outfit_torso")
        cleanup.callback(_remove, torso)
        made = _dress(hero, torso, calls, measured)
        if calls["garments"]:
            sewn = [obj for obj in made if "agent_welded" in obj]
            _ = tuck(hero_obj, [*worn, *sewn], gap=_TUCKED)
    return {"objects": [obj.name for obj in made],
            "parts": {obj.name: sorted(set(_part_names(obj).values())) for obj in made},
            "measurements": measured}
