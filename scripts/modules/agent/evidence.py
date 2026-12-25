# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
What can be measured of a part's quality without a critic, in three domains judged apart, so that
a critic naming no flaw is not taken for proof that there is none:

- ``surface``: how uneven the part is (:func:`unevenness`): lumps, unevenly rounded edges and folded
  faces turn its faces away from the smooth sides they lie on;
- ``silhouette``: Gate 1's silhouette checks against the concept;
- ``material``: whether a material is shiny with nothing to vary its shine, as plastic is.

:func:`measure` gives each domain's ``verdict``: ``sound``, ``suspect`` or ``unmeasured`` (with
``why``: no concept, a surface uneven by design...). :func:`verdicts` puts that beside a critic's
answers: a domain is ``verified`` only when both find it sound, and ``inconclusive`` when either
finds something the critic has not named as a flaw. :func:`score` says how well a part does at one
defect, for picking the best of several repairs (``agent.loop``).

The measures say where to look, not what is wrong: a lumpy surface and a melted edge are both
uneven. The limits come from the kit, building and prop generators' own output, whole and with
defects put in (``doc/agent/validation.md``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from ._numbers import shown
from ._result import returns
from .critique import RUBRIC
from .parts import faces_of
from .polish._core import Region
from .polish._sides import Shape
from .polish._sides import unevenness as _uneven
from .toon import (
    _MATERIAL_KEY as _TOON_KEY,  # pyright: ignore[reportPrivateUsage]  (how toon marks its materials)
)

__all__ = ("DOMAINS", "EVEN", "JUDGED", "VERDICTS", "measure", "regions", "score", "unevenness", "verdicts")

Floats = npt.NDArray[np.float64]

#: The domains judged apart, and the critique defects that belong to each.
DOMAINS: dict[str, tuple[str, ...]] = {
    "surface": ("lumpy", "melted_edges", "bad_topology", "melted_subpart", "face_artifact"),
    "silhouette": ("proportion_drift", "silhouette_drift", "inconsistent_back"),
    "material": ("plastic", "flat_material"),
}
#: The kinds of asset whose surfaces are smooth by design, so that unevenness is a fault.
JUDGED: tuple[str, ...] = ("weapon", "prop", "modular", "building")
#: The most uneven (degrees) a sound part of those kinds is.
EVEN = 0.5
#: What :func:`verdicts` says of a domain.
VERDICTS: tuple[str, ...] = ("verified", "measured", "critic_only", "inconclusive", "unchecked")
#: The defects whose repairs :func:`score` compares by unevenness, and by the silhouette.
_UNEVEN = ("lumpy", "melted_edges")
_OUTLINE = ("proportion_drift", "silhouette_drift")
#: A material is plastic-like when it is this smooth (or smoother) and this specular all over.
_SHINY, _SPECULAR = 0.25, 0.3
#: A region to look closer at: its radius over the part's size, and the most there are.
_REGION, _REGIONS = 0.15, 3
#: The steps that move a region onto the middle of the damage round it.
_CENTRED = 6

_MEASURES = ("verdict", "value", "limit", "why")


def _shape(obj: bpy.types.Object, part: str) -> Shape:
    region = Region(obj, part)
    return Shape.of(region.co, region.face_sizes, region.corner_verts, region.corner_edges, region.in_part)


def _mean(shape: Shape, off: Floats) -> float:
    area = float(shape.areas.sum())
    return float((off * shape.areas).sum()) / area if area > 0.0 else 0.0


def unevenness(obj: bpy.types.Object, part: str) -> float:
    """
    How uneven ``part`` of mesh object ``obj`` is: how far, in degrees, its faces are turned from
    the smooth sides they lie on, on average over its area. A sound flat, round or creased part is
    under :data:`EVEN`; sculpted and natural forms are not, and are uneven by design.

    :raises ValueError: For a part ``obj`` does not have.
    """
    shape = _shape(obj, part)
    return _mean(shape, _uneven(shape))


def regions(obj: bpy.types.Object, part: str) -> list[dict[str, Any]]:
    """
    Where ``part`` is most uneven, worst first, at most three places: ``centre`` and ``radius``
    (world space), ``view`` (the ``agent.snapshot`` view that faces it), ``object`` and ``degrees``
    (how uneven it is there). Empty for an even part.
    """
    shape = _shape(obj, part)
    return _regions(obj, shape, _uneven(shape))


def _regions(obj: bpy.types.Object, shape: Shape, off: Floats) -> list[dict[str, Any]]:
    radius = _REGION * shape.size
    left = off * shape.areas
    left[off <= 2.0 * EVEN] = 0.0
    found: list[dict[str, Any]] = []
    world = np.array(obj.matrix_world, dtype=np.float64)
    turn = np.linalg.inv(world[:3, :3]).T if abs(float(np.linalg.det(world[:3, :3]))) > 1e-12 else np.eye(3)
    scale = float(np.cbrt(abs(np.linalg.det(world[:3, :3]))))
    total = float((off * shape.areas).sum())
    while len(found) < _REGIONS and left.sum() > 0.05 * total:
        cells = np.floor(shape.centres / radius).astype(np.int64)
        _cells, of = np.unique(cells, axis=0, return_inverse=True)
        of = of.reshape(-1)
        worst = int(np.bincount(of, left).argmax())
        mine = of == worst
        centre = (shape.centres[mine] * left[mine][:, None]).sum(axis=0) / left[mine].sum()
        for _step in range(_CENTRED):  # onto the middle of the damage about it, wherever the cells cut it
            weight = left * (np.linalg.norm(shape.centres - centre, axis=1) <= 1.5 * radius)
            centre = (shape.centres * weight[:, None]).sum(axis=0) / max(float(weight.sum()), 1e-30)
        near = np.linalg.norm(shape.centres - centre, axis=1) <= radius
        weight = left * near
        if not weight.any():  # the middle of damage that lies all round it
            near = mine
            weight = left * near
        # the side most of it faces: normals round a corner or through a thin wall would cancel out
        facing = shape.normals[int(np.argmax(shape.normals @ (shape.normals * weight[:, None]).sum(axis=0)))]
        out = turn @ facing
        out /= max(float(np.linalg.norm(out)), 1e-30)
        place = world[:3, :3] @ centre + world[:3, 3]
        area = float(shape.areas[near].sum())
        found.append({"object": obj.name, "centre": [float(v) for v in place], "radius": radius * scale,
                      "view": _view(out), "degrees": float((off * shape.areas)[near].sum()) / max(area, 1e-30)})
        left[near] = 0.0
    return found


def _view(out: Floats) -> str:
    """The ``agent.snapshot`` view from the way ``out`` (world space) faces."""
    elevation = round(math.degrees(math.asin(max(-1.0, min(1.0, float(out[2]))))))
    azimuth = round(math.degrees(math.atan2(float(out[0]), 0.0 - float(out[1])))) % 360
    return f"az{azimuth}el{max(-80, min(80, elevation))}"


def _entry(verdict: str, value: float | None, limit: float | None, why: str) -> dict[str, Any]:
    return {"verdict": verdict, "value": value, "limit": limit, "why": why}


def _surface(obj: bpy.types.Object, part: str, kind: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if kind not in JUDGED:
        return _entry("unmeasured", None, None, f"a {kind}'s surfaces are uneven by design"), []
    shape = _shape(obj, part)
    off = _uneven(shape)
    value = _mean(shape, off)
    if value <= EVEN:
        return _entry("sound", value, EVEN, f"its faces lie {value:.2f} degrees off its sides on average"), []
    why = f"its faces lie {value:.2f} degrees off its sides on average (a sound {kind}'s: up to {EVEN:g})"
    return _entry("suspect", value, EVEN, why), _regions(obj, shape, off)


def _outline(gates: Mapping[str, Any] | None) -> dict[str, Any]:
    checks = [] if gates is None else [c for c in cast(Sequence[Mapping[str, Any]], gates["checks"])
                                       if c["name"] == "silhouette" and c["value"] is not None]
    if not checks:
        return _entry("unmeasured", None, None, "no concept to compare its silhouette with")
    value = sum(float(c["value"]) for c in checks) / len(checks)
    failed = [f"{c['view']} {c['region']} {float(c['value']):.2f} (needs {float(c['threshold']):.2f})"
              for c in checks if c["passed"] is False]
    if failed:
        return _entry("suspect", value, None, f"its silhouette misses the concept's: {', '.join(failed)}")
    return _entry("sound", value, None, "its silhouette matches the concept's")


def _slots(obj: bpy.types.Object, part: str) -> list[bpy.types.Material]:
    """The materials that the part's faces show."""
    mesh = cast(bpy.types.Mesh, obj.data)
    index = np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("material_index", index)
    used = np.unique(np.clip(index[faces_of(obj, part)], 0, max(len(obj.material_slots) - 1, 0))).tolist()
    found = [obj.material_slots[slot].material for slot in used if slot < len(obj.material_slots)]
    return [material for material in found if material is not None]


def _material(obj: bpy.types.Object, part: str) -> dict[str, Any]:
    smoothest: tuple[float, str] | None = None
    for material in _slots(obj, part):
        if material.get(_TOON_KEY) is not None or material.node_tree is None:
            continue  # a toon material has no shine of its own to read
        for node in material.node_tree.nodes:
            if node.bl_idname != "ShaderNodeBsdfPrincipled":
                continue
            shine, metal = node.inputs["Roughness"], node.inputs["Metallic"]
            specular = node.inputs["Specular IOR Level"]
            if shine.is_linked:
                roughness = 1.0  # something varies it
            elif not metal.is_linked and float(cast(Any, metal).default_value) >= 0.5:
                roughness = 1.0  # bare metal is smooth by design
            elif not specular.is_linked and float(cast(Any, specular).default_value) < _SPECULAR:
                roughness = 1.0
            else:
                roughness = float(cast(Any, shine).default_value)
            if smoothest is None or roughness < smoothest[0]:
                smoothest = (roughness, material.name)
    if smoothest is None:
        return _entry("unmeasured", None, None, "it has no Principled material to read")
    roughness, name = smoothest
    if roughness <= _SHINY:
        why = f"material {name!r} is as smooth as plastic all over (roughness {roughness:.2f}, and nothing varies it)"
        return _entry("suspect", roughness, _SHINY, why)
    return _entry("sound", roughness, _SHINY, "no material is smooth all over")


@returns("surface", "silhouette", "material", "regions",
         nested={"surface": _MEASURES, "silhouette": _MEASURES, "material": _MEASURES})
def measure(obj: bpy.types.Object, part: str, *, kind: str, gates: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """
    What can be measured of ``part`` of mesh object ``obj``, each domain apart (module notes).

    :param kind: The asset's kind (``agent.gate.KINDS``): only :data:`JUDGED` kinds' surfaces are
        judged.
    :param gates: ``agent.gate.check``'s result for the asset, for its silhouette checks.
    :return: ``surface``, ``silhouette`` and ``material``, each with its ``verdict`` (``sound``,
        ``suspect`` or ``unmeasured``), ``value`` and ``limit`` (None without one) and ``why``; and
        ``regions``, where a suspect surface is worst (:func:`regions`).
    :raises TypeError: For an ``obj`` that is no mesh object.
    :raises ValueError: For a part ``obj`` does not have.
    """
    if not isinstance(cast(object, obj), bpy.types.Object) or not isinstance(obj.data, bpy.types.Mesh):
        raise TypeError(f"obj must be a mesh object, not {shown(obj)}")
    surface, places = _surface(obj, part, kind)
    return {"surface": surface, "silhouette": _outline(gates), "material": _material(obj, part), "regions": places}


@returns("surface", "silhouette", "material",
         nested={domain: ("verdict", "why") for domain in ("surface", "silhouette", "material")})
def verdicts(measured: Mapping[str, Any], answers: Mapping[str, str]) -> dict[str, dict[str, str]]:
    """
    Each domain's verdict once a critic has answered and named no flaw: ``measured`` is
    :func:`measure`'s result, ``answers`` the critic's (rubric question id to ``yes`` or ``no``).

    - ``verified``: the critic found it sound, and so did the measure;
    - ``measured``: it measures sound, and the critic was not asked;
    - ``critic_only``: the critic found it sound, and nothing could be measured;
    - ``inconclusive``: it measures suspect, or an answer is a flawed asset's, though no flaw is named;
    - ``unchecked``: neither says anything.

    :return: ``{domain: {"verdict", "why"}}``.
    """
    found: dict[str, dict[str, str]] = {}
    for domain, defects in DOMAINS.items():
        asked = [q for q in RUBRIC if q.defect in defects and q.id in answers]
        failed = [q.id for q in asked if answers[q.id] != q.passing]
        entry = cast(Mapping[str, Any], measured[domain])
        why = [f"the critic answers {', '.join(failed)} as for a flawed asset"] if failed else []
        if entry["verdict"] == "suspect":
            why.append(str(entry["why"]))
        if why:
            verdict = "inconclusive"
        elif entry["verdict"] == "sound":
            verdict, why = "verified" if asked else "measured", [str(entry["why"])]
        else:
            verdict, why = "critic_only" if asked else "unchecked", [str(entry["why"])]
        found[domain] = {"verdict": verdict, "why": "; ".join(why)}
    return found


def score(obj: bpy.types.Object, part: str, defect: str, gates: Mapping[str, Any] | None) -> float | None:
    """
    How well ``part`` does at ``defect``, higher better, to compare repairs of it: how even its
    surface is for ``lumpy`` and ``melted_edges`` (minus its :func:`unevenness`), how well Gate 1's
    silhouettes match the concept (their mean IoU) for ``proportion_drift`` and
    ``silhouette_drift``. None when it cannot be measured (another defect, or no concept).
    """
    if defect in _UNEVEN:
        return -unevenness(obj, part)
    if defect in _OUTLINE:
        value = _outline(gates)["value"]
        return None if value is None else float(value)
    return None
