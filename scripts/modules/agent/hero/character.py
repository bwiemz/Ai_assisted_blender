# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The stubs give foreach_get/foreach_set an ndarray of unknown dtype:
# pyright: reportUnknownMemberType=false

"""
The hero base character: the joined base (:func:`agent.hero.base.join_neck`) at a height, with
its landmarks, parts, face shading, rig, skin and pose correctives, and its topology recorded so
the gate can hold every hero shaped from it to the same vertex order.

- :func:`base_character` builds it.
- :func:`topology_hash` fingerprints a mesh's faces; ``gate.check``'s ``hero_topology`` compares it
  with the one ``base_character`` recorded in ``obj["agent_hero"]``.
- :func:`face_loops` counts the concentric edge loops around each eye and the mouth.

``landmarks.json`` holds the landmarks as vertex indices of the joined base, and the topology they
index (made by ``tools/agent/hero/landmarks.py``): the face template's names
(``agent.retopo.templates.LANDMARKS``) and the body's (:data:`BODY_LANDMARKS`).
"""

from __future__ import annotations

__all__ = (
    "BODY_LANDMARKS",
    "CORRECTIVES",
    "FACE_NORMALS_GROUP",
    "LANDMARKS_FILE",
    "STYLES",
    "base_character",
    "face_loops",
    "topology_hash",
)

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Euler, Matrix

from .. import _weights
from .._numbers import number, shown
from .._result import returns
from ..checkpoint import transaction
from ..eyes import build as build_eyes
from ..eyes import layered_texture
from ..face_sdf import bake as _bake_sdf
from ..normals import from_proxy
from ..parts import auto as _auto_parts
from ..parts import faces_of
from ..parts import stamp as _stamp
from ..retopo.templates import LANDMARKS, TEMPLATE_ID
from ..rig.builder import build_rig
from ..rig.markers import markers_from_mesh
from ..rig.rbf import add_pose_driver, make_corrective
from ..skin import (
    _weight_matrix,  # pyright: ignore[reportPrivateUsage]  (skin's own reader of the bound weights)
    bind,
    resolve_pose,
)
from ..toon import setup as _toon_setup
from ..uv import pack as _pack_uvs
from .anime import head as anime_head
from .base import (
    _landmarks_of,  # pyright: ignore[reportPrivateUsage]  (the hero modules' one landmark reader)
    _mesh_object,  # pyright: ignore[reportPrivateUsage]  (the hero modules' one mesh-object check)
    join_neck,
    load,
    topology_hash,
)
from .drawn import lines

Floats = npt.NDArray[np.float64]

#: The heads a hero can have (``base_character``'s ``style``).
STYLES: tuple[str, ...] = ("BASE", "ANIME")
#: The vertex group weighting the face's normals from its ellipsoid (``agent.normals.from_proxy``):
#: the polish loop leaves the normals of a part with weight in it alone (``agent.loop``).
FACE_NORMALS_GROUP = "face_normals"
#: The landmark data: ``{"topology": <hash>, "landmarks": {name: vertex index}}``.
LANDMARKS_FILE = Path(__file__).with_name("landmarks.json")
#: The body's landmarks (vertex indices on the skin; ``_L`` is the character's left, +x).
BODY_LANDMARKS: tuple[str, ...] = (
    "shoulder_L", "shoulder_R", "elbow_L", "elbow_R", "wrist_L", "wrist_R",
    "chest_L", "chest_R", "waist_L", "waist_R", "hip_L", "hip_R", "crotch",
    "knee_L", "knee_R", "ankle_L", "ankle_R", "heel_L", "heel_R",
)
#: The pose-space correctives: (joint, bone without its side, the motion that bends it
#: (``agent.skin.MOTIONS``), the joint's angle in the pose in degrees). Elbows and knees are
#: measured from straight, shoulders and hips from the limb hanging straight down; the base's rest
#: pose already bends them (its elbows by about 38 degrees), so the bone turns by the difference (a
#: knee's flex by negative degrees). Each side gets shape key ``rbf_<joint>_<side>`` and pose driver
#: ``<joint>_<side>``: in the pose, the skin within half the bone's length of the joint slides along
#: the surface toward evenly spaced (weighted by nearness to the joint), evening out the faces the
#: bend crushes.
CORRECTIVES: tuple[tuple[str, str, str, float], ...] = (
    ("shoulder", "upperarm", "abduct", 90.0),
    ("elbow", "lowerarm", "flex", 120.0),
    ("hip", "thigh", "flex", 90.0),
    ("knee", "calf", "flex", -120.0),
)
_HINGES = {"elbow": "upperarm", "knee": "thigh"}  # each hinge joint's upper bone
_RELAX_STEPS, _RELAX_RATE = 60, 0.5  # the correctives' sliding (measured on the base, Task 150)
#: The materials ``agent.toon.setup`` names after the object (``<prefix>_<object name>``).
_TOON_MATERIALS = ("AgentToon", "AgentOutline")
_SDF_SIZE = 512
_FACE_BLEND_RINGS = 3  # the face's normals blend into the head's over this many edge rings
#: The rigid head (:func:`_rigid_head`): the ``head`` bone takes a vertex whole down to this far
#: below the jaw line, then blends back into the skin's weights over this much further, both in
#: chin-to-lower-lip heights. Measured on the base (30-degree head twist and nod): a shorter blend
#: overstretches or crushes the under-jaw, a longer one hands the throat to the head.
_HEAD_UNDER_JAW, _HEAD_BLEND = 0.0, 3.0
_HEAD_CHAIN = ("head", "neck_01", "neck_02")  # the bones a vertex the head may take is weighted to
_HEAD_CHAIN_RAMP = (0.25, 0.75)  # chain weight where the head starts to take a vertex, and takes it whole
_BIND_INFLUENCES = 4  # ``agent.skin.bind``'s bones per vertex, kept
_NECK_RINGS = 2  # the loops between the body's neck and the head's
#: Where the faces that are not of the face lie in its UV map: a corner no part of the face reaches.
_FACE_MAP_CORNER = 0.002
_FACE_SETTINGS = ("jaw", "cheeks", "nose", "eye_width", "eye_height", "eye_spacing")
_EYE_SIZE, _ANIME_IRIS = 1024, 0.95  # an anime eye's picture, and how much of its opening the iris spans
_UV_MAP = "UVMap"  # the body's and the head's own UVs (:func:`_unwrap`)


def _co(mesh: bpy.types.Mesh) -> Floats:
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def _closed_loops(bm: bmesh.types.BMesh) -> list[list[int]]:
    """Every closed edge loop through inner vertices of four edges and four faces, along inner edges:
    each loop's vertices in order, each once."""
    loops: list[list[int]] = []
    used: set[int] = set()
    for first in bm.edges:
        if first.index in used or first.is_boundary:
            continue
        verts, edges = [first.verts[0].index], {first.index}
        edge, vert = first, first.verts[1]
        while True:
            if len(vert.link_edges) != 4 or len(vert.link_faces) != 4:
                break
            faces = set(edge.link_faces)
            ahead = [e for e in vert.link_edges if e != edge and not faces & set(e.link_faces)]
            if len(ahead) != 1 or ahead[0].is_boundary:
                break
            edge = ahead[0]
            if edge.index == first.index:  # back at the first vertex, listed already
                used.update(edges)
                loops.append(verts)
                break
            if edge.index in edges:
                break
            verts.append(vert.index)
            edges.add(edge.index)
            vert = edge.other_vert(vert)
    return loops


def _spread(points: Floats, centre: Floats) -> float:
    """The mean distance of ``points`` from ``centre``."""
    gaps: Floats = np.linalg.norm(points - centre, axis=1)
    return float(gaps.mean())


def _winding(points: Floats, centre: Floats) -> int:
    """How many times the closed 2D polygon ``points`` turns around ``centre``."""
    angles: Floats = np.arctan2(points[:, 1] - centre[1], points[:, 0] - centre[0])
    steps: Floats = np.diff(np.concatenate((angles, angles[:1])))
    return round(float((((steps + np.pi) % (2 * np.pi)) - np.pi).sum()) / (2 * np.pi))


def _poles_inside(bm: bmesh.types.BMesh, loop: list[int], centre: Floats) -> int:
    """The vertices of five or more edges on ``centre``'s side of ``loop`` (not on it)."""
    on = set(loop)
    wall = {e.index for i in loop for e in bm.verts[i].link_edges if e.other_vert(bm.verts[i]).index in on}
    start = min(bm.faces, key=lambda f: float(np.linalg.norm(np.array(f.calc_center_median()[:]) - centre)))
    reached: set[int] = {start.index}
    stack: list[bmesh.types.BMFace] = [start]
    while stack:
        for edge in stack.pop().edges:
            if edge.index in wall:
                continue
            for other in edge.link_faces:
                if other.index not in reached:
                    reached.add(other.index)
                    stack.append(other)
    if 2 * len(reached) > len(bm.faces):  # the loop does not close off the centre
        return 0
    inside = {v.index for f in reached for v in bm.faces[f].verts} - on
    return sum(len(v.link_edges) >= 5 for v in bm.verts if v.index in inside)


@returns("eye_loops", "mouth_loops", "poles_in_face")
def face_loops(obj: bpy.types.Object) -> dict[str, Any]:
    """
    The concentric edge loops around each eye and the mouth of a head with ``agent_landmarks``
    (``eye_inner_*``, ``eye_outer_*``, ``mouth_corner_*`` and ``ear_top_*``): closed loops through
    vertices of four edges, in front of the ears, that turn once around one feature's centre (seen
    from the front, -y) and not around the others.

    :return: ``eye_loops`` (``{"L": n, "R": n}``), ``mouth_loops`` (n), ``poles_in_face``
        (``{"eye_L", "eye_R", "mouth"}``: the vertices of five or more edges inside each feature's
        outermost loop; 0 without one).
    :raises TypeError: For an ``obj`` that is not a mesh object.
    :raises ValueError: For an object in Edit mode, or one lacking those landmarks.
    """
    mesh = cast(bpy.types.Mesh, _mesh_object(obj, "obj").data)
    marks = _landmarks_of(obj, ("eye_inner_L", "eye_outer_L", "eye_inner_R", "eye_outer_R", "mouth_corner_L",
                                "mouth_corner_R", "ear_top_L", "ear_top_R"))
    co = _co(mesh)
    centres = {feature: (co[marks[a]] + co[marks[b]]) / 2 for feature, (a, b) in {
        "eye_L": ("eye_inner_L", "eye_outer_L"), "eye_R": ("eye_inner_R", "eye_outer_R"),
        "mouth": ("mouth_corner_L", "mouth_corner_R")}.items()}
    front = float((co[marks["ear_top_L"], 1] + co[marks["ear_top_R"], 1]) / 2)
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        found: dict[str, list[list[int]]] = {feature: [] for feature in centres}
        for loop in _closed_loops(bm):
            points = co[loop]
            if float(points[:, 1].max()) >= front:
                continue
            turns = {f: abs(_winding(points[:, [0, 2]], c[[0, 2]])) for f, c in centres.items()}
            for feature in centres:
                if turns[feature] == 1 and all(turns[other] == 0 for other in centres if other != feature):
                    found[feature].append(loop)
        poles: dict[str, int] = {}
        for feature, centre in centres.items():
            loops = found[feature]
            outer = max(loops, key=lambda loop: _spread(co[loop], centre), default=None)
            poles[feature] = 0 if outer is None else _poles_inside(bm, outer, centre)
    finally:
        bm.free()
    return {"eye_loops": {"L": len(found["eye_L"]), "R": len(found["eye_R"])}, "mouth_loops": len(found["mouth"]),
            "poles_in_face": poles}


def _read_landmarks() -> tuple[str, dict[str, int]]:
    data = json.loads(LANDMARKS_FILE.read_text())
    return str(data["topology"]), {str(k): int(v) for k, v in dict(data["landmarks"]).items()}


def _joined(name: str, style: str, face: Mapping[str, float]) -> tuple[bpy.types.Object, dict[str, int]]:
    """The body with ``style``'s head on it, both shaded smooth, as one object, and its landmarks."""
    recorded, marks = _read_landmarks()
    body = load("BODY")
    head = load("HEAD") if style == "BASE" else anime_head(name="HeroAnimeHead", **face)
    # The bundled head is shaded flat, the body smooth: shaded smooth before the join, as the
    # seam's custom normals the join sets are read in the faces' smooth fans (smoothing after it
    # would read them again in other fans, and crease the neck).
    for part in (body, head):
        data = cast(bpy.types.Mesh, part.data)
        data.polygons.foreach_set("use_smooth", np.ones(len(data.polygons), dtype=bool))
    own = _landmarks_of(head, LANDMARKS) if style != "BASE" else {}
    size = len(cast(bpy.types.Mesh, head.data).vertices)
    result = join_neck(body, head, name=name, rings=_NECK_RINGS)
    obj = bpy.data.objects[cast(str, result["object"])]
    for part in (body, head):
        data = part.data
        bpy.data.objects.remove(part)
        if isinstance(data, bpy.types.Mesh) and data.users == 0:
            bpy.data.meshes.remove(data)
    if style == "BASE":
        if topology_hash(obj) != recorded:
            raise ValueError(f"{LANDMARKS_FILE.name} indexes another hero base than the bundled data gives: rerun "
                             "tools/agent/hero/landmarks.py")
        return obj, marks
    # The body's vertices come first, then the head's, then the rings between them.
    first = len(cast(bpy.types.Mesh, obj.data).vertices) - _NECK_RINGS * int(cast(int, result["loop_count"])) - size
    return obj, {k: marks[k] for k in BODY_LANDMARKS} | {k: first + v for k, v in own.items()}


@returns("mesh", "armature", "landmarks", "topology", "eyes")
def base_character(*, name: str = "Hero", height: float = 1.65, style: str = "BASE",
                   face: Mapping[str, float] | None = None, eye_color: Sequence[float] | None = None
                   ) -> dict[str, Any]:
    """
    Build the hero base character: :func:`agent.hero.base.load`'s body and a head joined at the
    neck (:func:`agent.hero.base.join_neck`; both inputs removed), its feet at z = 0 and scaled
    to ``height``, shaded smooth (the bundled head is flat), with:

    - ``agent_landmarks``: the face template's landmarks and :data:`BODY_LANDMARKS`, from
      ``landmarks.json``;
    - one UV atlas in map ``UVMap``: the body's and the head's own islands and the neck's bridge
      (unrolled), each at one texel density, packed apart;
    - the UE5 mannequin rig (``agent.rig.build_rig`` on ``agent.rig.markers_from_mesh``), named
      ``<name>_rig``, the mesh skinned to it (``agent.skin.bind``) with the head above its jaw
      line (the plane through the chin and the jaw's angles) taken whole by bone ``head``, the
      under-jaw blending into the neck, and a pose-space corrective per :data:`CORRECTIVES` joint
      and side (``agent.rig.make_corrective``, driven by ``agent.rig.add_pose_driver``);
    - parts from the bones (``head``, ``neck``, ``torso``, ``arm_L``, ``hand_L``, ``leg_L``,
      ``foot_L``, …: ``agent.parts.auto``), and ``face``: the head's faces in front of its ears and
      jaw, from below the chin to the forehead, also vertex group ``face``;
    - the face's shading normals from an ellipsoid fitted to it (``agent.normals.from_proxy``),
      blending into the head's over a few rings (vertex group :data:`FACE_NORMALS_GROUP`), then the toon look
      (``agent.toon.setup``) with a face SDF baked into UV map ``FaceSDF`` (the face projected
      from the front, mirror-symmetric about u = 0.5), its image packed;
    - with ``style="ANIME"``, the eyes (``agent.eyes``, on bone ``head``), the drawn lines of the
      face (:func:`agent.hero.drawn.lines`) and ``agent_template``: ``agent.rig.add_arkit_shapes`` and
      ``add_anime_shapes``, expressions and lip sync work on it;
    - ``obj["agent_hero"] = {"topology": topology_hash(obj)}``, which ``gate.check`` holds T1
      characters to.

    The build keys (``build_*``) are kept, at 0. On any failure the file is restored as it was
    (``agent.checkpoint.transaction``).

    :param name: The mesh object's name, named the Blender way (``Hero.001``) when it or a name made
        from it is taken: its rig ``<name>_rig``, its face SDF image ``<name>_FaceSDF``, its toon
        materials ``AgentToon_<name>`` and ``AgentOutline_<name>``; nothing another character owns
        is taken over.
    :param height: The character's height in metres.
    :param style: One of :data:`STYLES`: ``BASE`` has the bundled stylised head, with closed
        lips and no eyes; ``ANIME`` has an anime one (:func:`agent.hero.anime.head`).
    :param face: For ``ANIME``: the head's shape, any of ``agent.hero.anime.head``'s ``jaw``, ``cheeks``,
        ``nose``, ``eye_width``, ``eye_height`` and ``eye_spacing``.
    :param eye_color: For ``ANIME``: the irises' colour, linear RGB (default a clear blue).
    :return: ``mesh`` and ``armature`` (object names), ``landmarks`` (name -> vertex index),
        ``topology`` (the hash) and ``eyes`` (object names, left first; none for ``BASE``).
    :raises TypeError: For a ``name`` that is not a non-empty string, a ``height`` that is not
        a number, a ``face`` that is not a mapping, or an ``eye_color`` that is not a colour.
    :raises ValueError: For a height that is not above 0, an unknown style, a ``face`` that names
        something else, or a ``face`` or ``eye_color`` with ``BASE``.
    :raises agent.checkpoint.RolledBack: When a step fails (its error is the cause), for one if
        ``landmarks.json`` was made for another base than the bundled data gives.
    """
    if not isinstance(cast(object, name), str) or not name:  # MCP callers send any JSON type
        raise TypeError(f"name must be a non-empty string, not {shown(name)}")
    tall = number(height, "height", low=0.0, above=True)
    if style not in STYLES:
        raise ValueError(f"style must be one of {', '.join(STYLES)}, not {shown(style)}")
    shape = _face_shape(face, style)
    if eye_color is not None and style != "ANIME":
        raise ValueError('eye_color colours an anime head\'s eyes: give style="ANIME" with it')
    iris: dict[str, Any] = {} if eye_color is None else {"color": eye_color}
    painted = None if style != "ANIME" else layered_texture(_EYE_SIZE, **iris)
    with transaction():
        obj, marks = _joined(_free_name(name), style, shape)
        mesh = cast(bpy.types.Mesh, obj.data)
        co = _co(mesh)
        low, high = float(co[:, 2].min()), float(co[:, 2].max())
        mesh.transform(Matrix.Scale(tall / (high - low), 4) @ Matrix.Translation((0.0, 0.0, -low)), shape_keys=True)
        # Every face smooth, the join's bridge too (smooth already: this changes nothing it set).
        mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), dtype=bool))
        _unwrap(obj, faces_of(obj, "neck"))  # join_neck's part "neck" is the bridge, until the bones' parts
        obj["agent_landmarks"] = marks
        armature = build_rig(markers_from_mesh(obj), name=f"{obj.name}_rig")
        _ = bind(obj, armature, max_influences=_BIND_INFLUENCES)
        _rigid_head(obj, armature, marks)
        _correctives(obj, armature)
        _ = _auto_parts(obj, by=["BONE"])
        faces = _face_faces(obj, marks)
        _ = _stamp(obj, "face", faces)
        _face_shading(obj, faces)
        eyes: list[str] = []
        if style == "ANIME":
            obj["agent_template"] = TEMPLATE_ID  # its head takes face shapes as the template's does
            eyes = [eye.name for eye in build_eyes(obj, texture=painted, iris_share=_ANIME_IRIS)]
            _ = lines(obj)
        topology = topology_hash(obj)
        obj["agent_hero"] = {"topology": topology}
    return {"mesh": obj.name, "armature": armature.name, "landmarks": dict(marks), "topology": topology, "eyes": eyes}


def _face_shape(face: object, style: str) -> dict[str, float]:
    """The settings of an anime head, checked by name (``agent.hero.anime.head`` checks the numbers)."""
    if face is None:
        return {}
    if not isinstance(face, Mapping):
        raise TypeError(f"face must be a mapping of names to numbers, not {shown(face)}")
    if style != "ANIME":
        raise ValueError('face shapes an anime head: give style="ANIME" with it')
    given = cast(Mapping[object, object], face)
    unknown = [shown(key) for key in given if key not in _FACE_SETTINGS]
    if unknown:
        raise ValueError(f"face: no settings {', '.join(unknown)}; there are {', '.join(_FACE_SETTINGS)}")
    return {str(key): number(value, f"face[{key!r}]") for key, value in given.items()}


def _taken(stem: str) -> bool:
    """Whether an object ``stem``, or anything :func:`base_character` names after it, exists."""
    data = bpy.data
    return (stem in data.objects or f"{stem}_rig" in data.objects or f"{stem}_FaceSDF" in data.images
            or any(f"{prefix}_{stem}" in data.materials for prefix in _TOON_MATERIALS))


def _free_name(name: str) -> str:
    """``name``, else the first of ``name.001``, ``name.002``, ... that is not :func:`_taken`."""
    stem, count = name, 0
    while _taken(stem):
        count += 1
        stem = f"{name}.{count:03d}"
    return stem


def _unwrap(obj: bpy.types.Object, bridge: npt.NDArray[np.int64]) -> None:
    """
    One atlas for the base in UV map :data:`_UV_MAP`. The body and the head each fill their own
    0-1 square, and the bridge's UVs blend the two (``join_neck``'s placeholders), joining a head
    island to the body's: faces shared texels across the whole base. The bridge, ``bridge``'s faces,
    is unrolled as a cylinder about the vertical through its middle (cut at the back, +y), then
    every island is given one texel density and packed (``agent.uv.pack``).
    """
    mesh = cast(bpy.types.Mesh, obj.data)
    layer = mesh.uv_layers.get(_UV_MAP)
    if layer is None:
        raise ValueError(f"{obj.name!r} has no UV map {_UV_MAP!r}: the bundled base's own UVs")
    totals = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_total", totals)
    corner_verts = np.zeros(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", corner_verts)
    co = _co(mesh)
    face_of = np.repeat(np.arange(len(mesh.polygons)), totals)
    corners = np.flatnonzero(np.isin(face_of, bridge))
    owner = face_of[corners]
    at = co[corner_verts[corners]]
    middle = co[np.unique(corner_verts[corners])].mean(axis=0)
    angle = np.arctan2(at[:, 0] - middle[0], middle[1] - at[:, 1])  # 0 at the front, +-pi at the back
    for face in np.unique(owner).tolist():  # a face across the cut: its corners on one side of it
        mine = owner == face
        if float(angle[mine].max() - angle[mine].min()) > np.pi:
            angle[mine & (angle < 0.0)] += 2.0 * np.pi
    radius = float(np.linalg.norm((at - middle)[:, :2], axis=1).mean())
    uvs = np.zeros(len(mesh.loops) * 2)
    layer.uv.foreach_get("vector", uvs)
    uvs = uvs.reshape(-1, 2)
    uvs[corners] = np.stack((angle * radius, at[:, 2]), axis=1)
    layer.uv.foreach_set("vector", uvs.ravel())
    _ = _pack_uvs([obj], _UV_MAP, keep_density=False)


def _rigid_head(obj: bpy.types.Object, armature: bpy.types.Object, marks: dict[str, int]) -> None:
    """
    Make the head move as one piece with bone ``head``. The skin's weights fall off with distance
    from each bone, and the face sits in front of the neck's bones, below the head bone's start:
    they took a third to a half of the eyes, mouth and chin, so turning the head sheared the
    mouth. Each vertex gets ``share * head + (1 - share) * its weights``: share 1 above the jaw
    line lowered by :data:`_HEAD_UNDER_JAW`, falling to 0 over :data:`_HEAD_BLEND` (both in
    chin-to-lower-lip heights), times a ramp in its weight on :data:`_HEAD_CHAIN` (0 to 1 over
    :data:`_HEAD_CHAIN_RAMP`: the shoulders stay as they were); then its
    :data:`_BIND_INFLUENCES` largest weights are kept, summing to 1.
    """
    mesh = cast(bpy.types.Mesh, obj.data)
    co = _co(mesh)
    chin, left, right = (co[marks[k]] for k in ("chin", "jaw_angle_L", "jaw_angle_R"))
    up = np.cross(left - chin, right - chin)
    up = up / np.linalg.norm(up) * (1.0 if up[2] > 0.0 else -1.0)
    unit = float(co[marks["lip_bottom"], 2] - chin[2])
    share = np.clip(((co - chin) @ up + (_HEAD_UNDER_JAW + _HEAD_BLEND) * unit) / (_HEAD_BLEND * unit), 0.0, 1.0)
    bones = cast(bpy.types.Armature, armature.data).bones
    names = [b.name for b in bones if b.use_deform and b.name in obj.vertex_groups]
    weights = _weight_matrix(obj, names)
    chain = weights[:, [names.index(n) for n in _HEAD_CHAIN]].sum(axis=1)
    low, high = _HEAD_CHAIN_RAMP
    share = share * np.clip((chain - low) / (high - low), 0.0, 1.0)
    taken = np.flatnonzero(share > 0.0)
    head = np.zeros(len(names))
    head[names.index("head")] = 1.0
    new = share[taken, None] * head + (1.0 - share[taken, None]) * weights[taken]
    weakest = np.argsort(new, axis=1)[:, : max(len(names) - _BIND_INFLUENCES, 0)]
    np.put_along_axis(new, weakest, 0.0, axis=1)
    new /= new.sum(axis=1, keepdims=True)
    _weights.assign(obj, [obj.vertex_groups[name] for name in names], new, taken)


def _correctives(obj: bpy.types.Object, armature: bpy.types.Object) -> None:
    """A corrective per :data:`CORRECTIVES` joint and side (its notes), driven by its bone."""
    bones = cast(bpy.types.Armature, armature.data).bones
    world = np.array(obj.matrix_world, dtype=np.float64)
    co = _co(cast(bpy.types.Mesh, obj.data)) @ world[:3, :3].T + world[:3, 3]
    to_world = np.array(armature.matrix_world, dtype=np.float64)
    scale = float(np.cbrt(abs(np.linalg.det(to_world[:3, :3]))))
    for joint, bone, motion, angle in CORRECTIVES:
        for side in ("l", "r"):
            name = f"{bone}_{side}"
            turn_by = float(np.copysign(abs(angle) - _rest_angle(bones, joint, bone, side), angle))
            degrees = resolve_pose(armature, {name: (motion, turn_by)})[name]
            turn = Euler([float(np.radians(d)) for d in degrees], 'XYZ').to_quaternion()
            rotation = (turn.w, turn.x, turn.y, turn.z)
            centre = to_world[:3, :3] @ np.array(bones[name].head_local[:]) + to_world[:3, 3]
            reach = 0.5 * float(bones[name].length) * scale
            weights = np.clip(1.0 - np.linalg.norm(co - centre, axis=1) / reach, 0.0, 1.0)
            shape = make_corrective(obj, armature, {name: rotation}, f"rbf_{joint}_{side}",
                                    _relaxer(cast(bpy.types.Mesh, obj.data), weights))
            _ = add_pose_driver(armature, obj, f"{joint}_{side}", [name], [
                {"name": "rest", "rotations": {}, "shape_key": None},
                {"name": "bent", "rotations": {name: rotation}, "shape_key": shape.name}])


def _scatter(index: npt.NDArray[np.int64], values: Floats, count: int) -> Floats:
    """``values`` (N, 3) summed into ``count`` rows by ``index``."""
    return np.stack([np.bincount(index, weights=values[:, k], minlength=count) for k in range(3)], axis=1)


def _relaxer(mesh: bpy.types.Mesh, weights: Floats) -> Callable[[Floats], Floats]:
    """
    Posed positions -> the same with each vertex slid, by its weight, toward its neighbours' mean
    along the surface (the Laplacian without its part along the vertex normal: the region evens
    out its faces without shrinking), :data:`_RELAX_STEPS` times.
    """
    count = len(mesh.vertices)
    edges = np.zeros(len(mesh.edges) * 2, dtype=np.int64)
    mesh.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)
    mesh.calc_loop_triangles()
    tris = np.zeros(len(mesh.loop_triangles) * 3, dtype=np.int64)
    mesh.loop_triangles.foreach_get("vertices", tris)
    tris = tris.reshape(-1, 3)
    degree = np.maximum(np.bincount(edges.ravel(), minlength=count), 1).astype(np.float64)[:, None]
    ends, starts = np.concatenate((edges[:, 0], edges[:, 1])), np.concatenate((edges[:, 1], edges[:, 0]))
    # Only what the vertices that can move need, their rows numbered from 0; the last row takes the rest.
    moved = np.nonzero(weights)[0]
    row = np.full(count, len(moved))
    row[moved] = np.arange(len(moved))
    used = weights[ends] != 0.0
    ends, starts = row[ends[used]], starts[used]
    tris = tris[(weights[tris] != 0.0).any(axis=1)]
    corners = row[tris.ravel()]
    degree = degree[moved]
    step = _RELAX_RATE * weights[moved, None]

    def relax(posed: Floats) -> Floats:
        co = np.array(posed, dtype=np.float64)
        for _ in range(_RELAX_STEPS):
            pull = _scatter(ends, co[starts], len(moved)) / degree - co[moved]
            area = np.cross(co[tris[:, 1]] - co[tris[:, 0]], co[tris[:, 2]] - co[tris[:, 0]])
            normal = _scatter(corners, np.repeat(area, 3, axis=0), len(moved) + 1)[:-1]
            normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-12)[:, None]
            pull -= (pull * normal).sum(axis=1)[:, None] * normal
            co[moved] += step * pull
        return co

    return relax


def _rest_angle(bones: bpy.types.ArmatureBones, joint: str, bone: str, side: str) -> float:
    """``joint``'s angle at rest in degrees (:data:`CORRECTIVES`' notes), from the bones' directions."""
    lower = bones[f"{bone}_{side}"]
    along = np.array((lower.tail_local - lower.head_local)[:])
    upper = _HINGES.get(joint)
    if upper is None:
        before = np.array((0.0, 0.0, -1.0))
    else:
        parent = bones[f"{upper}_{side}"]
        before = np.array((parent.tail_local - parent.head_local)[:])
    cosine = float(along @ before) / float(np.linalg.norm(along) * np.linalg.norm(before))
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def _face_faces(obj: bpy.types.Object, marks: dict[str, int]) -> list[int]:
    """
    The head's faces in front of its ears and jaw, from below the chin to the forehead: from parts
    ``head`` and ``neck``, as the skin gives the lips and chin to the neck's bones.
    """
    mesh = cast(bpy.types.Mesh, obj.data)
    co = _co(mesh)
    centres = np.zeros(len(mesh.polygons) * 3)
    mesh.polygons.foreach_get("center", centres)
    centres = centres.reshape(-1, 3)
    plane = float(np.mean([co[marks[k], 1] for k in ("ear_top_L", "ear_top_R", "jaw_angle_L", "jaw_angle_R")]))
    chin, mouth = float(co[marks["chin"], 2]), float(co[marks["lip_bottom"], 2])
    top = float(co[marks["forehead"], 2])
    head = np.union1d(faces_of(obj, "head"), faces_of(obj, "neck"))
    keep = (centres[head, 1] < plane) & (centres[head, 2] > chin - 0.5 * (mouth - chin)) & (centres[head, 2] < top)
    return cast(list[int], head[keep].tolist())


def _face_shading(obj: bpy.types.Object, faces: list[int]) -> None:
    """The face's vertex groups, ellipsoid normals, face SDF and toon look (module notes)."""
    mesh = cast(bpy.types.Mesh, obj.data)
    corner_starts = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_start", corner_starts)
    totals = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_total", totals)
    corner_verts = np.zeros(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", corner_verts)
    chosen = np.zeros(len(mesh.polygons), dtype=bool)
    chosen[faces] = True
    face_of_corner = np.repeat(np.arange(len(mesh.polygons)), totals)
    inside = np.zeros(len(mesh.vertices), dtype=bool)
    inside[corner_verts[chosen[face_of_corner]]] = True
    outside = np.zeros(len(mesh.vertices), dtype=bool)
    outside[corner_verts[~chosen[face_of_corner]]] = True
    group = obj.vertex_groups.new(name="face")
    group.add(np.nonzero(inside)[0].tolist(), 1.0, 'REPLACE')
    # The normals' mask: 0 on the face's border, rising to 1 over a few rings inward.
    edges = np.zeros(len(mesh.edges) * 2, dtype=np.int64)
    mesh.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)
    rings = np.where(inside & ~outside, -1, 0)
    rings[~inside] = -2
    for step in range(1, _FACE_BLEND_RINGS + 1):
        reached = np.zeros(len(mesh.vertices), dtype=bool)
        for a, b in ((0, 1), (1, 0)):
            near = rings[edges[:, a]] == step - 1
            reached[edges[near, b]] = True
        rings[reached & (rings == -1)] = step
    weights = np.where(rings == -1, 1.0, np.clip(rings, 0, None) / _FACE_BLEND_RINGS)
    blend = obj.vertex_groups.new(name=FACE_NORMALS_GROUP)
    for weight in np.unique(weights[inside & (weights > 0.0)]):
        blend.add(np.nonzero(inside & (weights == weight))[0].tolist(), float(weight), 'REPLACE')
    _ = from_proxy(obj, "ELLIPSOID", mask_group=blend.name)
    # The SDF's own UV map: the face, and the faces round it (its weights reach into them), seen from the front, x = 0 at
    # u = 0.5. The rest of the body lies in the map's empty corner, so that a picture of the face (the fringe's shadow) is
    # only on the face.
    co = _co(mesh)
    touching = np.zeros(len(mesh.polygons), dtype=bool)
    touching[face_of_corner[inside[corner_verts]]] = True
    near = touching[face_of_corner]
    face_co = co[corner_verts[near]]
    span = max(2.0 * float(np.abs(face_co[:, 0]).max()), float(np.ptp(face_co[:, 2])))
    middle = float(face_co[:, 2].min() + face_co[:, 2].max()) / 2.0
    uv = np.stack((0.5 + co[corner_verts, 0] / span * 0.98, 0.5 + (co[corner_verts, 2] - middle) / span * 0.98), axis=1)
    uv[~near] = _FACE_MAP_CORNER
    layer = mesh.uv_layers.new(name="FaceSDF", do_init=False)
    assert layer is not None
    layer.uv.foreach_set("vector", uv.ravel())
    image = _bake_sdf(obj, uv_map=layer.name, size=_SDF_SIZE, face_group=group.name, image_name=f"{obj.name}_FaceSDF")
    image.pack()
    _ = _toon_setup(obj, sdf=image.name, face_group=group.name, uv_map=layer.name)
