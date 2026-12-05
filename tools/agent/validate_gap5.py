# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Run the fifth gap list's character tools (Phase B) over a real character, and its environment
tools (Phase C) over a district and an interior, and record what they report.

Usage::

    blender -b --factory-startup --python-exit-code 1 --python tools/agent/validate_gap5.py -- \\
        [<assets_dir>] <out_dir> [--only head,eyes,shapes,hair,outfit,sweep,toon,style,lods,physics,attack,
        springs,export,district,interior,city_look] [--blend]

``assets_dir`` holds ``SK_Lyra.fbx`` (ResonantHorizon's Lyra: one Meshy-made mesh of 34k
triangles, skinned, with ARKit shape keys), its ``SK_Lyra.fbm`` textures and her concept art,
``concept_lyra_front.png``; it is read, never written: give a scratch copy. The steps, each
recorded with its status, seconds and numbers (or its error):

- ``head``: ``retopo.guess_landmarks`` on her head (recorded: how far each guess is from the
  landmark read off a textured front map of her face, ``face_map.png``, which this step also
  writes), then ``retopo.anime_head`` fitted to the read landmarks, as an AI corrects a guess
  before fitting;
- ``eyes``: anime eyes in the fitted head's eye holes, highlight cards and gaze;
- ``shapes``: the 16 anime face shapes and a blush overlay on the fitted head;
- ``hair``: ribbon strands over the fitted head with angel-ring UVs and texture, tip alpha and
  their shadow baked onto the head; and angel-ring UVs on Lyra's own back hair;
- ``outfit``: on her torso: a belt at her waist, a knife-pleated skirt sized from her waist and
  hip girths with a ruffle on its hem and lace below it, a bow at her collar and buttons down
  her front;
- ``sweep``: everything toon-shaded under a light moving round the front (``toon.light_sweep``),
  for the head and for the body, and a QA sheet (eyeHappy with mouthCat, eyeWide and the blush
  on the head; the outfit front and back, its lace cut by its own texture).

Phase D's steps take Lyra herself (her own mesh and rig, not the fitted head) to the engine:

- ``toon``: ``toon.setup`` on her body (her atlas as the base colour) and its UE5 contract;
- ``style``: a guide whose palette is ``style.palette_from_images`` of her concept art, its grey
  backdrop and floor shadow masked out first (recorded: the share masked), and ``style.check``
  of her toon look against it (as a ``hero``: under 100k triangles, 6 to 8 heads tall);
- ``lods``: ``export.make_lods`` at 1, 0.5 and 0.25 with her shape keys (recorded: each level's
  triangles and keys, and how far jawOpen moves its points on each);
- ``physics``: ``rig.ragdoll`` on her skin and ``rig.joint_limits``;
- ``attack``: ``combat.attack`` SLASH_H with her right weapon bone, a sound event marked on it;
- ``springs``: her own hair, scarf and coat-tail chains (``hair_f_*``, ``hair_s_*``,
  ``hair_b_*``, ``scarf_*``, ``coat_*``) made springs, colliders fitted to the rest of her
  (``rig.fit_capsules``), and the springs simulated through the slash (recorded: the deepest a
  joint got into a collider);
- ``export``: ``export.export_asset`` to UE5 with the LODs, the slash and its events, the toon
  set, the ragdoll and the springs, ``export.verify``, and the file saved (her rig at rest, as
  Unreal shows her) beside the manifest as ``lyra.blend``; ``validate_gap5_ue.py --only lyra
  --lyra <out_dir>/ue`` takes it through Unreal (``roundtrip.run``).

Phase C's steps need no assets:

- ``district``: a 600 x 400 m GRID district on hills (``terrain.generate``) levelled for its
  roads (``city.conform_terrain``): the ground, the roads with sidewalks and markings, lots in
  every block with a VICTORIAN building on each (``city.populate``), street lamps
  (``city.furniture``), decals on the buildings of the middle block and puddles on the roads
  (``decals.scatter``); recorded with times, triangles, and how it sits (lots off the
  sidewalks, buildings on the ground, lamps on the pavement);
- ``interior``: a 12 x 9 m floor plan of four rooms (``building.floor_plan``), a table in each
  room, shelves, crates and barrels along its walls and in its corners and cups on the tables
  (``dressing.candidates`` and ``place``), a dirt mask (``dressing.blend_mask``, on the plan
  subdivided so its floors have vertices to hold it) and decals;
- ``city_look``: a TOON sheet of both (``city.png``).

Everything goes to ``out_dir``: ``results.json`` (each step's record), the sheets, the
textures, and with ``--blend`` the scene as ``gap5.blend``. A failed step is recorded and the
next one runs (a step that needs an earlier one's result is skipped); the exit code is 0 when
no step failed.

The worktree's ``scripts/modules`` is put first on ``sys.path``, so the package validated is the
one beside this script, not the installed copy.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import sys
import time
import traceback
from collections.abc import Generator, Mapping, Sequence
from pathlib import Path
from typing import Any, cast


def _use_worktree_modules() -> None:
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "scripts" / "modules"))
    for name in [m for m in sys.modules if m == "agent" or m.startswith("agent.")]:
        del sys.modules[name]


_use_worktree_modules()

# The imports below must follow the path change above, which picks the package to validate.
import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent import (
    building,
    city,
    decals,
    dressing,
    export,
    expressions,
    eyes,
    hair,
    health,
    image,
    retopo,
    rig,
    snapshot,
    style,
    terrain,
    toon,
)
from agent.garment import details
from agent.motion import combat
from agent.rig import add_anime_shapes
from agent.texture._png import write_png
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

#: The steps ``main`` runs, in order: Phase B's and Phase D's on Lyra, then Phase C's.
STEPS = ("head", "eyes", "shapes", "hair", "outfit", "sweep", "toon", "style", "lods", "physics", "attack", "springs",
         "export", "district", "interior", "city_look")
#: The steps that need Lyra (``assets_dir``).
CHARACTER_STEPS = STEPS[:13]

# Lyra's material slots by what they hold. Meshy's names do not say it: "Face" holds the bangs
# and the upper face, "Outfit" the lower face, the jacket and the arms, and "Eyes" two cards on
# her forehead under the bangs (her eyes are painted on the face). All share one texture atlas.
_EYE_CARDS = "MI_Lyra_Meshy_Eyes"
_MOUTH = "MI_AnimeMouth_Interior"
_BACK_HAIR = "MI_Lyra_Meshy_Hair"
#: The head's half-width: her twin tails and side locks hang further out.
_SKULL = 0.11
#: The torso's half-width at the waist and hips: her hanging arms are further out.
_TORSO = 0.19
#: Landmarks read off ``face_map.png`` (x, z in metres; 0.5 mm a pixel): her painted eyes'
#: corners and lids, nose, mouth corners, lips and chin. The crown is her head's highest point
#: on the mid-line.
_READ_LANDMARKS: dict[str, tuple[float, float]] = {
    "eye_inner_R": (-0.015, 1.4575), "eye_outer_R": (-0.059, 1.461), "eye_top_R": (-0.0375, 1.470),
    "eye_bottom_R": (-0.0375, 1.446), "eye_inner_L": (0.018, 1.4575), "eye_outer_L": (0.065, 1.461),
    "eye_top_L": (0.0425, 1.470), "eye_bottom_L": (0.0425, 1.446), "nose_tip": (0.0025, 1.425),
    "mouth_corner_R": (-0.0175, 1.4075), "mouth_corner_L": (0.0225, 1.4075), "lip_top": (0.002, 1.4055),
    "lip_bottom": (0.002, 1.3995), "chin": (0.002, 1.3775),
}
#: The front map's window: x from -0.1 to 0.1, z from 1.33 to 1.63, 0.5 mm a pixel.
_MAP = (-0.1, 0.1, 1.33, 1.63, 0.0005)
#: Her concept art (ResonantHorizon's ``SourceArt/Concepts``), beside her FBX.
_CONCEPT = "concept_lyra_front.png"
#: Her texture atlas, every material's base colour.
_ATLAS = Path("SK_Lyra.fbm") / "T_Lyra_Meshy_D.png"
#: The concept's backdrop and floor shadow: grey (channels within this of each other) and light
#: (the brightest channel over this).
_BACKDROP = (0.08, 0.55)
#: Her spring chains: each bone-name prefix and its bones (``<prefix>_01`` ... root first): front,
#: side and back hair, the scarf, and the coat's tails.
_CHAINS = {"hair_f_l": 4, "hair_f_c": 4, "hair_f_r": 4, "hair_s_l": 4, "hair_s_r": 4, "hair_b_l": 5,
           "hair_b_c": 5, "hair_b_r": 5, "scarf": 4, "coat_fl": 4, "coat_fr": 4, "coat_bl": 4, "coat_bc": 4,
           "coat_br": 4}


class Skipped(Exception):
    """Raised in a step that cannot run: recorded as skipped, with the reason."""


class Recorder:
    """Each step's status, seconds and numbers (or error), written as JSON."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir: Path = out_dir
        self.steps: dict[str, dict[str, Any]] = {}

    @contextlib.contextmanager
    def step(self, name: str) -> Generator[dict[str, Any]]:
        entry: dict[str, Any] = {}
        start = time.perf_counter()
        try:
            yield entry
            entry["status"] = "ok"
        except Skipped as reason:
            entry["status"] = "skipped"
            entry["reason"] = str(reason)
        except Exception as error:  # noqa: BLE001 (a failed step is the finding: record it and go on)
            entry["status"] = "failed"
            entry["error"] = f"{type(error).__name__}: {error}"
            entry["traceback"] = traceback.format_exc(limit=8)
        entry["seconds"] = round(time.perf_counter() - start, 3)
        self.steps[name] = entry
        note = f" {entry['error']}" if "error" in entry else f" {entry['reason']}" if "reason" in entry else ""
        print(f"[validate] {name}: {entry['status']} ({entry['seconds']} s){note}", flush=True)

    def write(self, header: Mapping[str, Any], name: str = "results.json") -> Path:
        path = self.out_dir / name
        _ = path.write_text(json.dumps({**header, "steps": self.steps}, indent=1, default=str))
        return path


def _mesh(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


def _world(obj: bpy.types.Object) -> np.ndarray:
    mesh = _mesh(obj)
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    m = np.array(obj.matrix_world)
    return co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]


def _health(obj: bpy.types.Object) -> dict[str, Any]:
    found = health.report(obj)
    return {"faces": found["faces"], "quads": found["quads"], "non_manifold_edges": found["non_manifold_edges"],
            "degenerate_faces": found["degenerate_faces"],
            "self_intersection_pairs": found["self_intersections"]["pairs"]}


def _need(state: Mapping[str, Any], *names: str) -> None:
    missing = [n for n in names if n not in state]
    if missing:
        raise Skipped(f"an earlier step did not make {', '.join(missing)}")


def _slot(obj: bpy.types.Object, material: str) -> int:
    for index, slot in enumerate(obj.material_slots):
        if slot.material is not None and slot.material.name == material:
            return index
    raise RuntimeError(f"{obj.name!r} has no material {material!r}")


def _slot_points(obj: bpy.types.Object, material: str) -> np.ndarray:
    """World positions of the vertices of ``obj``'s faces in ``material``'s slot."""
    mesh = _mesh(obj)
    index = _slot(obj, material)
    faces = len(mesh.polygons)
    materials, starts, totals = (np.zeros(faces, dtype=np.int32) for _ in range(3))
    mesh.polygons.foreach_get("material_index", materials)
    mesh.polygons.foreach_get("loop_start", starts)
    mesh.polygons.foreach_get("loop_total", totals)
    corners = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corners)
    order = np.argsort(starts)  # each face's corners are a run of loops; in loop order the runs tile them
    mine = np.repeat(materials[order] == index, totals[order])
    return _world(obj)[np.unique(corners[mine])]


def _part(body: bpy.types.Object, name: str, *, without: Sequence[str] = (), low: float = -math.inf,
          high: float = math.inf, half_width: float = math.inf) -> bpy.types.Object:
    """
    A world-space copy of ``body``'s evaluated faces (posed as it stands) whose centres lie between
    ``low`` and ``high`` and within ``half_width`` of x = 0, leaving out the faces in ``without``'s
    material slots: a new object in the scene with no materials, modifiers or shape keys.
    """
    left_out = {_slot(body, material) for material in without}
    mesh = bpy.data.meshes.new_from_object(body.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    mesh.transform(body.matrix_world)
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        gone = []
        for face in bm.faces:
            centre = face.calc_center_median()
            if face.material_index in left_out or not low <= centre.z <= high or abs(centre.x) > half_width:
                gone.append(face)
        bmesh.ops.delete(bm, geom=gone, context='FACES')
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
        for face in bm.faces:
            face.material_index = 0
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.materials.clear()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _import(assets: Path) -> dict[str, Any]:
    """Lyra from the scratch copy: her mesh (the largest), her armature and her bounds."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    result = bpy.ops.import_scene.fbx(filepath=str(assets / "SK_Lyra.fbx"))
    if 'FINISHED' not in result:
        raise RuntimeError("the FBX import failed")
    meshes = [o for o in bpy.data.objects if o.type == 'MESH']
    armatures = [o for o in bpy.data.objects if o.type == 'ARMATURE']
    if not meshes:
        raise RuntimeError("SK_Lyra.fbx holds no mesh")
    body = max(meshes, key=lambda o: len(_mesh(o).vertices))
    co = _world(body)
    keys = _mesh(body).shape_keys
    return {"body": body, "armature": armatures[0] if armatures else None, "low": co.min(axis=0),
            "high": co.max(axis=0), "meshes": len(meshes), "keys": len(keys.key_blocks) if keys else 0}


def _read_landmarks(target: bpy.types.Object) -> dict[str, Vector]:
    """``_READ_LANDMARKS`` on ``target``: each where a ray from the front at its x and z meets it."""
    tree = BVHTree.FromObject(target, bpy.context.evaluated_depsgraph_get())
    marks: dict[str, Vector] = {}
    for name, (x, z) in _READ_LANDMARKS.items():
        hit = tree.ray_cast(Vector((x, -1.0, z)), Vector((0.0, 1.0, 0.0)))[0]
        if hit is None:
            raise RuntimeError(f"no surface in front of {name} at x = {x}, z = {z}")
        marks[name] = hit
    co = _world(target)
    line = co[np.abs(co[:, 0] - 0.002) < 0.006]
    marks["crown"] = Vector(line[int(np.argmax(line[:, 2]))].tolist())
    return marks


def _front_map(body: bpy.types.Object, without: Sequence[str], filepath: Path) -> None:
    """
    Lyra's face as seen from the front through ``_MAP``'s window, in her base colour texture, with
    a centimetre grid (brighter every 5 cm, red at x = 0): where ``_READ_LANDMARKS`` were read.
    """
    left_out = {_slot(body, material) for material in without}
    mesh = bpy.data.meshes.new_from_object(body.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.transform(body.matrix_world)
        x0, x1, z0, z1, step = _MAP
        gone: list[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace] = [
            f for f in bm.faces if f.material_index in left_out or f.calc_center_median().z < z0 - 0.01]
        bmesh.ops.delete(bm, geom=gone, context='FACES')
        _ = bmesh.ops.triangulate(bm, faces=list(bm.faces))
        bm.faces.ensure_lookup_table()
        layer = bm.loops.layers.uv.active
        assert layer is not None
        material = body.material_slots[0].material
        texture = next(n.image for n in material.node_tree.nodes if isinstance(n, bpy.types.ShaderNodeTexImage)
                       and n.image is not None) if material and material.node_tree else None
        assert texture is not None
        size = np.zeros(2, dtype=np.int32)
        texture.size.foreach_get(size)
        width, height = int(size[0]), int(size[1])
        pixels = np.zeros(width * height * 4, dtype=np.float32)
        texture.pixels.foreach_get(pixels)
        pixels = pixels.reshape(height, width, 4)
        tree = BVHTree.FromBMesh(bm)
        xs, zs = np.arange(x0, x1, step), np.arange(z1, z0, -step)
        image = np.zeros((len(zs), len(xs), 3), dtype=np.float32)
        for row, z in enumerate(zs):
            for column, x in enumerate(xs):
                hit, _normal, index, _distance = tree.ray_cast(Vector((x, -1.0, z)), Vector((0.0, 1.0, 0.0)))
                if hit is None or index is None:
                    continue
                corners = bm.faces[index].loops
                a, b, c = (corner.vert.co for corner in corners)
                weights = np.linalg.lstsq(np.array([b - a, c - a]).T, np.array(hit - a), rcond=None)[0]
                u, v = (sum((w * np.array(corner[layer].uv) for w, corner in
                             zip((1.0 - weights.sum(), *weights), corners, strict=True)), np.zeros(2)))
                image[row, column] = pixels[int((v % 1.0) * (height - 1)), int((u % 1.0) * (width - 1)), :3]
        for cm in range(round((x1 - x0) / 0.01) + 1):
            column = round(cm * 0.01 / step)
            if column < image.shape[1]:
                image[:, column] = (1.0, 0.2, 0.2) if abs(x0 + 0.01 * cm) < 1e-9 else (
                    (0.2, 0.6, 1.0) if cm % 5 == 0 else (0.3, 0.45, 0.7))
        for cm in range(round((z1 - z0) / 0.01) + 1):
            row = round(cm * 0.01 / step)
            if row < image.shape[0]:
                image[row, :] = (0.2, 1.0, 0.4) if cm % 5 == 0 else (0.3, 0.7, 0.4)
        _ = write_png(filepath, np.ascontiguousarray(image[::-1]))
    finally:
        bm.free()
        bpy.data.meshes.remove(mesh)


def _guides_over(head: bpy.types.Object, count: int = 36) -> list[list[tuple[float, float, float]]]:
    """
    Guides over a head's skull, as ``validate_gap4.py`` lays them on the bare template, each
    point cast onto the head from its centre: bangs to the brow at the front, below the ears at
    the sides, on down the back.
    """
    co = _world(head)
    low, high = co.min(axis=0), co.max(axis=0)
    centre = Vector((float(0.5 * (low[0] + high[0])), float(0.5 * (low[1] + high[1])),
                     float(low[2] + 0.55 * (high[2] - low[2]))))
    tree = BVHTree.FromObject(head, bpy.context.evaluated_depsgraph_get())
    guides: list[list[tuple[float, float, float]]] = []
    for k in range(count):
        azimuth = -math.pi / 2 + 2 * math.pi * (k + 0.5) / count
        front = abs(math.remainder(azimuth + math.pi / 2, 2 * math.pi)) < math.radians(40)
        back = abs(math.remainder(azimuth - math.pi / 2, 2 * math.pi)) < math.radians(60)
        top, end = math.radians(75), math.radians(18 if front else -35)
        points: list[Vector] = []
        for t in np.linspace(0.0, 1.0, 9):
            angle = top + (end - top) * float(t)
            direction = Vector((math.cos(angle) * math.cos(azimuth), math.cos(angle) * math.sin(azimuth),
                                math.sin(angle)))
            hit = tree.ray_cast(centre + direction, -direction)[0]
            if hit is None:
                break
            points.append(hit + direction * (0.004 + 0.012 * float(t)))
        if len(points) < 2:
            continue
        if back:
            points += [points[-1] + Vector((0.0, 0.01 * j, -0.035 * j)) for j in (1, 2, 3)]
        guides.append([(p.x, p.y, p.z) for p in points])
    return guides


def _girth(obj: bpy.types.Object, z: float) -> float:
    """The perimeter of the convex hull of ``obj``'s vertices within 1 cm of height ``z``, seen from above."""
    co = _world(obj)
    points = sorted({(round(float(x), 6), round(float(y), 6)) for x, y in co[np.abs(co[:, 2] - z) < 0.01][:, :2]})
    if len(points) < 3:
        raise RuntimeError(f"{obj.name!r} has no section at z = {z:g}")

    def chain(sequence: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
        kept: list[tuple[float, float]] = []
        for p in sequence:
            while len(kept) >= 2 and ((kept[-1][0] - kept[-2][0]) * (p[1] - kept[-2][1])
                                      - (kept[-1][1] - kept[-2][1]) * (p[0] - kept[-2][0])) <= 0.0:
                _ = kept.pop()
            kept.append(p)
        return kept[:-1]

    hull = np.array(chain(points) + chain(points[::-1]))
    return float(np.linalg.norm(np.roll(hull, -1, axis=0) - hull, axis=1).sum())


def _front_line(torso: bpy.types.Object, heights: Sequence[float]) -> list[tuple[float, float, float]]:
    """At each height, the torso's most forward point within 2 cm of its mid-line."""
    co = _world(torso)
    middle = float(np.median(co[:, 0]))
    points: list[tuple[float, float, float]] = []
    for z in heights:
        near = co[(np.abs(co[:, 2] - z) < 0.012) & (np.abs(co[:, 0] - middle) < 0.02)]
        if len(near):
            best = near[int(np.argmin(near[:, 1]))]
            points.append((float(best[0]), float(best[1]), float(z)))
    return points


def run(rec: Recorder, assets: Path, out: Path, only: set[str]) -> dict[str, Any]:
    state: dict[str, Any] = {}
    with rec.step("import") as entry:
        found = _import(assets)
        state.update(found)
        state["height"] = float(found["high"][2] - found["low"][2])
        entry.update(meshes=found["meshes"], body=found["body"].name, body_vertices=len(_mesh(found["body"]).vertices),
                     shape_keys=found["keys"], height_m=round(state["height"], 3),
                     armature=found["armature"].name if found["armature"] else None)

    if "head" in only:
        with rec.step("head") as entry:
            _need(state, "body")
            body = state["body"]
            mouth_low = float(_slot_points(body, _MOUTH)[:, 2].min())
            target = _part(body, "LyraHeadTarget", without=(_EYE_CARDS, _MOUTH), low=mouth_low - 0.035,
                           half_width=_SKULL)
            guessed = retopo.guess_landmarks(target)
            confidence = {k: round(float(v), 2) for k, v in dict(target["agent_landmark_confidence"]).items()}
            _front_map(body, (_MOUTH,), out / "face_map.png")
            measured = _read_landmarks(target)
            off = {k: round((guessed[k] - v).length, 4) for k, v in measured.items()}
            template = retopo.anime_head(name="AnimeHead", subdivisions=1)
            fitted = retopo.fit_template(template, target, measured)
            template.hide_set(True)
            target.hide_set(True)
            tree = BVHTree.FromObject(target, bpy.context.evaluated_depsgraph_get())
            co = _world(fitted)
            gaps = np.array([(tree.find_nearest(Vector(p))[3] or 0.0) for p in co])
            fit_marks = {k: Vector(co[int(i)].tolist()) for k, i in dict(fitted["agent_landmarks"]).items()}
            state.update(head=fitted, head_target=target)
            entry.update(target_vertices=len(_mesh(target).vertices),
                         guess_confidence_under_half=sorted(k for k, v in confidence.items() if v < 0.5),
                         guess_off_m=off, guess_off_median_m=round(float(np.median(list(off.values()))), 4),
                         measured={k: [round(x, 4) for x in v] for k, v in measured.items()},
                         fitted_landmark_off_m={k: round((fit_marks[k] - v).length, 4)
                                                for k, v in measured.items() if k in fit_marks},
                         fitted_vertices=len(co), fit_gap_median_m=round(float(np.median(gaps)), 5),
                         fit_gap_p99_m=round(float(np.percentile(gaps, 99)), 5), fitted=_health(fitted))
            sheet = snapshot.sheet([
                {"objects": [target], "view": "front", "mode": "CLAY", "label": "target (her head)"},
                {"objects": [fitted], "view": "front", "mode": "CLAY", "label": "fitted template"},
                {"objects": [fitted], "view": "three_quarter", "mode": "CLAY", "label": "fitted, 3/4"},
                {"objects": [fitted], "view": "right", "mode": "CLAY", "label": "fitted, side"},
            ], columns=4, size=384, title="Head: anime_head fitted to Lyra", filepath=str(out / "head_fit.png"))
            entry["sheet"] = sheet["filepath"]

    if "eyes" in only:
        with rec.step("eyes") as entry:
            _need(state, "head")
            made = eyes.build(state["head"])
            cards = [eyes.highlights(eye) for eye in made]
            for eye in made:
                eyes.look(eye, 0.3, 0.1)
            state["eyes"] = [*made, *cards]
            entry.update(eyes=[e.name for e in made], eye_vertices=[len(_mesh(e).vertices) for e in made],
                         highlight_cards=[c.name for c in cards], eye_health={e.name: _health(e) for e in made})

    if "shapes" in only:
        with rec.step("shapes") as entry:
            _need(state, "head")
            head = state["head"]
            added = add_anime_shapes(head)
            keys = _mesh(head).shape_keys
            assert keys is not None
            basis = np.zeros(len(keys.reference_key.data) * 3)
            keys.reference_key.data.foreach_get("co", basis)
            moves: dict[str, float] = {}
            for name in added:
                shaped = np.zeros_like(basis)
                keys.key_blocks[name].data.foreach_get("co", shaped)
                moves[name] = round(float(np.linalg.norm((shaped - basis).reshape(-1, 3), axis=1).max()), 4)
            blush = expressions.overlay(head, "BLUSH")
            state["shapes"] = added
            state["blush"] = blush
            entry.update(shapes=len(added), largest_move_m=moves, overlay=blush,
                         keys_total=len(keys.key_blocks))

    if "hair" in only:
        with rec.step("hair") as entry:
            _need(state, "head")
            head = state["head"]
            guides = _guides_over(head)
            strands = hair.strands(guides, kind="RIBBON", width=0.024, scalp=head, name="LyraStrands")
            ring = hair.highlight_uvs(strands, head)
            _ = hair.highlight_texture(256, filepath=str(out / "hair_highlight.png"))
            ring_image = bpy.data.images.load(str(out / "hair_highlight.png"), check_existing=True)
            alpha = hair.tip_alpha(strands)
            shadow = hair.shadow_mask(head, strands, size=1024, filepath=str(out / "hair_shadow.png"))
            checked = hair.check(strands, head)
            own = _part(state["body"], "LyraBackHair", without=[m.name for m in (s.material for s in
                        state["body"].material_slots) if m is not None and m.name != _BACK_HAIR])
            own_ring = hair.highlight_uvs(own, state.get("head_target"))
            state.update(hair=strands, own_hair=own, hair_shadow=shadow.name,
                         hair_settings={"highlight": ring_image.name, "highlight_uv": ring, "alpha_attribute": alpha})
            entry.update(guides=len(guides), strand_faces=len(_mesh(strands).polygons), highlight_uv=ring,
                         alpha_attribute=alpha, shadow=shadow["agent_hair_shadow"].to_dict(),
                         penetrating=checked, own_hair_faces=len(_mesh(own).polygons), own_hair_uv=own_ring)

    if "outfit" in only:
        with rec.step("outfit") as entry:
            _need(state, "body")
            body, low, height = state["body"], float(state["low"][2]), state["height"]
            torso = _part(body, "LyraTorso", low=low + 0.45 * height, high=low + 0.86 * height, half_width=_TORSO)
            torso.hide_set(True)
            waist_z, hip_z = low + 0.62 * height, low + 0.53 * height
            waist, hip = _girth(torso, waist_z), _girth(torso, hip_z)
            centre = _world(torso)
            centre = centre[np.abs(centre[:, 2] - waist_z) < 0.01].mean(axis=0)
            belt = details.belt(torso, height=waist_z, buckle="RECT")
            skirt = details.pleated_skirt(waist=waist + 0.04, hip=max(hip + 0.06, waist + 0.06), length=0.17 * height,
                                          pleats=24, kind="KNIFE", flare=0.25)
            skirt.location = (float(centre[0]), float(centre[1]), waist_z - 0.025)
            bpy.context.view_layer.update()
            ruffle = details.ruffle_on_edge(skirt, boundary="HEM", width=0.035)
            hem = _world(skirt)
            rim = hem[np.isclose(hem[:, 2], hem[:, 2].min(), atol=1e-5)]
            mid = rim.mean(axis=0)
            rim = rim[np.argsort(np.arctan2(rim[:, 1] - mid[1], rim[:, 0] - mid[0]))]
            path = [tuple(p) for p in rim.tolist()] + [tuple(rim[0].tolist())]
            trim = details.lace(path, width=0.02, pattern="SCALLOP", texture_size=512, filepath=str(out / "lace.png"))
            trim.location.z -= 0.03
            line = _front_line(torso, [low + f * height for f in (0.78, 0.74, 0.70, 0.66)])
            bow = details.bow((line[0][0], line[0][1] - 0.012, line[0][2]), width=0.08, normal=(0.0, -1.0, 0.0))
            studs = details.buttons(torso, line[1:], radius=0.006, mode="SEPARATE", name="LyraButtons")
            studs.parent = None
            parts = [belt, skirt, ruffle, trim, bow, studs]
            state["outfit"], state["lace"] = parts, trim
            entry.update(waist_girth_m=round(waist, 3), hip_girth_m=round(hip, 3), front_points=len(line),
                         parts={o.name: _health(o) for o in parts},
                         orphans=sum(1 for m in bpy.data.meshes if m.users == 0))

    if "sweep" in only:
        with rec.step("sweep") as entry:
            head_parts = [o for o in [state.get("head"), *state.get("eyes", []), state.get("hair")] if o is not None]
            body_parts = [o for o in [state.get("body"), *state.get("outfit", [])] if o is not None]
            if not head_parts and not body_parts:
                raise Skipped("nothing was made")
            for obj in head_parts + body_parts:
                if obj.type != 'MESH' or toon.settings_of(obj) is not None:
                    continue
                settings: dict[str, Any] = {}
                if obj is state.get("hair"):
                    settings = dict(state["hair_settings"], base_color=(0.16, 0.12, 0.22, 1.0))
                elif obj is state.get("head"):
                    settings = {"base_color": (0.96, 0.84, 0.78, 1.0)}
                    if "hair_shadow" in state:
                        settings["hair_shadow"] = state["hair_shadow"]
                elif obj is state.get("lace"):
                    # Shaded by its own texture, whose alpha cuts it as its own material did.
                    material = obj.active_material
                    nodes = [] if material is None or material.node_tree is None else list(material.node_tree.nodes)
                    image = next((n.image for n in nodes if isinstance(n, bpy.types.ShaderNodeTexImage)), None)
                    if image is not None:
                        settings = {"base_color": image.name, "alpha_from_base_color": True}
                _ = toon.setup(obj, settings or None)
            result: dict[str, Any] = {}
            if head_parts:
                result["head"] = toon.light_sweep(head_parts, view="front", size=256,
                                                  filepath=str(out / "light_sweep_head.png"))["filepath"]
            if body_parts:
                result["body"] = toon.light_sweep(body_parts, view="front", size=256,
                                                  filepath=str(out / "light_sweep_body.png"))["filepath"]
            panels: list[dict[str, Any]] = []
            if head_parts:
                panels += [{"objects": head_parts, "view": "three_quarter", "mode": "TOON", "label": "head 3/4"}]
                if "shapes" in state:
                    panels += [{"objects": head_parts, "view": "front", "mode": "TOON", "label": "eyeHappy + mouthCat",
                                "shape_keys": {"eyeHappyL": 1.0, "eyeHappyR": 1.0, "mouthCat": 1.0}},
                               # The lids open past the eye's rim: its skirt shows, not the head's inside.
                               {"objects": head_parts, "view": "front", "mode": "TOON", "label": "eyeWide",
                                "shape_keys": {"eyeWideL": 1.0, "eyeWideR": 1.0}}]
                if "blush" in state:
                    panels += [{"objects": head_parts, "view": "front", "mode": "TOON", "label": "blush",
                                "shape_keys": {state["blush"]: 1.0}}]
            if body_parts:
                panels += [{"objects": body_parts, "view": v, "mode": "TOON", "label": f"outfit {v}"}
                           for v in ("front", "back")]
            sheet = snapshot.sheet(panels, columns=5, size=384, title="Lyra: Phase B on a real character",
                                   filepath=str(out / "character.png"))
            entry.update(light_sweeps=result, sheet=sheet["filepath"], panels=sheet["panels"])
    run_engine(rec, assets, out, only, state)
    return state


# -- Phase D: Lyra herself, to the engine ----------------------------------------------------------


def _concept_palette(path: Path) -> tuple[list[tuple[float, float, float]], float]:
    """``style.palette_from_images`` of the concept with its backdrop masked out (grey and light
    pixels made transparent, as an agent would before reading a palette off a sheet): the palette
    and the share of pixels masked."""
    pixels = image.read(path, origin="TOP")
    rgb = pixels[..., :3]
    backdrop = (np.ptp(rgb, axis=2) < _BACKDROP[0]) & (rgb.max(axis=2) > _BACKDROP[1])
    masked = np.concatenate([rgb, (~backdrop)[..., None].astype(np.float32)], axis=2)
    palette = style.palette_from_images([masked], k=8, origin="TOP")
    return [(round(r, 3), round(g, 3), round(b, 3)) for r, g, b in palette], round(float(backdrop.mean()), 3)


def _key_move(obj: bpy.types.Object, name: str) -> float | None:
    """How far shape key ``name`` moves the farthest point of ``obj``'s mesh, or None without it."""
    keys = _mesh(obj).shape_keys
    if keys is None or name not in keys.key_blocks:
        return None
    basis = np.zeros(len(keys.reference_key.data) * 3)
    shaped = np.zeros_like(basis)
    keys.reference_key.data.foreach_get("co", basis)
    keys.key_blocks[name].data.foreach_get("co", shaped)
    return round(float(np.linalg.norm((shaped - basis).reshape(-1, 3), axis=1).max()), 5)


def run_engine(rec: Recorder, assets: Path, out: Path, only: set[str], state: dict[str, Any]) -> None:
    """Phase D's steps on Lyra's own mesh and rig, to a verified UE5 export."""
    if "toon" in only:
        with rec.step("toon") as entry:
            _need(state, "body")
            settings = toon.setup(state["body"])
            contract = toon.contract(state["body"], target="UE5")
            state["toon"] = True
            entry.update(base_color=settings.base_color, outline_width_m=settings.outline_width,
                         contract_keys=sorted(contract))

    if "style" in only:
        with rec.step("style") as entry:
            _need(state, "body")
            concept = assets / _CONCEPT
            if not concept.is_file():
                raise Skipped(f"no {_CONCEPT} beside the FBX")
            palette, masked = _concept_palette(concept)
            guide = style.Guide(name="Lyra concept", palette=tuple(palette),
                                classes={"hero": style.ClassRules(triangles=(None, 100_000), heads_tall=(6.0, 8.0))})
            parts = [state["body"], *([state["armature"]] if state["armature"] else [])]
            report = style.check(parts, guide, "hero")
            entry.update(palette=palette, backdrop_masked=masked, passed=report["passed"],
                         unmeasured=report["unmeasured"],
                         checks={c["name"]: {"passed": c["passed"], "value": c["value"], "expected": c["expected"]}
                                 for c in report["checks"]})

    if "lods" in only:
        with rec.step("lods") as entry:
            _need(state, "body")
            levels = export.make_lods(state["body"], ratios=(1.0, 0.5, 0.25))
            entry.update(levels=[{"name": level.name, "triangles": export.triangle_count(_mesh(level)),
                                  "shape_keys": len(keys.key_blocks) if (keys := _mesh(level).shape_keys) else 0,
                                  "jawOpen_move_m": _key_move(level, "jawOpen"),
                                  "seams": dict(level["agent_lod"]).get("seams") if "agent_lod" in level else None}
                                 for level in levels])

    if "physics" in only:
        with rec.step("physics") as entry:
            _need(state, "body", "armature")
            if state["armature"] is None:
                raise Skipped("Lyra has no armature")
            bodies = rig.ragdoll(state["armature"], state["body"])
            joints = rig.joint_limits(state["armature"], bodies)
            state["physics"] = True
            entry.update(bodies={b.bone: {"shape": b.shape, "radius": round(b.radius, 4), "length": round(b.length, 4),
                                          "mass_kg": round(b.mass, 2)} for b in bodies},
                         mass_kg=round(sum(b.mass for b in bodies), 2), joints=len(joints))

    if "attack" in only:
        with rec.step("attack") as entry:
            _need(state, "armature")
            if state["armature"] is None:
                raise Skipped("Lyra has no armature")
            arm = state["armature"]
            slash = combat.attack(arm, "SLASH_H", weapon_bone="weapon_r", name="Lyra_Slash")
            move = combat.move_of(slash)
            assert move is not None
            combat.mark(slash, dataclasses.replace(move, events=((move.startup + 2, "sfx", {"sound": "swing"}),)))
            slash.use_fake_user = True
            marked = combat.move_of(slash)
            assert marked is not None
            state["attack"] = slash
            entry.update(action=slash.name, frames=[int(f) for f in slash.frame_range], startup=marked.startup,
                         active=marked.active, recovery=marked.recovery, hit_frames=list(marked.hit_frames),
                         events=[list(e[:2]) for e in marked.events])

    if "springs" in only:
        with rec.step("springs") as entry:
            _need(state, "body", "armature")
            if state["armature"] is None:
                raise Skipped("Lyra has no armature")
            arm, body = state["armature"], state["body"]
            per_metre = 1.0 / max(arm.matrix_world.to_scale())
            settings = rig.SpringSettings(hit_radius=0.015 * per_metre)
            joints = {prefix: rig.set_spring(arm, [f"{prefix}_{i:02d}" for i in range(1, count + 1)], settings)
                      for prefix, count in _CHAINS.items()}
            capsules = rig.fit_capsules(body, arm)
            entry.update(springs=len(joints), joints=sum(len(j) for j in joints.values()),
                         colliders=sorted(c.bone for c in capsules), armature_scale=round(1.0 / per_metre, 5))
            if "attack" in state:
                scene = bpy.context.scene
                assert scene is not None and arm.animation_data is not None
                arm.animation_data.action = state["attack"]
                scene.frame_set(0)
                frames = int(state["attack"].frame_range[1]) + 10
                simulated = rig.simulate_springs(arm, frames=frames)
                arm.animation_data.action = None
                scene.frame_set(0)
                entry.update(simulated_frames=frames,
                             max_penetration=round(float(simulated["max_penetration"]) / per_metre, 4),
                             max_angle_from_rest_deg=round(float(simulated["max_angle_from_rest"]), 1))
            state["springs"] = True

    if "export" in only:
        with rec.step("export") as entry:
            _need(state, "body")
            folder = out / "ue"
            if state["armature"] is not None:
                # At rest, as Unreal shows her: unassigning an action leaves its last pose behind.
                arm = state["armature"]
                if arm.animation_data is not None:
                    arm.animation_data.action = None
                for bone in arm.pose.bones:
                    bone.matrix_basis = Matrix.Identity(4)
            made = export.export_asset(
                [state["body"]], target="UE5", out_dir=str(folder), lods=True,
                animations=[state["attack"].name] if "attack" in state else False,
                textures={"base_color": str(assets / _ATLAS)} if state.get("toon") else None,
                toon=bool(state.get("toon")), physics=bool(state.get("physics")),
                springs=bool(state.get("springs")))
            report = export.verify(made["manifest_path"])
            _ = bpy.ops.wm.save_as_mainfile(filepath=str(folder / "lyra.blend"), copy=True)
            files = sorted(p.name for p in folder.iterdir() if p.is_file())
            entry.update(manifest=made["manifest_path"], files=files, verify_ok=report["ok"],
                         verify_failed=report["failed"], blend=str(folder / "lyra.blend"))
            if not report["ok"]:
                raise RuntimeError(f"verify failed: {', '.join(map(str, report['failed']))}")



# -- Phase C: a district and a dressed interior ---------------------------------------------------

#: The district: 600 x 400 m of GRID roads (80 x 60 m blocks), VICTORIAN, on hills.
_DISTRICT = (-300.0, -200.0, 300.0, 200.0)
#: The terrain under it: 2 m cells, 20 m wider than the district each way, 0 to 10 m high.
_GROUND = ((321, 221), 2.0, (0.0, 10.0))
#: road_mesh's default sidewalk: lots behind it keep buildings off the pavement.
_SIDEWALK = 3.0
#: The interior: 12 x 9 m in four rooms, far from the district so neither sees the other.
_ROOM_AT = (1000.0, 1000.0)


def _triangles(objects: Sequence[bpy.types.Object]) -> int:
    """The triangles of the objects' meshes as the scene shows them (modifiers applied)."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    total = 0
    for obj in objects:
        if obj.type != 'MESH':
            continue
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        assert mesh is not None
        try:
            totals = np.zeros(len(mesh.polygons), dtype=np.int64)
            mesh.polygons.foreach_get("loop_total", totals)
            total += int((totals - 2).sum())
        finally:
            evaluated.to_mesh_clear()
    return total


def _prop(name: str, parts: Sequence[tuple[tuple[float, float, float], tuple[float, float, float]]],
          *, segments: int = 0) -> bpy.types.Object:
    """
    A prop of boxes (or, with ``segments``, upright cylinders): each part (centre, size), its
    origin at the bottom of its bounds; hidden, so only its copies show.
    """
    bm = bmesh.new()
    try:
        for (cx, cy, cz), (sx, sy, sz) in parts:
            if segments:
                made = bmesh.ops.create_cone(bm, cap_ends=True, segments=segments, radius1=sx / 2.0,
                                             radius2=sx / 2.0, depth=sz)
            else:
                made = bmesh.ops.create_cube(bm, size=1.0)
                bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=made["verts"])
            bmesh.ops.translate(bm, vec=(cx, cy, cz), verts=made["verts"])
        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.hide_set(True)
    obj.hide_render = True
    return obj


def _sample(hf: terrain.Heightfield, xy: np.ndarray) -> np.ndarray:
    """Bilinear heights of a heightfield centred on the origin (its edges beyond it)."""
    east, north = hf.extent
    column = np.clip((xy[:, 0] + east / 2.0) / hf.cell_size, 0.0, hf.width - 1.000001)
    row = np.clip((xy[:, 1] + north / 2.0) / hf.cell_size, 0.0, hf.height - 1.000001)
    c0, r0 = np.floor(column).astype(int), np.floor(row).astype(int)
    fc, fr = column - c0, row - r0
    data = hf.data.astype(np.float64)
    low = data[r0, c0] * (1 - fc) + data[r0, c0 + 1] * fc
    high = data[r0 + 1, c0] * (1 - fc) + data[r0 + 1, c0 + 1] * fc
    return low * (1 - fr) + high * fr


def _kerb_room(graph: city.RoadGraph, points: np.ndarray) -> np.ndarray:
    """Each point's distance in from the nearest road's kerb (negative on the road)."""
    a = graph.nodes[[road.a for road in graph.edges]]
    b = graph.nodes[[road.b for road in graph.edges]]
    half = np.array([road.width for road in graph.edges]) / 2.0
    ab = b - a
    t = np.clip(np.einsum("pmk,mk->pm", points[:, None, :] - a[None], ab) / np.sum(ab * ab, axis=1), 0.0, 1.0)
    gap = np.linalg.norm(points[:, None, :] - (a[None] + t[..., None] * ab[None]), axis=2)
    return (gap - half[None]).min(axis=1)


def _building_objects(collection: bpy.types.Collection) -> list[bpy.types.Object]:
    return [obj for child in collection.children for obj in child.all_objects]


def _world_bvh(obj: bpy.types.Object, room: int | None = None) -> BVHTree:
    """A BVH of the object's evaluated mesh in world space; with ``room``, of its faces whose ``room`` is that."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    assert mesh is not None
    try:
        co = np.zeros(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", co)
        matrix = np.array(evaluated.matrix_world)
        verts: list[list[float]] = (co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]).tolist()
        rooms = None
        if room is not None:
            rooms = np.zeros(len(mesh.polygons), dtype=np.int32)
            attribute = mesh.attributes["room"]
            assert isinstance(attribute, bpy.types.IntAttribute)
            attribute.data.foreach_get("value", rooms)
        faces = [list(cast(Sequence[int], cast(object, p.vertices))) for k, p in enumerate(mesh.polygons)
                 if rooms is None or rooms[k] == room]
        return BVHTree.FromPolygons(verts, faces)
    finally:
        evaluated.to_mesh_clear()


def _footprints(objects: Sequence[bpy.types.Object]) -> list[npt.NDArray[np.float64]]:
    """Each object's bounding box corners in world (x, y)."""
    out: list[npt.NDArray[np.float64]] = []
    for obj in objects:
        corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
        out.append(np.array([(co.x, co.y) for co in corners], dtype=np.float64))
    return out


def _in_doorways(objects: Sequence[bpy.types.Object], record: Mapping[str, Any]) -> list[str]:
    """The objects reaching into a floor plan's doorways (``record``): an opening or 0.6 m either side of it."""
    reach = float(record["wall"]) / 2.0 + 0.6
    found: list[str] = []
    for obj, corners in zip(objects, _footprints(objects), strict=True):
        for door in record["doors"]:
            centre, normal = np.array(door["centre"], dtype=np.float64)[:2], np.array(door["normal"], dtype=np.float64)[:2]
            along = np.array([-normal[1], normal[0]])
            a, n = (corners - centre) @ along, (corners - centre) @ normal
            half = float(door["width"]) / 2.0
            if a.max() > -half and a.min() < half and n.max() > -reach and n.min() < reach:
                found.append(obj.name)
                break
    return found


def _overlapping(objects: Sequence[bpy.types.Object]) -> int:
    """Pairs of the objects whose meshes intersect (world space)."""
    trees = [_world_bvh(obj) for obj in objects]
    return sum(1 for i in range(len(trees)) for j in range(i + 1, len(trees)) if trees[i].overlap(trees[j]))


def run_city(rec: Recorder, out: Path, only: set[str]) -> dict[str, Any]:
    state: dict[str, Any] = {}
    if "district" in only:
        with rec.step("district") as entry:
            seconds: dict[str, float] = {}

            def timed(name: str, start: float) -> float:
                seconds[name] = round(time.perf_counter() - start, 2)
                return time.perf_counter()

            started = time.perf_counter()
            size, cell, heights = _GROUND
            hf = terrain.generate(size, cell_size=cell, kind="HILLS", height_range=heights, seed=7)
            graph = city.road_network(_DISTRICT, kind="GRID", seed=7)
            started = timed("network", started)
            flat = city.conform_terrain(hf, graph, sidewalk=_SIDEWALK)
            started = timed("conform_terrain", started)
            ground = terrain.to_mesh(flat, name="DistrictGround", material_masks=False)
            started = timed("ground_mesh", started)
            roads = city.road_mesh(graph, heightfield=flat, sidewalk=_SIDEWALK, name="DistrictRoads")
            started = timed("road_mesh", started)
            found = city.blocks(graph, sidewalk=_SIDEWALK)  # the land behind the sidewalks
            lots: list[np.ndarray] = []
            lot_block: list[int] = []
            for k, block in enumerate(found):
                mine = city.lots(block, seed=k)
                lots += mine
                lot_block += [k] * len(mine)
            started = timed("blocks_and_lots", started)
            buildings = city.populate(lots, style="VICTORIAN", floors=(2, 5), seed=7, heightfield=flat,
                                      name="DistrictBuildings")
            record = json.loads(buildings[city.CITY_RECORD])
            started = timed("populate", started)
            lamp = _prop("Lamp", [((0.0, 0.0, 2.25), (0.16, 0.16, 4.5)), ((0.0, -0.45, 4.4), (0.25, 0.9, 0.12))])
            furniture = city.furniture(graph, {"lamp": lamp}, heightfield=flat, name="DistrictFurniture")
            started = timed("furniture", started)
            # Decals on the buildings of the block nearest the middle, and puddles on the roads.
            middle = int(np.argmin([float(np.linalg.norm(block.mean(axis=0))) for block in found]))
            built_lots = [int(k) for k in record["built"]]
            in_middle = [i for i, k in enumerate(built_lots) if lot_block[k] == middle]
            sheet_cells = {kind: decals.textures(kind, 256, seed=3) for kind in decals.DECAL_KINDS}
            atlas = image.atlas(sheet_cells, columns=3, cell_size=256, origin="BOTTOM")
            made_decals: list[bpy.types.Object] = []
            children = list(buildings.children)
            for n, i in enumerate(in_middle):
                facades = [obj for obj in children[i].all_objects if "_facade_" in obj.name]
                rules = [{"kind": "GRIME", "count": 2, "where": "BASE", "size": [0.8, 1.6]},
                         {"kind": "POSTER" if n % 2 else "GRAFFITI", "count": 1, "where": "WALLS", "size": [0.8, 1.6]},
                         {"kind": "CRACK", "count": 1, "where": "WALLS", "size": [0.5, 1.0]}]
                for side in facades[:2]:
                    made_decals += decals.scatter(side, atlas, rules=rules, seed=n)
            building_decals = list(made_decals)
            made_decals += decals.scatter(roads[0], atlas, seed=7,
                                          rules=[{"kind": "PUDDLE", "count": 30, "where": "GROUND", "size": [1.0, 2.5]}])
            started = timed("decals", started)

            # How it sits: lots off the sidewalks, buildings on the ground, lamps on the pavement.
            room = np.array([float(_kerb_room(graph, lot).min()) for lot in lots])
            floating, buried = [], []
            for child in children:
                built = json.loads(child[building.BUILDING_RECORD])
                corners = np.array(built["footprint"])[:, :2]
                under = _sample(flat, corners)
                floating.append(float(built["level"]) - float(under.min()))
                buried.append(float(under.max()) - float(built["level"]))
            lamps = [obj for obj in furniture.objects]
            where = np.array([obj.location[:] for obj in lamps])
            lamp_gap = where[:, 2] - (_sample(flat, where[:, :2]) + 0.15)
            district = [ground, *roads, *_building_objects(buildings), *lamps]
            state.update(district=district, ground=ground, roads=roads, buildings=buildings, middle_lots=in_middle,
                         building_decals=building_decals, graph=graph)
            entry.update(
                stage_seconds=seconds, crossings=len(graph.nodes), roads=len(graph.edges), blocks=len(found), lots=len(lots),
                built=len(record["built"]), skipped=len(record["skipped"]),
                skip_reasons=sorted({s["reason"][:80] for s in record["skipped"]})[:6], lamps=len(lamps),
                decals={"buildings": len(building_decals), "roads": len(made_decals) - len(building_decals)},
                decal_buildings=len(in_middle),
                decal_atlas_images=sum(1 for item in bpy.data.images if item.name.startswith("AgentDecalAtlas")),
                lot_kerb_room_min_m=round(float(room.min()), 3),
                lots_on_sidewalk=int((room < _SIDEWALK - 1e-3).sum()),
                building_floating_max_m=round(max(floating), 3), buildings_floating=int(sum(f > 0.01 for f in floating)),
                building_buried_max_m=round(max(buried), 3), building_buried_median_m=round(float(np.median(buried)), 3),
                lamp_ground_gap_max_m=round(float(np.abs(lamp_gap).max()), 4),
                ground_height_range_m=[round(float(flat.data.min()), 2), round(float(flat.data.max()), 2)],
                triangles={"ground": _triangles([ground]), "roads": _triangles(roads[:1]),
                           "sidewalks": _triangles(roads[1:2]), "markings": _triangles(roads[2:]),
                           "buildings": _triangles(_building_objects(buildings)), "lamps": _triangles(lamps),
                           "decals": _triangles(made_decals)},
                objects=len(district) + len(made_decals))
            entry["triangles"]["total"] = sum(entry["triangles"].values())

    if "interior" in only:
        with rec.step("interior") as entry:
            seconds = {}
            started = time.perf_counter()
            x0, y0 = _ROOM_AT
            plan = building.floor_plan([(x0, y0), (x0 + 12.0, y0), (x0 + 12.0, y0 + 9.0), (x0, y0 + 9.0)], rooms=4,
                                       seed=3, name="Interior")
            props = {"shelf": _prop("Shelf", [((0.0, 0.0, 0.9), (1.6, 0.4, 1.8))]),
                     "crate": _prop("Crate", [((0.0, 0.0, 0.3), (0.6, 0.6, 0.6))]),
                     "barrel": _prop("Barrel", [((0.0, 0.0, 0.45), (0.6, 0.6, 0.9))], segments=16),
                     "cup": _prop("Cup", [((0.0, 0.0, 0.05), (0.08, 0.08, 0.1))], segments=12)}
            table = _prop("Table", [((0.0, 0.0, 0.72), (1.2, 0.7, 0.06))] + [
                ((sx * 0.55, sy * 0.3, 0.345), (0.06, 0.06, 0.69)) for sx in (-1, 1) for sy in (-1, 1)])
            record = json.loads(plan[building.PLAN_RECORD])
            rooms = record["rooms"]
            tables: list[bpy.types.Object] = []
            for room in rooms:  # a table in the middle of each room, as a caller lays out the room's centre
                copy = table.copy()
                assert copy is not None
                bpy.context.scene.collection.objects.link(copy)
                copy.hide_set(False)
                copy.hide_render = False
                copy.location = (*np.array(room["corners"]).mean(axis=0).tolist(), 0.0)
                tables.append(copy)
            bpy.context.view_layer.update()
            seconds["plan"] = round(time.perf_counter() - started, 2)
            started = time.perf_counter()
            along = dressing.candidates(plan, "FLOOR_WALL", spacing=0.5, seed=3)
            corners = dressing.candidates(plan, "CORNER", spacing=0.5, seed=3)
            tops = dressing.candidates(tables, "TOP", floor_z=0.0, spacing=0.2, seed=3)
            seconds["candidates"] = round(time.perf_counter() - started, 2)
            started = time.perf_counter()
            asked = {"shelf": 6, "barrel": 4, "crate": 12, "cup": 3 * len(tables)}
            placed = dressing.place(props, along + corners + tops, seed=3, rules=[
                {"prop": "shelf", "count": asked["shelf"], "kinds": ["FLOOR_WALL"], "align": "WALL"},
                {"prop": "barrel", "count": asked["barrel"], "kinds": ["CORNER"], "align": "RANDOM_YAW"},
                {"prop": "crate", "count": asked["crate"], "kinds": ["FLOOR_WALL"], "cluster": 1.5,
                 "align": "RANDOM_YAW", "scale": [0.8, 1.2]},
                {"prop": "cup", "count": asked["cup"], "kinds": ["TOP"], "align": "RANDOM_YAW"}])
            seconds["place"] = round(time.perf_counter() - started, 2)
            started = time.perf_counter()
            grid = bmesh.new()  # a quad a room's floor: give the mask vertices about every 0.5 m, its noise's size
            grid.from_mesh(_mesh(plan))
            _ = bmesh.ops.subdivide_edges(grid, edges=list(grid.edges), cuts=11, use_grid_fill=True)
            grid.to_mesh(_mesh(plan))
            grid.free()
            seconds["subdivide"] = round(time.perf_counter() - started, 2)
            started = time.perf_counter()
            dirt = dressing.blend_mask(plan, "DIRT", seed=3)
            seconds["blend_mask"] = round(time.perf_counter() - started, 2)
            started = time.perf_counter()
            sheet_cells = {kind: decals.textures(kind, 256, seed=5) for kind in decals.DECAL_KINDS}
            atlas = image.atlas(sheet_cells, columns=3, cell_size=256, origin="BOTTOM")
            made_decals = decals.scatter(plan, atlas, seed=3, rules=[
                {"kind": "GRIME", "count": 8, "where": "BASE", "size": [0.6, 1.2]},
                {"kind": "CRACK", "count": 4, "where": "WALLS", "size": [0.5, 1.0]},
                {"kind": "PUDDLE", "count": 3, "where": "GROUND", "size": [0.8, 1.4]}])
            seconds["decals"] = round(time.perf_counter() - started, 2)
            kinds = {name: sum(1 for obj in placed if obj.data == prop.data) for name, prop in props.items()}
            mesh = _mesh(plan)
            weights = np.zeros(len(mesh.vertices) * 4)
            mask = mesh.attributes[dirt]
            assert isinstance(mask, bpy.types.FloatColorAttribute)
            mask.data.foreach_get("color", weights)
            cup_z = [round(obj.location.z, 4) for obj in placed if obj.data == props["cup"].data]
            plan_tree = _world_bvh(plan, room=-1)  # the walls
            into_walls = sum(1 for obj in placed if obj.data != props["cup"].data and _world_bvh(obj).overlap(plan_tree))
            outside = [obj.name for obj, corners in zip(placed, _footprints(placed), strict=True)
                       if (corners < np.array([x0, y0]) - 1e-3).any() or (corners > np.array([x0 + 12.0, y0 + 9.0]) + 1e-3).any()]
            state.update(interior=[plan, *tables, *placed], interior_decals=made_decals, plan=plan, dirt=dirt)
            entry.update(stage_seconds=seconds, rooms=len(rooms), candidates={"FLOOR_WALL": len(along), "CORNER": len(corners),
                                                                         "TOP": len(tops)},
                         asked=asked, placed=kinds, props_overlapping=_overlapping(placed),
                         props_into_walls=into_walls, props_outside=outside, props_in_doorways=_in_doorways(placed, record),
                         cup_heights_m=sorted(set(cup_z)),
                         dirt={"attribute": dirt, "vertices": len(mesh.vertices),
                               "min": round(float(weights[0::4].min()), 3),
                               "mean": round(float(weights[0::4].mean()), 3), "max": round(float(weights[0::4].max()), 3)},
                         decals=len(made_decals),
                         triangles={"plan": _triangles([plan]), "tables": _triangles(tables),
                                    "props": _triangles(placed), "decals": _triangles(made_decals)})

    if "city_look" in only:
        with rec.step("city_look") as entry:
            _need(state, "district", "interior")
            children = list(state["buildings"].children)
            middle = [obj for i in state["middle_lots"] for obj in children[i].all_objects]
            panels: list[dict[str, Any]] = [
                {"objects": state["district"], "view": "three_quarter", "mode": "TOON", "label": "district 3/4"},
                {"objects": state["district"], "view": "top", "mode": "TOON", "label": "district from above"},
                {"objects": middle + state["building_decals"], "view": "three_quarter", "mode": "TOON",
                 "label": "the middle block, with decals"},
                {"objects": state["interior"] + state["interior_decals"], "view": "top", "mode": "TOON",
                 "label": "interior from above"},
                {"objects": state["interior"] + state["interior_decals"], "view": "three_quarter", "mode": "TOON",
                 "label": "interior 3/4"},
                {"objects": [state["plan"]], "view": "top", "mode": "ATTRIBUTE", "attribute": state["dirt"],
                 "label": f"interior {state['dirt']}"}]
            sheet = snapshot.sheet(panels, columns=3, size=512, title="Phase C: a district and a dressed interior",
                                   filepath=str(out / "city.png"))
            entry.update(sheet=sheet["filepath"], panels=sheet["panels"])
    return state


def _arguments(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="validate_gap5.py", description="Validate gap list 5's character tools.")
    parser.add_argument("assets", type=Path, nargs="?",
                        help="a scratch copy of the folder holding SK_Lyra.fbx and SK_Lyra.fbm (for Phase B's steps)")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--only", default=",".join(STEPS), help=f"comma-separated steps of {', '.join(STEPS)}")
    parser.add_argument("--blend", action="store_true", help="also save the scene as gap5.blend")
    args = parser.parse_args(list(argv))
    unknown = set(args.only.split(",")) - set(STEPS)
    if unknown:
        parser.error(f"unknown steps {sorted(unknown)}; choose from {', '.join(STEPS)}")
    if args.assets is None and set(args.only.split(",")) & set(CHARACTER_STEPS):
        parser.error(f"the steps {', '.join(CHARACTER_STEPS)} need assets_dir")
    return args


def main(argv: Sequence[str]) -> int:
    args = _arguments(argv)
    assets: Path | None = None if args.assets is None else args.assets.resolve()
    out: Path = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rec = Recorder(out)
    only = set(args.only.split(","))
    if assets is not None and only & set(CHARACTER_STEPS):
        _ = run(rec, assets, out, only)
    _ = run_city(rec, out, only)
    if args.blend:
        _ = bpy.ops.wm.save_as_mainfile(filepath=str(out / "gap5.blend"))
    path = rec.write({"assets": None if assets is None else str(assets), "blender": bpy.app.version_string})
    print(f"[validate] results: {path}", flush=True)
    return 1 if any(step["status"] == "failed" for step in rec.steps.values()) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []))
