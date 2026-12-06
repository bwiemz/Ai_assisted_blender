# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Import a UE5 export into Unreal Editor 5.9 and read back what the engine holds, against what the
export's ``manifest.json`` and the files beside it say it should hold. ``run`` does both in one
headless run of the editor (the export's own ``import_<name>.py``, then ``roundtrip_ue.py``);
``expected`` and ``compare`` are the verdict's two halves, without Unreal.

Blender-free: it runs from any Python 3.11+, Blender's own included (``agent.export.verify(...,
unreal=True)`` calls ``run``). The editor runs as ``ue.run_script`` runs it: sandboxed, the engine
never written, on the engine's own Zen server (which must already run), alone (it takes 10-20 GB).
The project (``project``, default ``BLENDER_AGENT_UE_PROJECT`` or ``~/BlenderAgent/ue/AgentCheck``)
gets BlenderAgent's ``BlenderAgentRuntime`` plugin, built there first: its readback library reads
what 5.9's Python cannot, and its factory imports the springs.

What is compared (``expected`` gives each, ``roundtrip_ue.py`` reads each back the same way):

- ``kind``: static or skeletal (nothing else is compared when it differs).
- ``lods``, per level: its triangles (the level's meshes' sum), its bounds (their union, in
  centimetres in Unreal's axes, within ``PLACE_TOLERANCE`` plus ``SIZE_TOLERANCE`` of its size),
  the morph targets with data on it, and its screen size.
- ``bones``: the skeleton's bone count and roots; an armature node named ``root`` is the one root
  bone Unreal keeps above the file's roots, any other armature node Unreal drops.
- ``sockets``: each one once, on its bone (static sockets on none), at its place.
- ``materials``, for a toon export: every slot holds the instance its material's entry in the
  toon contract names (``MI_<name>`` otherwise) and that instance's ``_Outline`` as its overlay;
  each instance is M_AgentToon's, with the contract's parameters, Masked where its alpha cuts.
- ``collision``: a static mesh's simple collision by shape (the manifest's hulls by kind).
- ``physics``: the physics asset is there and the skeleton has every bone the ragdoll JSON
  shapes. Unreal 5.9's Python cannot shape physics bodies, so the import keeps the asset Unreal
  makes: bodies other than the JSON's are a note (``notes``), not a mismatch.
- ``animations``, by action: imported, with its frame count, root motion and notifies (class,
  name, time and duration from its events file, within ``EVENT_TOLERANCE`` seconds), playing at
  the skeleton's size: at its start, the median of its bones' world scales over the reference
  pose's is 1 (within ``POSE_SIZE_TOLERANCE``).
- ``lightmap``, for a static export with its own lightmap UVs: Unreal's channel and resolution
  are the manifest's and no LOD generates lightmap UVs.
- ``springs``: ``DA_<name>_Springs`` holds the springs JSON's chains and colliders.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import ue  # beside this file

__all__ = ("DEFAULT_PROJECT", "ROUNDTRIP_FILE", "compare", "expected", "run", "slot_key")

#: What an export's manifest says it is (``agent.export.MANIFEST_FORMAT``).
MANIFEST_FORMAT = "agent.export/1"
#: What ``roundtrip_ue.py`` writes.
ROUNDTRIP_FORMAT = "AGENT_ROUNDTRIP"
#: The readback's file, beside the manifest; Unreal's front screenshot and the sheet with it.
ROUNDTRIP_FILE = "roundtrip.json"
SHOT_FILE = "roundtrip_unreal.png"
SHEET_FILE = "roundtrip_sheet.png"
#: The project the round-trip imports into when ``run`` is given none.
DEFAULT_PROJECT = Path(os.environ.get("BLENDER_AGENT_UE_PROJECT", "~/BlenderAgent/ue/AgentCheck"))
#: The code plugin the round-trip needs (``tools/agent/unreal/Plugins``).
PLUGIN = "BlenderAgentRuntime"
#: Centimetres a bound or a socket may be off (Unreal keeps positions as 32-bit floats).
PLACE_TOLERANCE = 0.01
#: And, of a bound, this share of the level's size.
SIZE_TOLERANCE = 1e-4
#: How far a parameter, screen size or spring number may be from the file's, relative to it (and
#: absolute below 1): Unreal keeps material parameters as 32-bit floats.
VALUE_TOLERANCE = 1e-4
#: Seconds a notify's time or duration may be from the events file's.
EVENT_TOLERANCE = 2e-3
#: How far an animation's size may be from the skeleton's: the median of its bones' world scales
#: at its start over the reference pose's (a 1/100 size is the import's offset missing).
POSE_SIZE_TOLERANCE = 0.05
#: Montage Notify and Montage Notify Window: the classes the import gives events and windows.
NOTIFY_CLASSES = ("AnimNotify_PlayMontageNotify", "AnimNotify_PlayMontageNotifyWindow")
#: Simple collision shapes, as the manifest names them.
SHAPES = ("BOX", "SPHERE", "CAPSULE", "CONVEX")
#: The armature node name Unreal keeps as the root bone (``agent.export.UE_ROOT``).
UE_ROOT = "root"
#: The toon master the instances are made from.
TOON_MASTER = "M_AgentToon"
#: The light of the front screenshot, toward it in Unreal's axes (Blender's has y negated).
LIGHT = (1.0, 0.3, 0.4)


def slot_key(name: object) -> str:
    """A material or slot name as compared (the import script's ``_slot_key``): Unreal may
    rewrite characters an FBX name carries."""
    return "".join(c if c.isalnum() else "_" for c in str(name)).lower()


def _bare(name: object, what: str) -> str:
    """``name`` if it is a file name in the manifest's folder (no folders, not absolute)."""
    if not isinstance(name, str) or not name or name in (".", "..") or Path(name).name != name or "\\" in name:
        raise ValueError(f"{what} must be a file name in the manifest's folder, not {name!r}")
    return name


def _read(folder: Path, name: object, what: str) -> dict[str, Any]:
    """The JSON object in file ``name`` of ``folder``."""
    path = folder / _bare(name, what)
    try:
        loaded = cast(object, json.loads(path.read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as ex:
        raise ValueError(f"cannot read {what} {str(path)!r}: {ex}") from ex
    if isinstance(loaded, dict):
        return cast(dict[str, Any], loaded)
    raise ValueError(f"{what} {str(path)!r} is not a JSON object")


def expected(manifest_path: str | Path) -> dict[str, Any]:
    """
    What Unreal should hold after the export's import script runs, from ``manifest_path`` and the
    files it names (toon contract, physics, springs and events files), with no Unreal.

    :return: ``name``, ``kind``, ``destination`` (``/Game/<name>``), ``lods`` (each ``level``,
        ``triangles``, ``bounds``, ``morph_targets`` and ``screen_size``; None where the manifest
        does not say), ``bones``, ``sockets`` (by name: ``bone``, ``location``), ``materials``,
        ``collision`` (by shape), ``physics``, ``animations`` (by action: ``keys``,
        ``root_motion``, ``size`` (1), ``notifies``), ``lightmap`` and ``springs``: None where there is nothing
        to compare.
    :raises TypeError: For a ``manifest_path`` that is not a path.
    :raises ValueError: For a file that is not an export manifest, one not for UE5 or without its
        import script, a file it names outside its folder or unreadable, or a malformed one.
    """
    if not isinstance(cast(object, manifest_path), (str, Path)):  # MCP callers send any JSON type
        raise TypeError(f"manifest_path must be a path, not {type(manifest_path).__name__}")
    path = Path(manifest_path).expanduser()
    manifest = _read(path.parent, path.name, "the manifest")
    if manifest.get("format") != MANIFEST_FORMAT:
        raise ValueError(f"{str(path)!r} is not an export manifest ({MANIFEST_FORMAT})")
    if manifest.get("target") != "UE5":
        raise ValueError(f"the round-trip imports into Unreal: {str(path)!r} is an export for "
                         f"{manifest.get('target')!r}, not UE5")
    _ = _bare(manifest.get("script"), "the manifest's import script")
    try:
        return _expected(manifest, path.parent)
    except (KeyError, TypeError, IndexError, AttributeError, StopIteration) as ex:
        raise ValueError(f"{str(path)!r} is a malformed manifest ({type(ex).__name__}: {ex})") from ex


def _measure(entry: Mapping[str, Any]) -> dict[str, Any]:
    """A file entry's meshes together: their triangles and the union of their bounds."""
    meshes = cast(list[dict[str, Any]], entry.get("meshes") or [])
    bounds = None
    if meshes and all(m.get("bounds") for m in meshes):
        lows = [[float(v) for v in m["bounds"][0]] for m in meshes]
        highs = [[float(v) for v in m["bounds"][1]] for m in meshes]
        bounds = [[min(c) for c in zip(*lows, strict=True)], [max(c) for c in zip(*highs, strict=True)]]
    return {"triangles": sum(int(m["triangles"]) for m in meshes), "bounds": bounds}


def _instance(entry: Mapping[str, Any]) -> dict[str, Any]:
    """A toon contract entry's parameters as the instance should hold them."""
    flags = {str(k): bool(v) for k, v in cast(dict[str, Any], entry["flags"]).items()}
    return {"scalars": {str(k): float(v) for k, v in cast(dict[str, Any], entry["scalars"]).items()},
            "vectors": {str(k): [float(c) for c in v] for k, v in cast(dict[str, Any], entry["vectors"]).items()},
            "flags": flags,
            "textures": {str(k): Path(str(v["file"])).stem for k, v in cast(dict[str, Any], entry["textures"]).items()},
            "masked": flags.get("AlphaFromAttribute", False) or flags.get("AlphaFromBaseColor", False)}


def _unit(vector: Sequence[float]) -> list[float]:
    length = math.sqrt(sum(float(c) * float(c) for c in vector))
    return [float(c) / length for c in vector] if length > 0.0 else [float(c) for c in vector]


def _expected(manifest: Mapping[str, Any], folder: Path) -> dict[str, Any]:
    name, kind = str(manifest["name"]), str(manifest["kind"])
    files = cast(list[dict[str, Any]], manifest["files"])
    main = next(item for item in files if item["role"] == "mesh")
    lods: list[dict[str, Any]] = []
    for level in cast(list[dict[str, Any]], manifest.get("lods") or []):
        number = int(level["level"])
        entry = main if number == 0 else next(item for item in files
                                              if item["role"] == "lod" and int(item["level"]) == number)
        morphs = level.get("morph_targets")
        lods.append({"level": number, **_measure(entry),
                     "morph_targets": None if morphs is None else sorted(str(m) for m in morphs),
                     "screen_size": float(level["screen_size"])})
    if not lods:
        lods.append({"level": 0, **_measure(main), "morph_targets": None, "screen_size": None})
    bones = None
    if kind == "skeletal":
        held = cast(dict[str, Any], main.get("bones") or {"count": 0, "roots": []})
        if main.get("armature_node") == UE_ROOT:
            bones = {"count": int(held["count"]) + 1, "roots": [UE_ROOT]}
        else:
            bones = {"count": int(held["count"]), "roots": sorted(str(r) for r in held["roots"])}
    sockets = {str(s["name"]): {"bone": str(s.get("bone") or ""), "location": [float(v) for v in s["location"]]}
               for s in cast(list[dict[str, Any]], manifest.get("sockets") or [])}
    materials = None
    if manifest.get("toon"):
        contract = _read(folder, manifest["toon"], "the toon contract")
        primary = f"MI_{name}"
        instances = {primary: _instance(contract)}
        by_material: dict[str, str] = {}
        for material, entry in cast(dict[str, dict[str, Any]], contract.get("materials") or {}).items():
            instances.setdefault(str(entry["instance"]), _instance(entry))
            by_material[slot_key(material)] = str(entry["instance"])
        materials = {"primary": primary, "by_material": by_material, "instances": instances}
    collision: dict[str, int] | None = None
    if kind == "static":
        collision = dict[str, int].fromkeys(SHAPES, 0)
        for hull in cast(list[dict[str, Any]], manifest.get("collision") or []):
            if hull["kind"] not in collision:
                raise ValueError(f"collision {hull.get('name')!r} has kind {hull['kind']!r}, not one of {', '.join(SHAPES)}")
            collision[str(hull["kind"])] += 1
    physics = None
    if kind == "skeletal" and manifest.get("physics"):
        data = _read(folder, manifest["physics"], "the physics file")
        physics = {"bodies": [{"bone": str(b["bone"]), "shape": str(b["shape"])}
                              for b in cast(list[dict[str, Any]], data["bodies"])]}
    animations: dict[str, dict[str, Any]] = {}
    for animation in cast(list[dict[str, Any]], manifest.get("animations") or []):
        notifies: list[dict[str, Any]] = []
        if animation.get("events"):
            events = _read(folder, animation["events"], "an animation's events file")
            notifies = [*({"class": NOTIFY_CLASSES[0], "name": str(n["name"]), "time": float(n["time"]), "duration": 0.0}
                          for n in cast(list[dict[str, Any]], events["notifies"])),
                        *({"class": NOTIFY_CLASSES[1], "name": str(w["name"]), "time": float(w["time"]),
                           "duration": float(w["duration"])} for w in cast(list[dict[str, Any]], events["windows"]))]
            notifies.sort(key=lambda n: (n["time"], n["name"]))
        animations[str(animation["action"])] = {"keys": int(animation["frames"]),
                                                "root_motion": bool(animation.get("root_motion")),
                                                "size": 1.0, "notifies": notifies}
    lightmap: dict[str, Any] | None = None
    if kind == "static" and manifest.get("lightmap"):
        held_map = cast(dict[str, Any], manifest["lightmap"])
        lightmap = {"uv_index": int(held_map["uv_index"]), "resolution": int(held_map["resolution"]), "generated": []}
    springs = None
    if manifest.get("springs"):
        data = _read(folder, manifest["springs"], "the springs' file")
        if data.get("format") != "AGENT_UE":
            raise ValueError(f"the springs' file {manifest['springs']!r} is not in the AGENT_UE format")
        springs = {"asset": f"DA_{name}_Springs",
                   "springs": [{"name": str(s["name"]), "bones": [str(b) for b in s["bones"]],
                                "stiffness": float(s["stiffness"]), "drag": float(s["drag"]),
                                "gravity_power": float(s["gravity_power"]), "gravity_dir": _unit(s["gravity_dir"]),
                                "hit_radius": float(s["hit_radius"])} for s in cast(list[dict[str, Any]], data["springs"])],
                   "colliders": [{"bone": str(c["bone"]), "radius": float(c["radius"]),
                                  "head": [float(v) for v in c["head"]], "tail": [float(v) for v in c["tail"]]}
                                 for c in cast(list[dict[str, Any]], data["colliders"])]}
    return {"name": name, "kind": kind, "destination": f"/Game/{name}", "lods": lods, "bones": bones,
            "sockets": sockets, "materials": materials, "collision": collision, "physics": physics,
            "animations": animations, "lightmap": lightmap, "springs": springs}


def _close(got: object, want: float) -> bool:
    return (isinstance(got, (int, float)) and not isinstance(got, bool) and math.isfinite(float(got))
            and abs(float(got) - want) <= VALUE_TOLERANCE * max(1.0, abs(want)))


def _all_close(got: object, want: Sequence[float], tolerance: float | None = None) -> bool:
    if not isinstance(got, (list, tuple)) or len(cast(Sequence[object], got)) != len(want):
        return False
    values = cast(Sequence[object], got)
    if tolerance is None:
        return all(_close(g, w) for g, w in zip(values, want, strict=True))
    return all(isinstance(g, (int, float)) and abs(float(g) - w) <= tolerance for g, w in zip(values, want, strict=True))


def _ends(path: object, asset: str) -> bool:
    """Whether ``path`` is an object path of asset ``asset`` (``/Game/.../<asset>.<asset>``)."""
    return isinstance(path, str) and path.endswith(f"/{asset}.{asset}")


class _Verdict:
    """The mismatches and notes of one comparison."""

    def __init__(self) -> None:
        self.mismatches: list[dict[str, Any]] = []
        self.notes: list[dict[str, Any]] = []

    def differ(self, field: str, want: object, got: object) -> None:
        self.mismatches.append({"field": field, "expected": want, "got": got})


def compare(expected: Mapping[str, Any], got: Mapping[str, Any]) -> dict[str, Any]:
    """
    Compare ``expected`` (``expected``'s) with ``got`` (a readback, as ``roundtrip_ue.py`` writes
    it), field by field as the module's docstring says.

    :return: ``passed`` (no mismatches), ``mismatches`` (each ``field``, ``expected``, ``got``) and
        ``notes`` (differences the export does not promise away, each with ``note``).
    :raises ValueError: For a malformed readback.
    """
    verdict = _Verdict()
    try:
        _compare(expected, got, verdict)
    except (KeyError, TypeError, IndexError, AttributeError, ValueError) as ex:
        raise ValueError(f"the readback is malformed ({type(ex).__name__}: {ex})") from ex
    return {"passed": not verdict.mismatches, "mismatches": verdict.mismatches, "notes": verdict.notes}


def _compare(want: Mapping[str, Any], got: Mapping[str, Any], verdict: _Verdict) -> None:
    if got.get("kind") != want["kind"]:
        verdict.differ("kind", want["kind"], got.get("kind"))
        return
    _compare_lods(want, got, verdict)
    if want["bones"] is not None:
        held = cast(dict[str, Any], got.get("bones") or {})
        if held.get("count") != want["bones"]["count"]:
            verdict.differ("bones.count", want["bones"]["count"], held.get("count"))
        if sorted(cast(list[str], held.get("roots") or [])) != want["bones"]["roots"]:
            verdict.differ("bones.roots", want["bones"]["roots"], held.get("roots"))
    _compare_sockets(want, got, verdict)
    if want["materials"] is not None:
        _compare_materials(want["materials"], cast(dict[str, Any], got.get("materials") or {}), verdict)
    if want["collision"] is not None:
        held = cast(dict[str, Any], got.get("collision") or {})
        for shape in SHAPES:
            if held.get(shape) != want["collision"][shape]:
                verdict.differ(f"collision.{shape}", want["collision"][shape], held.get(shape))
    if want["physics"] is not None:
        _compare_physics(want["physics"], got, verdict)
    _compare_animations(want, got, verdict)
    if want["lightmap"] is not None:
        held = cast(dict[str, Any], got.get("lightmap") or {})
        for key in ("uv_index", "resolution", "generated"):
            if held.get(key) != want["lightmap"][key]:
                verdict.differ(f"lightmap.{key}", want["lightmap"][key], held.get(key))
    if want["springs"] is not None:
        _compare_springs(want["springs"], cast(dict[str, Any] | None, got.get("springs")), verdict)


def _compare_lods(want: Mapping[str, Any], got: Mapping[str, Any], verdict: _Verdict) -> None:
    levels = cast(list[dict[str, Any]], want["lods"])
    held_levels = cast(list[dict[str, Any]], got.get("lods") or [])
    if len(held_levels) != len(levels):
        verdict.differ("lods", len(levels), len(held_levels))
    for level, held in zip(levels, held_levels, strict=False):
        at = f"lods[{level['level']}]"
        if held.get("triangles") != level["triangles"]:
            verdict.differ(f"{at}.triangles", level["triangles"], held.get("triangles"))
        bounds = cast(list[list[float]] | None, level["bounds"])
        if bounds is not None:
            size = max(high - low for low, high in zip(bounds[0], bounds[1], strict=True))
            tolerance = PLACE_TOLERANCE + SIZE_TOLERANCE * size
            found = cast(object, held.get("bounds"))
            same = (isinstance(found, list) and len(cast(list[object], found)) == 2
                    and all(_all_close(f, b, tolerance) for f, b in zip(cast(list[object], found), bounds, strict=True)))
            if not same:
                verdict.differ(f"{at}.bounds", bounds, cast(object, held.get("bounds")))
        if level["morph_targets"] is not None and sorted(cast(list[str], held.get("morph_targets") or [])) != level["morph_targets"]:
            verdict.differ(f"{at}.morph_targets", level["morph_targets"], held.get("morph_targets"))
        if level["screen_size"] is not None and not _close(held.get("screen_size"), level["screen_size"]):
            verdict.differ(f"{at}.screen_size", level["screen_size"], held.get("screen_size"))


def _compare_sockets(want: Mapping[str, Any], got: Mapping[str, Any], verdict: _Verdict) -> None:
    wanted = cast(dict[str, dict[str, Any]], want["sockets"])
    held: dict[str, list[dict[str, Any]]] = {}
    for socket in cast(list[dict[str, Any]], got.get("sockets") or []):
        held.setdefault(str(socket["name"]), []).append(socket)
    for name, socket in wanted.items():
        found = held.get(name, [])
        if len(found) != 1:
            verdict.differ(f"sockets.{name}", socket, found or None)
            continue
        if str(found[0].get("bone") or "") != socket["bone"]:
            verdict.differ(f"sockets.{name}.bone", socket["bone"], found[0].get("bone"))
        if not _all_close(found[0].get("location"), socket["location"], PLACE_TOLERANCE):
            verdict.differ(f"sockets.{name}.location", socket["location"], found[0].get("location"))
    for name in sorted(set(held) - set(wanted)):
        verdict.differ(f"sockets.{name}", None, held[name])


def _compare_materials(want: Mapping[str, Any], held: Mapping[str, Any], verdict: _Verdict) -> None:
    slots = cast(list[dict[str, Any]], held.get("slots") or [])
    if not slots:
        verdict.differ("materials", "a material slot", slots)
    by_material = cast(dict[str, str], want["by_material"])
    for slot in slots:
        name = str(slot["slot"])
        instance = by_material.get(slot_key(name), str(want["primary"]))
        if not _ends(slot.get("material"), instance):
            verdict.differ(f"materials.{name}", instance, slot.get("material"))
        if not _ends(slot.get("overlay"), f"{instance}_Outline"):
            verdict.differ(f"materials.{name}.overlay", f"{instance}_Outline", slot.get("overlay"))
    made = cast(dict[str, dict[str, Any]], held.get("instances") or {})
    for instance, spec in cast(dict[str, dict[str, Any]], want["instances"]).items():
        found = made.get(instance)
        at = f"materials.{instance}"
        if found is None:
            verdict.differ(at, "a material instance", None)
            continue
        if not _ends(found.get("parent"), TOON_MASTER):
            verdict.differ(f"{at}.parent", TOON_MASTER, found.get("parent"))
        scalars = cast(dict[str, Any], found.get("scalars") or {})
        for key, value in cast(dict[str, float], spec["scalars"]).items():
            if not _close(scalars.get(key), value):
                verdict.differ(f"{at}.{key}", value, scalars.get(key))
        vectors = cast(dict[str, Any], found.get("vectors") or {})
        for key, vector in cast(dict[str, list[float]], spec["vectors"]).items():
            if not _all_close(vectors.get(key), vector):
                verdict.differ(f"{at}.{key}", vector, vectors.get(key))
        flags = cast(dict[str, Any], found.get("flags") or {})
        for key, flag in cast(dict[str, bool], spec["flags"]).items():
            if flags.get(key) is not flag:
                verdict.differ(f"{at}.{key}", flag, flags.get(key))
        textures = cast(dict[str, Any], found.get("textures") or {})
        for key, stem in cast(dict[str, str], spec["textures"]).items():
            if not _ends(textures.get(key), stem):
                verdict.differ(f"{at}.{key}", stem, textures.get(key))
        if found.get("masked") is not spec["masked"]:
            verdict.differ(f"{at}.masked", spec["masked"], found.get("masked"))


def _shape_of(shapes: Mapping[str, Any]) -> str:
    """A body's shapes as one word when it has one (``CAPSULE``), else ``CAPSULE+BOX``-like."""
    parts = [kind for kind in SHAPES for _ in range(int(shapes.get(kind) or 0))]
    return "+".join(parts) if parts else "NONE"


def _compare_physics(want: Mapping[str, Any], got: Mapping[str, Any], verdict: _Verdict) -> None:
    held = cast(dict[str, Any], got.get("physics") or {})
    if not held.get("asset"):
        verdict.differ("physics.asset", "a physics asset", held.get("asset"))
    names = set(cast(list[str], cast(dict[str, Any], got.get("bones") or {}).get("names") or []))
    bodies = cast(list[dict[str, str]], want["bodies"])
    needed = sorted({b["bone"] for b in bodies})
    if any(bone not in names for bone in needed):
        verdict.differ("physics.bones", needed, sorted(bone for bone in needed if bone in names))
    ours = sorted([b["bone"], b["shape"]] for b in bodies)
    theirs = sorted([str(b["bone"]), _shape_of(cast(dict[str, Any], b["shapes"]))]
                    for b in cast(list[dict[str, Any]], held.get("bodies") or []))
    if ours != theirs:
        verdict.notes.append({"field": "physics.bodies", "expected": ours, "got": theirs,
                              "note": "Unreal 5.9's Python cannot shape physics bodies: the import keeps the physics "
                                      "asset Unreal makes, and the physics JSON holds the ragdoll for a C++ or "
                                      "editor-utility importer"})


def _compare_animations(want: Mapping[str, Any], got: Mapping[str, Any], verdict: _Verdict) -> None:
    held_all = cast(dict[str, dict[str, Any]], got.get("animations") or {})
    for action, animation in cast(dict[str, dict[str, Any]], want["animations"]).items():
        held = held_all.get(action)
        at = f"animations.{action}"
        if held is None or held.get("missing"):
            verdict.differ(at, "an animation sequence", held)
            continue
        if held.get("keys") != animation["keys"]:
            verdict.differ(f"{at}.keys", animation["keys"], held.get("keys"))
        if bool(held.get("root_motion")) is not animation["root_motion"]:
            verdict.differ(f"{at}.root_motion", animation["root_motion"], held.get("root_motion"))
        size = held.get("size")
        if not (isinstance(size, (int, float)) and not isinstance(size, bool) and math.isfinite(float(size))
                and abs(float(size) - animation["size"]) <= POSE_SIZE_TOLERANCE):
            verdict.differ(f"{at}.size", animation["size"], size)
        notifies = cast(list[dict[str, Any]], animation["notifies"])
        found = cast(list[dict[str, Any]], held.get("notifies") or [])
        same = len(found) == len(notifies) and all(
            f.get("class") == n["class"] and f.get("name") == n["name"]
            and _all_close([f.get("time"), f.get("duration")], [n["time"], n["duration"]], EVENT_TOLERANCE)
            for f, n in zip(found, notifies, strict=True))
        if not same:
            verdict.differ(f"{at}.notifies", notifies, found)


def _compare_springs(want: Mapping[str, Any], held: Mapping[str, Any] | None, verdict: _Verdict) -> None:
    asset = str(want["asset"])
    if not held or not _ends(held.get("asset"), asset):
        verdict.differ("springs", asset, None if not held else held.get("asset"))
        return
    chains = {str(c["name"]): c for c in cast(list[dict[str, Any]], held.get("springs") or [])}
    wanted = cast(list[dict[str, Any]], want["springs"])
    for spring in wanted:
        name = str(spring["name"])
        found = chains.get(name)
        if found is None:
            verdict.differ(f"springs.{name}", spring, None)
            continue
        if [str(b) for b in cast(list[object], found.get("bones") or [])] != spring["bones"]:
            verdict.differ(f"springs.{name}.bones", spring["bones"], found.get("bones"))
        for key in ("stiffness", "drag", "gravity_power", "hit_radius"):
            if not _close(found.get(key), float(spring[key])):
                verdict.differ(f"springs.{name}.{key}", spring[key], found.get(key))
        if not _all_close(found.get("gravity_dir"), spring["gravity_dir"]):
            verdict.differ(f"springs.{name}.gravity_dir", spring["gravity_dir"], found.get("gravity_dir"))
    for name in sorted(set(chains) - {str(s["name"]) for s in wanted}):
        verdict.differ(f"springs.{name}", None, chains[name])
    colliders = cast(list[dict[str, Any]], want["colliders"])
    found_colliders = cast(list[dict[str, Any]], held.get("colliders") or [])
    same = len(found_colliders) == len(colliders) and all(
        str(f.get("bone")) == c["bone"] and _close(f.get("radius"), c["radius"])
        and _all_close(f.get("head"), c["head"]) and _all_close(f.get("tail"), c["tail"])
        for f, c in zip(found_colliders, colliders, strict=True))
    if not same:
        verdict.differ("springs.colliders", colliders, found_colliders)


def _build(project_file: Path) -> None:
    """Build the project's copy of the plugin (UBT does nothing when it is up to date)."""
    for attempt in (1, 2):
        try:
            built = ue.build_plugins(project_file)
        except RuntimeError:
            # The first build after the plugin's sources change regenerates UBT's makefile, and
            # that dry run lists engine actions the build does not run (the gap list 5 ledger,
            # Task 111): one more dry run, still refused if it lists them again.
            if attempt == 2:
                raise
            continue
        if built.returncode != 0:
            raise RuntimeError(f"the {PLUGIN} plugin did not build (exit code {built.returncode}, see {built.log})")
        return


def _picture(manifest: Mapping[str, Any], folder: Path, shot: object) -> str | None:
    """Unreal's front screenshot beside Blender's view of the export's objects on a
    ``snapshot.sheet``, when this runs inside Blender with them in the open file; the screenshot
    alone otherwise; None without one."""
    if not isinstance(shot, str) or not Path(shot).is_file():
        return None
    try:
        import bpy
        from agent import snapshot
    except ImportError:  # outside Blender: there is nothing to draw beside it
        return shot
    names = [str(m["object"]) for item in cast(list[dict[str, Any]], manifest["files"]) if item["role"] == "mesh"
             for m in cast(list[dict[str, Any]], item.get("meshes") or [])]
    if not names or any(bpy.data.objects.get(n) is None for n in names):
        return shot
    toon = bool(manifest.get("toon"))
    panel: dict[str, Any] = {"objects": names, "mode": "TOON" if toon else "CLAY",
                             "label": f"Blender {'TOON' if toon else 'CLAY'}"}
    if toon:
        panel["light"] = (LIGHT[0], -LIGHT[1], LIGHT[2])
    made = snapshot.sheet([panel, {"image": shot, "label": "Unreal"}], columns=2, size=512,
                          title=f"{manifest['name']}: Blender and Unreal", filepath=str(folder / SHEET_FILE))
    return str(made["filepath"])


def run(manifest_path: str, *, project: Path | None = None, render: bool = False) -> dict[str, Any]:
    """
    Import the UE5 export at ``manifest_path`` into Unreal with its own script and read back what
    the engine holds (``roundtrip_ue.py``), in one headless run; write it to ``roundtrip.json``
    beside the manifest, with the verdict; compare it with ``expected``. A run that raises leaves
    the readback and pictures beside the manifest as they were.

    A toon export runs with a renderer (offscreen), as its masters compile only with one; when
    the project lacks them, the run builds them first (``build_toon_master.py``).

    :param project: The Unreal project's folder; None: ``DEFAULT_PROJECT``.
    :param render: Also take a front screenshot (HighResShot, after the shaders compile) and,
        when this runs inside Blender with the export's objects in the open file, place it beside
        Blender's view of them (TOON for a toon export) on a ``snapshot.sheet``.
    :return: ``passed``, ``mismatches`` (each ``field``, ``expected``, ``got``), ``notes``,
        ``render`` (the sheet's or screenshot's path; None without a render or an offscreen
        device), ``path`` (``roundtrip.json``) and ``log`` (the editor's).
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: As ``expected``.
    :raises RuntimeError: If the engine's own Zen server is not running, the plugin does not
        build, or the editor reads nothing back.
    """
    if not isinstance(cast(object, render), bool):  # MCP callers send any JSON type
        raise TypeError(f"render must be true or false, not {render!r}")
    if project is not None and not isinstance(cast(object, project), (str, Path)):
        raise TypeError(f"project must be a folder, not {type(project).__name__}")
    want = expected(manifest_path)
    path = Path(manifest_path).expanduser().resolve()
    manifest = _read(path.parent, path.name, "the manifest")
    folder = path.parent
    project_file = ue.make_project(Path(project or DEFAULT_PROJECT).expanduser(), plugins=(PLUGIN,))
    _build(project_file)
    out = folder / ROUNDTRIP_FILE
    # The editor writes into a scratch folder, so a run that fails leaves the last readback and
    # pictures beside the manifest as they were; only a finished run replaces them.
    scratch = Path(tempfile.mkdtemp(prefix="agent_roundtrip_"))
    try:
        read = scratch / ROUNDTRIP_FILE
        args = {"script": str(folder / str(manifest["script"])), "manifest": str(path), "out": str(read)}
        if render:
            args.update(shot=str(scratch / SHOT_FILE), light=",".join(str(v) for v in LIGHT))
        editor = ue.run_script(project_file, HERE / "roundtrip_ue.py", args=args,
                               render=render or bool(manifest.get("toon")))
        if not read.is_file():
            raise RuntimeError(f"Unreal read nothing back (exit code {editor.returncode}, log {editor.log}): "
                               f"{'; '.join(editor.errors[:3])}")
        got = _read(scratch, read.name, "the readback")
        if got.get("error"):
            raise RuntimeError(f"the round-trip failed in Unreal: {got['error']} (log {editor.log})")
        verdict = compare(want, got)
        shot = cast(dict[str, Any] | None, got.get("render"))
        picture = _picture(manifest, scratch, (shot or {}).get("file")) if render else None
        if render:
            for name in (SHOT_FILE, SHEET_FILE):  # this run's pictures, or none
                made = scratch / name
                if made.is_file():
                    _ = shutil.move(made, folder / name)
                else:
                    (folder / name).unlink(missing_ok=True)
            picture = str(folder / Path(picture).name) if picture else None
            if shot and shot.get("file") and (folder / SHOT_FILE).is_file():
                shot = {**shot, "file": str(folder / SHOT_FILE)}  # not the scratch folder's
        # "shot" keeps what the editor said about its screenshot ("no offscreen device"), "render" the picture.
        record = {**got, **verdict, "expected": want, "shot": shot, "render": picture}
        _ = out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return {**verdict, "render": picture, "path": str(out), "log": str(editor.log)}
