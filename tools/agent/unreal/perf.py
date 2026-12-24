# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Performance budgets per tier (gap list 6, G62): a UE5 export imported into Unreal Editor 5.9 and
measured headless, judged against its tier's budgets (``budgets.json`` beside this file) in a
report that reads like ``agent.style.check``'s: ``passed``, then each check's ``name``,
``passed``, ``value`` and ``limit``.

``report`` runs ``perf_ue.py`` in one editor run (the export's own import script first) and
judges what it reads with ``evaluate``, which needs no Unreal. Blender-free: it runs from any
Python 3.11+ with numpy. The editor runs as ``ue.run_script`` runs it: sandboxed, on the engine's
own Zen server (which must already run), alone (it takes 10-20 GB), with a renderer (offscreen),
as materials compile only with one. ``report`` holds the GPU (``agent_labels.gpu.lock("unreal")``)
for the run, first asking the critic worker to unload its models, as ``gym.run`` does.

What is measured (the gap list 6 decisions document, Task 156's discovery, says which values
5.9's Python reaches):

- ``levels``: each LOD's triangles, sections and draw calls, from ``AgentReadbackLibrary.get_levels``
  (the sections the engine draws, each on its slot as the renderer resolves it): one draw per
  section, and one more for each section an overlay material (its slot's, or a skeletal mesh's
  own) draws again. The base pass only: shadow, depth and velocity passes are not counted.
- ``dropped_overlays``: the overlays Unreal's renderer drops, not counted above nor among the
  materials: a skeletal mesh's overlay without the skeletal mesh usage (``perf_ue.py`` reads the
  usage the material carries, before an actor of the mesh is placed). A cooked game never draws
  one; the editor sets the usage itself where the material lets it, and asks for the material to
  be saved. The outline it was for will not show. A slot whose overlay is dropped is drawn again
  by the mesh's own, if that one is kept.
- ``materials``: every material a slot or overlay draws with, once each: the most pixel and
  vertex shader instructions over its representative shaders, its samplers and the texture
  samples its pixel shader takes, as the material translator estimates them
  (``MaterialEditingLibrary.get_statistics``). Neither of the last two is budgeted, and each is
  as Unreal gives it: 5.9 on this Linux editor gave 0 samplers for every material measured, and
  its estimate counts Sample expressions only, not a Custom node's samples (the toon master
  samples in Custom nodes, so its instances read 0; the gap list 6 validation, Task 156).
- ``texture_memory_mb``: the textures those materials use, every mip
  (``AgentReadbackLibrary.get_texture_memory``), in MiB (2^20 bytes). Textures outside the
  export's own folder (the engine's, the toon masters' defaults) are listed as ``shared`` and not
  counted: every asset that uses them pays for them once. A virtual texture counts its whole size
  (Unreal's own count gives it 0, its pages being in a shared pool).
- ``nanite``: whether the mesh's Nanite settings enable it.
- ``hlod``: an actor of the mesh placed in the editor's world (and removed): whether Unreal's
  HLOD builds take it (``included``, ``AgentReadbackLibrary.is_hlod_relevant``: never a skinned
  mesh) and its HLOD layer (``layer``; None: the world's default). Reported, not budgeted.

The checks (``budgets.json`` per tier; ``budgets`` overrides any of them for one report):

- ``draw_calls``: LOD 0's, at most.
- ``pixel_instructions``: the most of any material's, at most.
- ``texture_memory_mb``: at most.
- ``nanite``, where the tier's ``nanite_on_skinned`` is false: a skeletal mesh has Nanite off.

A value Unreal could not measure fails its check: none at all, or a 0 that cannot be true (pixel
instructions, an own texture's bytes, a LOD 0 with no section drawn), Unreal's answer when it
lacks a shader map or a texture size; so does a section on a slot the mesh does not list.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import gym  # beside this file; it puts scripts/modules (agent_labels) on the path
import roundtrip  # beside this file
import ue  # beside this file
from agent_labels import gpu  # scripts/modules

__all__ = ("BUDGETS_FILE", "BUDGET_KEYS", "PERF_FILE", "PERF_FORMAT", "TIERS", "evaluate", "load_budgets", "report")

#: The record ``perf_ue.py`` writes.
PERF_FORMAT = "AGENT_PERF"
#: The report ``report`` writes beside the manifest.
PERF_FILE = "perf.json"
#: The budgets per tier.
BUDGETS_FILE = HERE / "budgets.json"
#: The asset tiers (``agent.gate.TIERS``): ``T1`` heroes, ``T2`` set pieces, ``T3`` filler.
TIERS: tuple[str, ...] = ("T1", "T2", "T3")
#: Each budget and the kind of value it takes: a count (draw calls, instructions), MiB, or
#: whether Nanite may be on for a skinned mesh.
BUDGET_KEYS: dict[str, str] = {"draw_calls": "count", "pixel_instructions": "count", "texture_memory_mb": "size",
                               "nanite_on_skinned": "flag"}
#: What an export's manifest says it is (``agent.export.MANIFEST_FORMAT``).
MANIFEST_FORMAT = "agent.export/1"
#: Bytes in a MiB.
MIB = 1 << 20


def _budget(key: str, value: object, what: str) -> float | int | bool:
    """``value`` as budget ``key`` takes it; ``what`` names it in a refusal."""
    if BUDGET_KEYS[key] == "flag":
        if not isinstance(value, bool):
            raise TypeError(f"{what} must be true or false, not {value!r}")
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{what} must be a number, not {value!r}")
    if not math.isfinite(float(value)) or value < 0:
        raise ValueError(f"{what} must be a finite number of at least 0, not {value!r}")
    return value


def load_budgets(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """
    The budgets per tier, as ``budgets.json`` holds them.

    :param path: The file; None: ``BUDGETS_FILE``.
    :return: Per tier in ``TIERS``, each budget it sets (``BUDGET_KEYS``).
    :raises ValueError: If the file cannot be read or holds no JSON, lacks a tier, or holds an
        unknown budget or a bad value.
    :raises TypeError: For a value of the wrong type.
    """
    file = Path(path).expanduser() if path is not None else BUDGETS_FILE
    try:
        data = cast(object, json.loads(file.read_text(encoding="utf-8")))
    except (OSError, ValueError) as ex:  # missing, a folder, unreadable, not UTF-8, not JSON
        raise ValueError(f"{file}: no budgets could be read: {type(ex).__name__}: {ex}") from ex
    if not isinstance(data, dict):
        raise TypeError(f"{file} must map tiers to budgets, not hold {type(data).__name__}")
    tiers = cast(dict[object, object], data)
    budgets: dict[str, dict[str, Any]] = {}
    for tier in TIERS:
        given = tiers.get(tier)
        if given is None:
            raise ValueError(f"{file} has no budgets for {tier}")
        if not isinstance(given, dict):
            raise TypeError(f"{file}: {tier} must map budgets to values, not hold {type(given).__name__}")
        budgets[tier] = {}
        for key, value in cast(dict[object, object], given).items():
            if not isinstance(key, str) or key not in BUDGET_KEYS:
                raise ValueError(f"{file}: {tier} has {key!r}, which is no budget; budgets: {', '.join(BUDGET_KEYS)}")
            budgets[tier][key] = _budget(key, value, f"{file}: {tier}'s {key}")
    return budgets


def _limits(tier: object, budgets: object) -> dict[str, Any]:
    """``tier``'s budgets from ``budgets.json``, with ``budgets``' values in place of those it names."""
    if not isinstance(tier, str):
        raise TypeError(f"tier must be one of {', '.join(TIERS)}, not {tier!r}")
    if tier not in TIERS:
        raise ValueError(f"tier must be one of {', '.join(TIERS)}, not {tier!r}")
    limits = dict(load_budgets()[tier])
    if budgets is None:
        return limits
    if not isinstance(budgets, Mapping):
        raise TypeError(f"budgets must map budget names to values, or be None, not {type(budgets).__name__}")
    for key, value in cast(Mapping[object, object], budgets).items():
        if not isinstance(key, str) or key not in BUDGET_KEYS:
            raise ValueError(f"budgets: {key!r} is no budget; budgets: {', '.join(BUDGET_KEYS)}")
        limits[key] = _budget(key, value, f"budgets[{key!r}]")
    return limits


def _count(value: object, least: int = 0) -> int | None:
    """A whole number Unreal measured, at least ``least``; None for one it could not (Unreal gives 0
    for a shader map it lacks or a texture size it could not work out, so a count that cannot be
    0 is read from 1)."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= least else None


def _levels(readback: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Each level's triangles, sections and draw calls (module notes). The draw calls are None for
    a level with no section drawn or a section on a slot the mesh does not list: whether an
    overlay draws it again is then unknown."""
    slots = cast(list[dict[str, Any]], readback.get("slots") or [])
    redrawn = [slot.get("overlay") is not None and not slot.get("overlay_dropped") for slot in slots]
    every = readback.get("mesh_overlay") is not None and not readback.get("mesh_overlay_dropped")
    levels: list[dict[str, Any]] = []
    for level in cast(list[dict[str, Any]], readback.get("levels") or []):
        used = [int(s) for s in cast(list[int], level.get("slots") or [])]
        known = bool(used) and all(0 <= s < len(redrawn) for s in used)
        again = sum(1 for s in used if known and (every or redrawn[s]))
        levels.append({"lod": int(level["lod"]), "triangles": _count(level.get("triangles")), "sections": len(used),
                       "draw_calls": len(used) + again if known else None})
    return levels


def _dropped(readback: Mapping[str, Any]) -> list[str]:
    """The overlays Unreal drops (module notes), each once: the slots', then the mesh's own."""
    slots = cast(list[dict[str, Any]], readback.get("slots") or [])
    paths = [str(slot["overlay"]) for slot in slots if slot.get("overlay") is not None and slot.get("overlay_dropped")]
    if readback.get("mesh_overlay") is not None and readback.get("mesh_overlay_dropped"):
        paths.append(str(readback["mesh_overlay"]))
    return list(dict.fromkeys(paths))


def _texture_memory(textures: Sequence[Mapping[str, Any]] | None) -> float | None:
    """The export's own textures' memory in MiB, to 3 places; None if any went unmeasured (no
    size, or 0 bytes: Unreal's answer for an error), or if no textures were listed at all."""
    if textures is None:
        return None
    own = [_count(texture.get("bytes"), least=1) for texture in textures if not texture.get("shared")]
    if any(size is None for size in own):
        return None
    return round(sum(cast(list[int], own)) / MIB, 3)


def _check(name: str, value: object, limit: object, passed: bool) -> dict[str, Any]:
    return {"name": name, "passed": passed, "value": value, "limit": limit}


def evaluate(readback: Mapping[str, Any], *, tier: str, budgets: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """
    Judge ``perf_ue.py``'s record of an export against ``tier``'s budgets (module notes), without
    Unreal.

    :param readback: ``perf_ue.py``'s record (format ``PERF_FORMAT``).
    :param tier: One of ``TIERS``.
    :param budgets: Budgets (``BUDGET_KEYS``) in place of the tier's; None: the tier's.
    :return: ``passed`` (every check passed), ``tier``, ``kind``, ``levels`` (each ``lod``,
        ``triangles``, ``sections``, ``draw_calls``), ``materials`` (each ``name``,
        ``pixel_instructions``, ``vertex_instructions``, ``samplers``, ``texture_samples``; None
        where Unreal could not measure one), ``dropped_overlays`` (the overlays Unreal drops,
        module notes), ``texture_memory_mb``, ``textures`` (each ``path``, ``mb``, ``shared``),
        ``nanite``, ``hlod`` and ``checks`` (each ``name``, ``passed``, ``value``, ``limit``).
    :raises TypeError: For a readback that is no mapping, or a tier or budget of the wrong type.
    :raises ValueError: For a readback that is not ``perf_ue.py``'s (another format, or a value
        missing or of the wrong kind), an unknown tier or budget, or a budget under 0.
    :raises RuntimeError: For a readback that carries Unreal's error.
    """
    limits = _limits(tier, budgets)
    if not isinstance(cast(object, readback), Mapping):
        raise TypeError(f"readback must be perf_ue.py's record (a mapping), not {type(readback).__name__}")
    if readback.get("format") != PERF_FORMAT:
        raise ValueError(f"readback is not perf_ue.py's record: its format is {readback.get('format')!r}, "
                         f"not {PERF_FORMAT!r}")
    if readback.get("error"):
        raise RuntimeError(f"the performance readback failed in Unreal: {readback['error']}")
    try:
        levels = _levels(readback)
        materials = [{"name": str(m["name"]), "pixel_instructions": _count(m.get("pixel_instructions"), least=1),
                      "vertex_instructions": _count(m.get("vertex_instructions"), least=1),
                      "samplers": _count(m.get("samplers")),
                      "texture_samples": _count(m.get("texture_samples"))}
                     for m in cast(list[dict[str, Any]], readback.get("materials") or [])]
        listed = cast(list[dict[str, Any]] | None, readback.get("textures"))
        memory = _texture_memory(listed)
        textures = [{"path": t.get("path"), "mb": None if _count(t.get("bytes")) is None
                     else round(int(t["bytes"]) / MIB, 3), "shared": bool(t.get("shared"))} for t in listed or []]
        dropped = _dropped(readback)
    except (AttributeError, KeyError, TypeError, ValueError) as ex:  # a value missing, or of the wrong kind
        raise ValueError(f"readback is not perf_ue.py's record: {type(ex).__name__}: {ex}") from ex
    nanite = readback.get("nanite")
    kind = str(readback.get("kind"))
    draw_calls = levels[0]["draw_calls"] if levels else None
    pixels = [m["pixel_instructions"] for m in materials]
    most = None if not pixels or any(p is None for p in pixels) else max(cast(list[int], pixels))
    checks = [
        _check("draw_calls", draw_calls, limits["draw_calls"],
               draw_calls is not None and draw_calls <= limits["draw_calls"]),
        _check("pixel_instructions", most, limits["pixel_instructions"],
               most is not None and most <= limits["pixel_instructions"]),
        _check("texture_memory_mb", memory, limits["texture_memory_mb"],
               memory is not None and memory <= limits["texture_memory_mb"]),
    ]
    if limits.get("nanite_on_skinned") is False and kind == "skeletal":
        checks.append(_check("nanite", nanite, False, nanite is False))
    return {"passed": all(c["passed"] for c in checks), "tier": tier, "kind": kind, "levels": levels,
            "materials": materials, "dropped_overlays": dropped, "texture_memory_mb": memory, "textures": textures,
            "nanite": nanite, "hlod": readback.get("hlod"), "checks": checks}


def _manifest(manifest_path: object) -> tuple[Path, dict[str, Any]]:
    """The manifest's path and contents, refused unless it is a UE5 export's."""
    if not isinstance(manifest_path, (str, Path)):
        raise TypeError(f"manifest_path must be a path, not {type(manifest_path).__name__}")
    path = Path(manifest_path).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"manifest_path: no file at {path}")
    try:
        data = cast(object, json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError) as ex:  # unreadable, not UTF-8, not JSON
        raise ValueError(f"manifest_path: {path} could not be read as JSON: {type(ex).__name__}: {ex}") from ex
    if not isinstance(data, dict):
        raise TypeError(f"manifest_path: {path} holds {type(data).__name__}, not an export manifest")
    manifest = cast(dict[str, Any], data)
    if manifest.get("format") != MANIFEST_FORMAT or manifest.get("target") != "UE5":
        raise ValueError(f"manifest_path: {path} is no UE5 export's manifest ({MANIFEST_FORMAT})")
    if manifest.get("kind") not in ("static", "skeletal") or not isinstance(manifest.get("script"), str):
        raise ValueError(f"manifest_path: {path} names no static or skeletal mesh and import script")
    return path, manifest


def report(manifest_path: str, *, tier: str, budgets: Mapping[str, Any] | None = None,
           project: str | Path | None = None) -> dict[str, Any]:
    """
    Import the UE5 export at ``manifest_path`` into Unreal with its own script, measure what its
    mesh costs to draw (``perf_ue.py``) in one headless run with a renderer, and judge it against
    ``tier``'s budgets (``evaluate``); write it all to ``perf.json`` beside the manifest. Arguments
    are refused before Unreal starts; a run that fails leaves ``perf.json`` as it was.

    :param manifest_path: The export's ``manifest.json``.
    :param tier: One of ``TIERS``.
    :param budgets: Budgets (``BUDGET_KEYS``) in place of the tier's; None: the tier's.
    :param project: The Unreal project's folder; None: ``roundtrip.DEFAULT_PROJECT``.
    :return: ``evaluate``'s report, with ``path`` (``perf.json``) and ``log`` (the editor's).
    :raises TypeError: For arguments of the wrong type, or a manifest that holds no JSON object.
    :raises ValueError: For a file that is no UE5 export's manifest (or no JSON), an unknown tier
        or budget.
    :raises RuntimeError: If the engine's own Zen server is not running, the plugin does not
        build, or Unreal reads nothing back (or no JSON) or fails.
    """
    limits = _limits(tier, budgets)
    if project is not None and not isinstance(cast(object, project), (str, Path)):
        raise TypeError(f"project must be a folder, not {type(project).__name__}")
    path, manifest = _manifest(manifest_path)
    folder = path.parent
    out = folder / PERF_FILE
    scratch = Path(tempfile.mkdtemp(prefix="agent_perf_"))
    try:
        read = scratch / PERF_FILE
        with gpu.lock("unreal"):
            gym._unload_critic()  # pyright: ignore[reportPrivateUsage]  (the gym's courtesy to the critic, the same worker)
            project_file = ue.make_project(Path(project or roundtrip.DEFAULT_PROJECT).expanduser(),
                                           plugins=(roundtrip.PLUGIN,))
            gym._build(project_file)  # pyright: ignore[reportPrivateUsage]  (the same plugin, the same retry)
            args = {"script": str(folder / str(manifest["script"])), "manifest": str(path), "out": str(read)}
            editor = ue.run_script(project_file, HERE / "perf_ue.py", args=args, render=True)
        if not read.is_file():
            raise RuntimeError(f"Unreal read nothing back (exit code {editor.returncode}, log {editor.log}): "
                               f"{'; '.join(editor.errors[:3])}")
        try:
            got = cast(object, json.loads(read.read_text(encoding="utf-8")))
        except (OSError, ValueError) as ex:  # a readback cut short, or not UTF-8
            raise RuntimeError(f"Unreal's readback is not JSON (exit code {editor.returncode}, log {editor.log}): "
                               f"{type(ex).__name__}: {ex}") from ex
        record = cast(dict[str, Any], got) if isinstance(got, dict) else {"error": f"it wrote {type(got).__name__}"}
        if record.get("error"):
            raise RuntimeError(f"the performance readback failed in Unreal: {record['error']} (log {editor.log})")
        verdict = evaluate(record, tier=tier, budgets=budgets)
        _ = out.write_text(json.dumps({**verdict, "budgets": limits, "readback": record, "log": str(editor.log)},
                                      indent=1) + "\n", encoding="utf-8")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return {**verdict, "path": str(out), "log": str(editor.log)}
