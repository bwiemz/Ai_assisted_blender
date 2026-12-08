# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Effects in Unreal (gap list 6, G66): Niagara systems made in Unreal Editor 5.9 from BlenderAgent's
effect files, shot at a few times and judged, in a report that reads like ``perf.report``'s:
``passed``, then each check's ``name``, ``passed``, ``value`` and ``limit``.

``build(kind, manifest)`` makes ``NS_<name>`` of one of ``KINDS``:

- ``VAT``: a UE5 export of an ``agent.vfx.export_vat`` mesh (``export_asset(..., vat=True)``:
  its ``manifest.json``, the ``AGENT_VAT`` file it names and the two EXRs). Its import script
  makes the static mesh; the EXRs come in as float textures, point-sampled with no mips
  (``T_<stem>_VATPos`` and ``_VATNrm``), and ``MI_<name>_VAT``, an instance of ``VAT_MASTER``
  (``build_toon_master.py``), plays them: its frame count, layout, index UV channel and the
  matrices taking the textures' offsets and normals into Unreal's axes and units, from the file.
  The system: one particle at the system's origin for the VAT's length (``frame_count / fps``),
  the emitter looping that length, its bounds fixed to the box the VAT reaches (the mesh at rest
  grown by its offsets' box: bounds from the mesh at rest would let Unreal cull it as the offsets
  carry it out of them), drawn by a mesh renderer of the mesh (``find_mesh``: the static mesh named
  after the export's FBX file) with the instance; the material picks the frame from the particle's
  age, so the VAT plays again each loop.
- ``FLIPBOOK``: ``agent.vfx.render_flipbook``'s ``<sheet>.flipbook.json`` and its sheet. The
  sheet comes in as ``T_<name>_Flipbook`` (no mips: a cell's edge must not bleed into its
  neighbour's), ``MI_<name>_Flipbook`` is an instance of ``FLIPBOOK_MASTER`` on it, and the
  system one sprite ``SPRITE_SIZE`` cm a side for the sheet's ``seconds``, its sub-image grid the
  sheet's columns and rows, playing the cells in order over its life.
- ``TRAIL``: ``agent.motion.combat.export_trail``'s file. One ribbon of the whole sweep, a
  particle a point, born together and living the trail's length (its points over its frame rate),
  the emitter looping once that length: point ``k`` is at the middle of the blade's base and tip
  on the file's frame ``k``, as wide as they are apart and facing along them, read from array
  data interfaces holding the file's points (Niagara's ``Select ... From Array`` dynamic inputs,
  indexed by the particle's place in its burst, which is also the template's link order). Its
  material is ``RIBBON_MATERIAL``, its U running from the newest point to the oldest, so the
  trail is brightest at the blade and fades out behind it.

Each system is built from one of Niagara's own emitter templates (``TEMPLATES``) through the
plugin's ``UAgentFxLibrary`` (Unreal's Python can make an empty system, but not edit its
emitters: the gap list 6 decisions document, Task 161). ``NS_<name>`` is made afresh each run:
the last one is deleted first, and the new one is saved only once it compiles with no error, so a
failed build leaves no ``NS_<name>``. A VAT's system is in its mesh's folder (the import
script's), the others in ``FX_FOLDER/<name>``.

Then the system is shot at ``SHOTS`` times (``plan``'s ``times``; a VAT of fewer than three frames
shows a frame more than once), its age set to each (in steps of ``plan``'s ``seek``: at most
``SEEK`` and a quarter of the effect's frame; an effect lasts at most ``MAX_SECONDS``), from one
view (``VIEW``) with an orthographic camera framing it (``plan``'s ``framing``), under a lighting
preset, as ``gym.run`` shoots: the VAT's also as a mask (its instance's ``Mask`` at 1: unlit
white on black). Inside Blender, with the file the VAT came from open, each mask is compared with
Blender's drawing of ``agent.vfx.decode_vat``'s positions at the same frame: the silhouettes' IoU
must be at least ``VAT_IOU``.

The checks: ``built`` (a system of the planned kind, named and placed as planned, and no error in
Unreal); ``readback`` (Unreal read the system back with no error); ``compiled`` (Niagara compiled
the system's scripts, at least one, up to date, with no error); ``emitter`` (one, by the kind's
name, enabled); ``renderer`` (one, of the kind's class); for a VAT ``mesh`` and ``material`` (the
renderer draws the imported mesh, by the plan's name, with the instance, by its name, in the
mesh's folder), ``parameters`` (the instance's parent, values and textures as planned) and
``bounds`` (the emitter's bounds fixed to the planned box); for a flipbook ``material`` (in the
plan's folder) and ``parameters`` likewise and ``sub_images`` (the renderer's grid, the sheet's
columns and rows); for a trail ``points`` (each of its three arrays holds every point);
``inputs`` (every module input the plan sets reads back as planned: a value's fields, an enum's
entry, a dynamic input's script, a data interface's arrays; an input that cannot be read back,
such as an HLSL expression, fails); ``shots`` (one a time) and ``shot.<i>`` (each lit shot draws at least ``MIN_COVERED`` pixels:
pixels whose lightness is more than ``LIT_LEVEL`` from the background's, the median of the shot's
border, since the stage's empty background is a grey, not black); a VAT's ``mask.<i>`` (each
mask shot draws at least ``MIN_COVERED`` pixels too); and inside Blender a VAT's ``silhouette.<i>``.

``build`` holds the GPU (``agent_labels.gpu.lock("unreal")``) for the run, first asking the critic
worker to unload its models, as ``gym.run`` does. Unreal runs as ``ue.run_script`` runs it:
sandboxed, on the engine's own Zen server (which must already run), alone (10-20 GB), with
``gym.CVARS``. ``plan`` and ``evaluate`` need neither Unreal nor Blender.

Distances are in Unreal's centimetres.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
import sys
import tempfile
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import gym  # beside this file; it puts scripts/modules (agent_labels) on the path
import roundtrip  # beside this file
import ue  # beside this file
from agent_labels import gpu  # scripts/modules

__all__ = ("FLIPBOOK_MASTER", "FX_FILE", "FX_FOLDER", "FX_FORMAT", "KINDS", "MAX_SECONDS", "MIN_COVERED",
           "RIBBON_MATERIAL", "SEEK", "SHOTS", "SPRITE_SIZE", "TEMPLATES", "VAT_IOU", "VAT_MASTER", "VIEW", "build",
           "evaluate", "plan")

#: What ``build`` makes.
KINDS = ("VAT", "FLIPBOOK", "TRAIL")
#: The report ``build`` writes (``FX_FILE``, in its ``out`` folder).
FX_FORMAT = "AGENT_FX"
FX_FILE = "fx.json"
#: What the files say they are: an export's manifest, its VAT, a flipbook and a trail.
MANIFEST_FORMAT = "agent.export/1"
VAT_FORMAT = "AGENT_VAT"
FLIPBOOK_FORMAT = "AGENT_FLIPBOOK"
TRAIL_FORMAT = "AGENT_TRAIL"
#: The masters ``build_toon_master.py`` makes.
VAT_MASTER = "/Game/BlenderAgent/M_AgentVAT"
FLIPBOOK_MASTER = "/Game/BlenderAgent/M_AgentFlipbook"
#: Where a flipbook's and a trail's assets go: ``<FX_FOLDER>/<name>``.
FX_FOLDER = "/Game/Fx"
_TEMPLATE_ROOT = "/Niagara/DefaultAssets/Templates/"
#: Niagara's emitter templates each kind starts from.
TEMPLATES = {"VAT": f"{_TEMPLATE_ROOT}Emitters/SingleLoopingParticle.SingleLoopingParticle",
             "FLIPBOOK": f"{_TEMPLATE_ROOT}BehaviorExamples/SubUVAnimation.SubUVAnimation",
             "TRAIL": f"{_TEMPLATE_ROOT}BehaviorExamples/RibbonLinkOrder.RibbonLinkOrder"}
#: Each kind's emitter, by name, and its renderer's class.
EMITTERS = {"VAT": "VAT", "FLIPBOOK": "Flipbook", "TRAIL": "Trail"}
RENDERERS = {"VAT": "/Script/Niagara.NiagaraMeshRendererProperties",
             "FLIPBOOK": "/Script/Niagara.NiagaraSpriteRendererProperties",
             "TRAIL": "/Script/Niagara.NiagaraRibbonRendererProperties"}
#: A trail's material: Niagara's default ribbon material.
RIBBON_MATERIAL = "/Niagara/DefaultAssets/DefaultRIbbonMaterial.DefaultRIbbonMaterial"
_ARRAYS = "/Niagara/DynamicInputs/Arrays/"
#: A particle's index in its spawn burst (Niagara's exec index): what a trail's arrays are read at.
_EXEC_INDEX = "/Niagara/DynamicInputs/Execution/ReturnExecIndex.ReturnExecIndex"
#: Times each system is shot at.
SHOTS = 3
#: The longest step, in seconds, ``fx_ue.py`` advances a system by on its way to a shot's time: the
#: plan's ``seek`` is this, or a quarter of the effect's frame when that is shorter, so a particle
#: born at a loop's start is the age its time says.
SEEK = 1.0 / 240.0
#: The longest effect ``plan`` takes, in seconds: each shot advances its system to its time step by step.
MAX_SECONDS = 60.0
#: ``ReadFxSystem``'s compile states of a system Niagara compiled.
_COMPILED = ("UpToDate", "UpToDateWithWarnings", "ComputeUpToDateWithWarnings")
#: What Unreal turns to "_" in the name of an asset it imports from a file (its file's name).
_UNSAFE = re.compile(r"""[ "',/.:|&!~\n\r\t@#(){}\[\]=;^%$`]""")
#: A VAT's silhouette in Unreal against Blender's ``decode_vat`` at the same frame: the least IoU.
VAT_IOU = 0.9
#: A flipbook's sprite, cm a side.
SPRITE_SIZE = 100.0
#: The fewest pixels a lit shot must draw, and how far (in L*/100) a drawn pixel's lightness is
#: from the background's.
MIN_COVERED = 16
LIT_LEVEL = 0.05
#: The view shot, in Blender's axes: ``agent.snapshot``'s ``three_quarter`` (name, direction
#: from the effect toward the camera, up).
VIEW: tuple[str, tuple[float, float, float], tuple[float, float, float]] = (
    "three_quarter", (math.cos(math.radians(20)) * math.sin(math.radians(45)),
                      -math.cos(math.radians(20)) * math.cos(math.radians(45)), math.sin(math.radians(20))),
    (0.0, 0.0, 1.0))
#: UV channels M_AgentVAT can read its index from (``build_toon_master.MASK_CHANNELS``).
VAT_CHANNELS = 4
#: How far an instance's value read back may be from the plan's (a float's).
PARAMETER_TOLERANCE = 1e-4
_NAME = re.compile(r"^[A-Za-z0-9_]+$")
#: A trail's arrays: the spawn input, its dynamic input, the array input and what it holds.
_TRAIL_ARRAYS = (("Position Offset", "SelectVectorFromArray", "Vector Selection Array"),
                 ("Ribbon Width", "SelectFloatFromArray", "Float Selection Array"),
                 ("Ribbon Facing Vector", "SelectVectorFromArray", "Vector Selection Array"))

F64 = npt.NDArray[np.float64]
Mask = npt.NDArray[np.bool_]


def _check(name: str, value: object, limit: object, passed: bool) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "value": value, "limit": limit}


def _mapping(value: object) -> Mapping[str, Any]:
    return cast(Mapping[str, Any], value) if isinstance(value, Mapping) else {}


def _list(value: object) -> list[Any]:
    return cast(list[Any], value) if isinstance(value, list) else []


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


# --------------------------------------------------------------------------------------------
# What each kind makes


def _load(value: object) -> tuple[Path, dict[str, Any]]:
    """The file at ``value`` and its JSON object, refused (naming ``manifest``) otherwise."""
    if not isinstance(value, (str, Path)):
        raise TypeError(f"manifest must be a path, not {type(value).__name__}")
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"manifest: no file at {path}")
    try:
        data = cast(object, json.loads(path.read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"manifest: cannot read {path}: {error}") from None
    if not isinstance(data, dict):
        raise ValueError(f"manifest: {path} holds {type(data).__name__}, not a JSON object")  # noqa: TRY004  (a bad file, not a bad argument)
    return path, cast(dict[str, Any], data)


def _beside(path: Path, name: object, what: str) -> Path:
    """The file ``name`` names beside ``path`` (a bare file name, as exports write them), refused
    (naming ``manifest``) when it names another folder or no file: the import script runs inside
    Unreal."""
    if not isinstance(name, str) or not name or Path(name).name != name or not (path.parent / name).is_file():
        raise ValueError(f"manifest: {path}'s {what} {name!r} is not beside it")
    return path.parent / name


def _count(data: Mapping[str, Any], key: str, what: str) -> int:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"manifest: {what}'s {key} must be a whole number of at least 1, not {value!r}")
    return value


def _positive(data: Mapping[str, Any], key: str, what: str) -> float:
    value = _number(data.get(key))
    if value is None or value <= 0.0:
        raise ValueError(f"manifest: {what}'s {key} must be a number over 0, not {data.get(key)!r}")
    return value


def _matrix(value: object, rows: int, what: str) -> F64:
    """``value`` as ``rows`` x 3 finite numbers, refused (naming ``what``) otherwise."""
    lines = _list(value)
    numbers = [[_number(v) for v in _list(line)] for line in lines]
    if len(numbers) != rows or any(len(line) != 3 or None in line for line in numbers):
        raise ValueError(f"manifest: {what} must be {rows} rows of 3 numbers, not {value!r}")
    return np.array(numbers, dtype=np.float64)


def _point(value: object, what: str) -> F64:
    return _matrix([value], 1, what)[0]


def _seek(seconds: float, fps: float, what: str) -> float:
    """The plan's ``seek`` for an effect of ``seconds`` at ``fps`` frames a second (``SEEK``),
    refused (naming ``what``) when the effect is longer than ``MAX_SECONDS``."""
    if seconds > MAX_SECONDS:
        raise ValueError(f"manifest: {what} lasts {seconds:.6g} s, over MAX_SECONDS ({MAX_SECONDS:g} s): each shot "
                         "advances its system to its time step by step")
    return min(SEEK, 0.25 / fps)


def _xyz(values: F64) -> dict[str, float]:
    return {"X": float(values[0]), "Y": float(values[1]), "Z": float(values[2])}


def _asset(path: str) -> str:
    """An object path's asset name (``/Game/Fx/NS_A.NS_A``: ``NS_A``)."""
    return path.rsplit("/", 1)[-1].split(".")[0]


def _sphere(low: F64, high: F64) -> dict[str, Any]:
    """The sphere round a box, as ``gym.framing`` frames one: its centre and half its diagonal."""
    return {"centre": [float(v) for v in (low + high) * 0.5], "radius": max(float(np.linalg.norm(high - low)) * 0.5, 1e-6)}


def _name(given: object, default: str) -> str:
    """``given``, an asset-safe name, or ``default`` made one."""
    if given is None:
        return re.sub(r"[^A-Za-z0-9_]", "_", default) or "Fx"
    if not isinstance(given, str):
        raise TypeError(f"name must be a string, not {type(given).__name__}")
    if not _NAME.match(given):
        raise ValueError(f"name must be letters, digits and underscores (an asset's name), not {given!r}")
    return given


def _view() -> dict[str, Any]:
    name, direction, up = VIEW
    return {"view": name, "direction": [float(v) for v in gym.UE_AXES @ np.array(direction)],
            "up": [float(v) for v in gym.UE_AXES @ np.array(up)]}


def _input(emitter: str, script: str, module: str, names: Sequence[str], **value: Any) -> dict[str, Any]:
    return {"op": "input", "emitter": emitter, "script": script, "module": module, "input": list(names), **value}


def _start(kind: str) -> list[dict[str, Any]]:
    return [{"op": "clear"}, {"op": "add_emitter", "template": TEMPLATES[kind], "name": EMITTERS[kind]}]


def _vat_plan(path: Path, manifest: Mapping[str, Any]) -> dict[str, Any]:
    if manifest.get("format") != MANIFEST_FORMAT:
        raise ValueError(f"manifest: {path} is no {MANIFEST_FORMAT} export manifest (a VAT is exported with "
                         "agent.export.export_asset(..., vat=True))")
    if manifest.get("target") != "UE5":
        raise ValueError(f"manifest: {path} is an export for {manifest.get('target')!r}, not UE5")
    if manifest.get("kind") != "static" or not isinstance(manifest.get("script"), str):
        raise ValueError(f"manifest: {path} names no static mesh and import script")
    files = _mapping(manifest.get("vat"))
    if not isinstance(files.get("file"), str):
        raise ValueError(f"manifest: {path} has no VAT: export the export_vat mesh with vat=True")  # noqa: TRY004  (a bad file)
    script = _beside(path, manifest["script"], "import script")
    vat_path, vat = _load(_beside(path, files["file"], "VAT"))
    if vat.get("format") != VAT_FORMAT or vat.get("version") != 1 or vat.get("target") != "UE5":
        raise ValueError(f"manifest: {vat_path} is no UE5 {VAT_FORMAT} manifest (version 1)")
    what = f"the VAT {vat_path.name}"
    frames, height, rows = (_count(vat, key, what) for key in ("frame_count", "height", "rows_per_frame"))
    fps = _positive(vat, "fps", what)
    channel = vat.get("uv_channel")
    if isinstance(channel, bool) or not isinstance(channel, int) or not 0 <= channel < VAT_CHANNELS:
        raise ValueError(f"manifest: {what}'s index is in UV channel {channel!r}; M_AgentVAT reads channels 0 to "
                         f"{VAT_CHANNELS - 1}")
    offsets = _matrix(vat.get("offset_axes"), 3, f"{what}'s offset_axes")
    normals = _matrix(vat.get("normal_axes"), 3, f"{what}'s normal_axes")
    reach = _matrix(vat.get("offset_bounds"), 2, f"{what}'s offset_bounds")
    textures: dict[str, Any] = {}
    for parameter, key in (("PositionTex", "position"), ("NormalTex", "normal")):
        name = vat.get(key)
        if not isinstance(name, str) or Path(name).name != name or not (path.parent / name).is_file():
            raise ValueError(f"manifest: {what}'s {key} texture {name!r} is not beside {path}")
        textures[parameter] = {"file": str(path.parent / name), "asset": Path(name).stem, "vat": True}
    boxes = [_matrix(mesh.get("bounds"), 2, "a mesh's bounds") for item in _list(manifest.get("files"))
             if _mapping(item).get("role") == "mesh" for mesh in map(_mapping, _list(_mapping(item).get("meshes")))
             if mesh.get("bounds")]
    if not boxes:
        raise ValueError(f"manifest: {path}'s mesh lists no bounds to frame")
    mesh_files = [str(_mapping(item).get("path") or "") for item in _list(manifest.get("files"))
                  if _mapping(item).get("role") == "mesh"]
    if not mesh_files or not mesh_files[0]:
        raise ValueError(f"manifest: {path} lists no mesh file (its path) for the import script to make the static "
                         "mesh from")
    rest_low = np.min([box[0] for box in boxes], axis=0)
    rest_high = np.max([box[1] for box in boxes], axis=0)
    corners = np.array([[reach[i][0], reach[j][1], reach[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    moved = corners @ offsets.T
    low, high = rest_low + moved.min(axis=0), rest_high + moved.max(axis=0)
    name = str(manifest.get("name") or path.parent.name)
    seconds = frames / fps
    seek = _seek(seconds, fps, what)
    shot = [0, frames // 2, frames - 1]  # fewer than three frames: a frame shown more than once
    emitter = EMITTERS["VAT"]
    update = ("EmitterUpdateScript", "EmitterState")
    edits = [*_start("VAT"),
             _input(emitter, *update, ["Life Cycle Mode"], value="Self"),
             # Self reveals the template's Once; it loops instead, the VAT playing again each loop,
             # as a placed system plays on its own (and Once went inactive while an age was sought).
             _input(emitter, *update, ["Loop Behavior"], value="Infinite"),
             _input(emitter, *update, ["Loop Duration"], value={"Value": seconds}),
             # Bounds fixed to the box the VAT reaches: Unreal's own come from the mesh at rest, and
             # would cull it as the offsets carry it out of them.
             {"op": "emitter", "emitter": emitter,
              "properties": {"CalculateBoundsMode": "Fixed",
                             "FixedBounds": {"Min": _xyz(low), "Max": _xyz(high), "IsValid": True}}},
             {"op": "remove_renderer", "emitter": emitter, "index": 0},
             {"op": "add_renderer", "emitter": emitter, "class": RENDERERS["VAT"]},
             # The material override is gated by bOverrideMaterials: Unreal sets a gated property only
             # once its gate is set, in an earlier call.
             {"op": "renderer", "emitter": emitter, "index": 0,
              "properties": {"Meshes": [{"Mesh": {"refPath": "@MESH@"}}], "bOverrideMaterials": True}},
             {"op": "renderer", "emitter": emitter, "index": 0,
              "properties": {"OverrideMaterials": [{"ExplicitMat": {"refPath": "@MATERIAL@"}}]}}]
    vectors = {f"{prefix}{axis}": [*(float(v) for v in matrix[row]), 0.0]
               for prefix, matrix in (("Offset", offsets), ("Normal", normals)) for row, axis in enumerate("XYZ")}
    return {"name": name, "folder": None, "frames": shot, "times": [(f + 0.5) / fps for f in shot],
            "seconds": seconds, "fps": fps, "seek": seek, "edits": edits,
            # The import's static mesh: its meshes combined, named after the file (as Unreal names it).
            "mesh": _UNSAFE.sub("_", Path(mesh_files[0]).stem),
            "bounds": {"min": [float(v) for v in low], "max": [float(v) for v in high]},
            "framing": _sphere(low, high),
            "import": {"script": str(script), "manifest": str(path)},
            "material": {"parent": VAT_MASTER, "name": f"MI_{name}_VAT",
                         "scalars": {"FrameCount": frames, "Height": height, "RowsPerFrame": rows, "VATUV": channel,
                                     "Frame": -1.0, "Mask": 0.0},
                         "vectors": vectors, "textures": textures}}


def _flipbook_plan(path: Path, data: Mapping[str, Any]) -> dict[str, Any]:
    if data.get("format") != FLIPBOOK_FORMAT or data.get("version") != 1:
        raise ValueError(f"manifest: {path} is no {FLIPBOOK_FORMAT} file (version 1: agent.vfx.render_flipbook's)")
    what = f"the flipbook {path.name}"
    image = data.get("image")
    if not isinstance(image, str) or Path(image).name != image or not (path.parent / image).is_file():
        raise ValueError(f"manifest: {what}'s sheet {image!r} is not beside it")
    columns, rows = _count(data, "columns", what), _count(data, "rows", what)
    seconds = _positive(data, "seconds", what)
    seek = _seek(seconds, _positive(data, "fps", what), what)
    emitter = EMITTERS["FLIPBOOK"]
    spawn = ("ParticleSpawnScript", "InitializeParticle")
    edits = [*_start("FLIPBOOK"),
             _input(emitter, "EmitterUpdateScript", "EmitterState", ["Loop Duration"], value={"Value": seconds}),
             _input(emitter, *spawn, ["Lifetime"], value={"Value": seconds}),
             _input(emitter, *spawn, ["Uniform Sprite Size"], value={"Value": SPRITE_SIZE}),
             {"op": "renderer", "emitter": emitter, "index": 0,
              "properties": {"Material": {"refPath": "@MATERIAL@"}, "SubImageSize": {"X": columns, "Y": rows},
                             "bSubImageBlend": False}}]
    name = Path(image).stem
    return {"name": name, "folder": None, "columns": columns, "rows": rows, "seconds": seconds, "seek": seek,
            "times": [seconds * (k + 0.5) / SHOTS for k in range(SHOTS)], "edits": edits,
            "framing": {"centre": [0.0, 0.0, 0.0], "radius": SPRITE_SIZE / math.sqrt(2.0)},
            "material": {"parent": FLIPBOOK_MASTER, "name": "", "scalars": {}, "vectors": {},
                         "textures": {"Texture": {"file": str(path.parent / image), "asset": "", "vat": False}}}}


def _trail_plan(path: Path, data: Mapping[str, Any]) -> dict[str, Any]:
    if data.get("format") != TRAIL_FORMAT or data.get("version") != 1:
        raise ValueError(f"manifest: {path} is no {TRAIL_FORMAT} file (version 1: combat.export_trail's)")
    if data.get("target") != "UE5":
        raise ValueError(f"manifest: {path} is a trail for {data.get('target')!r}, not UE5")
    bases, tips = _list(data.get("base")), _list(data.get("tip"))
    if len(bases) != len(tips):
        raise ValueError(f"manifest: {path} lists {len(bases)} base and {len(tips)} tip points: base and tip must "
                         "pair up")
    if len(bases) < 2:
        raise ValueError(f"manifest: {path} has {len(bases)} point(s); a ribbon needs at least two points")
    fps = _positive(data, "fps", f"the trail {path.name}")
    base = np.array([_point(p, f"base point {k}") for k, p in enumerate(bases)])
    tip = np.array([_point(p, f"tip point {k}") for k, p in enumerate(tips)])
    span = tip - base
    widths = np.linalg.norm(span, axis=1)
    sides = np.where(widths[:, None] > 1e-9, span / np.maximum(widths, 1e-9)[:, None], np.array([0.0, 0.0, 1.0]))
    centres = (base + tip) * 0.5
    count = len(bases)
    seconds = count / fps
    seek = _seek(seconds, fps, f"the trail {path.name}")
    emitter = EMITTERS["TRAIL"]
    update = ("EmitterUpdateScript", "EmitterState")
    spawn = ("ParticleSpawnScript", "InitializeParticle")

    def vectors(values: F64) -> list[dict[str, float]]:
        return [{"X": float(v[0]), "Y": float(v[1]), "Z": float(v[2])} for v in values]

    held: dict[str, list[Any]] = {"Position Offset": vectors(centres), "Ribbon Width": [float(w) for w in widths],
                                  "Ribbon Facing Vector": vectors(sides)}
    arrays: list[dict[str, Any]] = []
    for name, script, array in _TRAIL_ARRAYS:
        arrays += [_input(emitter, *spawn, [name], dynamic=f"{_ARRAYS}{script}.{script}"),
                   _input(emitter, *spawn, [name, "Array Sampling Mode"], value="Direct Set"),
                   _input(emitter, *spawn, [name, "Direct Array Index"], dynamic=_EXEC_INDEX),
                   _input(emitter, *spawn, [name, array], data_interface={"FloatData": held[name]})]
    # The template's infinite loop, as long as the trail: a looping system plays on its own
    # wherever it is placed (and an emitter with a finite loop count went inactive while the probes
    # sought an age). One burst of every point; the template's link order (each particle's
    # normalized place in the burst) is the points'.
    edits = [*_start("TRAIL"),
             _input(emitter, *update, ["Loop Duration"], value={"Value": seconds}),
             _input(emitter, "EmitterUpdateScript", "SpawnBurst_Instantaneous", ["Spawn Count"],
                    value={"Value": count}),
             _input(emitter, *spawn, ["Lifetime"], value={"Value": seconds}),
             _input(emitter, *spawn, ["UsePositionOffset"], value={"Value": -1}),  # a Niagara bool: -1 is true
             *arrays,
             {"op": "enable_module", "emitter": emitter, "script": "ParticleSpawnScript", "module": "ShapeLocation",
              "enabled": False},
             {"op": "renderer", "emitter": emitter, "index": 0,
              "properties": {"FacingMode": "CustomSideVector", "Material": {"refPath": RIBBON_MATERIAL},
                             # U from the newest point: the default material is brightest there.
                             "UV0Settings": {"Offset": {"X": 1.0, "Y": 0.0}, "Scale": {"X": -1.0, "Y": 1.0}}}}]
    stem = path.name.removesuffix(".json").removesuffix(".trail")
    points = np.concatenate([base, tip])
    times = [seconds * (k + 0.5) / SHOTS for k in range(SHOTS)]
    return {"name": stem, "folder": None, "points": count, "seconds": seconds, "fps": fps, "seek": seek, "times": times,
            "edits": edits, "framing": _sphere(points.min(axis=0), points.max(axis=0)), "material": None}


def plan(kind: str, manifest: str | Path, *, name: str | None = None) -> dict[str, Any]:
    """
    What ``build`` makes of ``manifest`` (module notes), checked, with no Unreal or Blender.

    :param kind: One of ``KINDS``.
    :param manifest: ``VAT``: a UE5 export's ``manifest.json`` (exported with ``vat=True``);
        ``FLIPBOOK``: a ``<sheet>.flipbook.json``; ``TRAIL``: a ``<name>.trail.json``.
    :param name: The effect's name (letters, digits and underscores): its system is
        ``NS_<name>``. None: the export's name, the sheet's or the trail file's.
    :return: ``kind``, ``name``, ``system`` (``NS_<name>``), ``folder`` (the assets' folder in
        Unreal; None for a VAT: its import script's), ``source`` (the file), ``emitter``,
        ``template``, ``renderer`` (its class), ``edits`` (``UAgentFxLibrary.EditFxSystem``'s
        operations; ``@MESH@`` and ``@MATERIAL@`` stand for what Unreal makes), ``material``
        (the instance: ``parent``, ``name``, ``scalars``, ``vectors`` and ``textures``, each
        ``file``, ``asset`` and ``vat`` (a VAT's float texture); None for a trail), ``seconds`` (the
        system's length), ``seek`` (the longest step ``fx_ue.py`` advances the system by: ``SEEK``),
        ``times`` (the shots'), ``framing`` (``centre`` and ``radius``) and ``view`` (``view``,
        ``direction`` and ``up`` in Unreal's axes); a VAT's ``import`` (``script`` and
        ``manifest``), ``mesh`` (the name of the static mesh its import makes), ``bounds`` (``min``
        and ``max``: the emitter's fixed bounds), ``frames`` (the frame each time shows) and
        ``fps``; a flipbook's ``columns`` and ``rows``; a trail's ``points`` and ``fps``.
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: For an unknown kind, a file that is not the kind's (naming what it lacks),
        an effect longer than ``MAX_SECONDS``, or a name that is no asset's.
    """
    if not isinstance(cast(object, kind), str):
        raise TypeError(f"kind must be a string, not {type(kind).__name__}")
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}, not {kind!r}")
    path, data = _load(manifest)
    planned = {"VAT": _vat_plan, "FLIPBOOK": _flipbook_plan, "TRAIL": _trail_plan}[kind](path, data)
    effect = _name(name, str(planned["name"]))
    if kind != "VAT":
        planned["folder"] = f"{FX_FOLDER}/{effect}"
    material = cast(dict[str, Any] | None, planned["material"])
    if kind == "VAT" and material is not None:
        material["name"] = f"MI_{effect}_VAT"
    elif kind == "FLIPBOOK" and material is not None:
        material["name"] = f"MI_{effect}_Flipbook"
        material["textures"]["Texture"]["asset"] = f"T_{effect}_Flipbook"
    return {**planned, "kind": kind, "name": effect, "system": f"NS_{effect}", "source": str(path),
            "emitter": EMITTERS[kind], "template": TEMPLATES[kind], "renderer": RENDERERS[kind], "view": _view()}


# --------------------------------------------------------------------------------------------
# The verdict


def _png(path: str | Path) -> F64:
    """An 8- or 16-bit, non-interlaced PNG's pixels, 0..1, rows top first (H x W x channels)."""
    data = Path(path).read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path} is no PNG")
    at, header = 8, b""
    chunks: list[bytes] = []
    while at + 8 <= len(data):
        length, tag = struct.unpack(">I4s", data[at:at + 8])
        body = data[at + 8:at + 8 + length]
        at += 12 + length
        if tag == b"IHDR":
            header = body
        elif tag == b"IDAT":
            chunks.append(body)
        elif tag == b"IEND":
            break
    width, height, depth, colour, _, _, interlace = struct.unpack(">IIBBBBB", header)
    channels = {0: 1, 2: 3, 4: 2, 6: 4}.get(colour)
    if channels is None or depth not in (8, 16) or interlace:
        raise ValueError(f"{path}: a PNG of colour type {colour}, depth {depth}, interlace {interlace} is not read")
    step = channels * depth // 8
    stride = width * step
    raw = np.frombuffer(zlib.decompress(b"".join(chunks)), dtype=np.uint8).reshape(height, stride + 1).astype(np.int64)
    rows = np.zeros((height, stride), dtype=np.int64)
    above = np.zeros(stride, dtype=np.int64)
    for y in range(height):
        kind, line = int(raw[y, 0]), raw[y, 1:]
        if kind == 0:
            row = line.copy()
        elif kind == 1:  # each byte plus the one a pixel left: a running sum per channel byte
            row = np.cumsum(line.reshape(width, step), axis=0).reshape(stride) % 256
        elif kind == 2:
            row = (line + above) % 256
        else:
            row = np.zeros(stride, dtype=np.int64)
            for i in range(stride):
                left = int(row[i - step]) if i >= step else 0
                up = int(above[i])
                if kind == 3:
                    row[i] = (int(line[i]) + (left + up) // 2) % 256
                else:
                    corner = int(above[i - step]) if i >= step else 0
                    guess = left + up - corner
                    near = min((abs(guess - left), 0, left), (abs(guess - up), 1, up), (abs(guess - corner), 2, corner))
                    row[i] = (int(line[i]) + near[2]) % 256
        rows[y] = row
        above = row
    if depth == 16:
        values = (rows.reshape(height, width * channels, 2) * np.array([256, 1])).sum(axis=2) / 65535.0
    else:
        values = rows / 255.0
    return values.reshape(height, width, channels).astype(np.float64)


def _write_png(path: Path, rgb: npt.NDArray[np.uint8]) -> Path:
    """``rgb`` (H x W x 3, rows top first) as an 8-bit PNG."""
    height, width = rgb.shape[:2]
    rows = b"".join(b"\x00" + rgb[y].astype(np.uint8).tobytes() for y in range(height))

    def chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    _ = path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                         + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
    return path


def _covered(light: F64) -> int:
    """How many of a shot's pixels (``light``, its lightness) differ from its background (the
    median lightness of its border) by more than ``LIT_LEVEL``."""
    border = np.concatenate([light[0], light[-1], light[1:-1, 0], light[1:-1, -1]])
    return int((np.abs(light - np.median(border)) > LIT_LEVEL).sum())


def _light(path: object) -> F64 | None:
    """A shot's lightness (L*/100), or None for no readable PNG."""
    if not isinstance(path, str) or not Path(path).is_file():
        return None
    try:
        pixels = _png(path)
    except (OSError, ValueError, zlib.error, struct.error):
        return None
    if pixels.shape[2] < 3:
        pixels = np.repeat(pixels[:, :, :1], 3, axis=2)
    return gym.lightness(pixels)


def _field(value: object, key: str) -> Any:
    """``value``'s ``key``, in any case (the property provider writes nested names in camel case)."""
    found = _mapping(value)
    for name, item in found.items():
        if name.lower() == key.lower():
            return item
    return None


def _reference(value: object) -> str:
    """An object reference read back: its path."""
    if isinstance(value, Mapping):
        return str(_field(cast(object, value), "refPath") or "")
    return str(value or "")


def _spawn_input(emitter: Mapping[str, Any], module: str, name: str) -> Mapping[str, Any]:
    for each in _list(_mapping(emitter.get("scripts")).get("ParticleSpawnScript")):
        if _mapping(each).get("module") == module:
            for item in _list(_mapping(each).get("inputs")):
                if _mapping(item).get("name") == name:
                    return _mapping(item)
    return {}


def _material_checks(record: Mapping[str, Any], planned: Mapping[str, Any], drawn: str) -> list[dict[str, Any]]:
    """The renderer draws the instance made (``drawn``: its material read back), whose parent,
    values and textures are as planned."""
    made = _mapping(record.get("material"))
    spec = _mapping(planned.get("material"))
    path = str(made.get("path") or "")
    # A VAT's instance is made in its mesh's folder (the import script's), the others' in the plan's.
    folder = planned.get("folder") or str(record.get("mesh") or "").rsplit("/", 1)[0]
    placed = _asset(path) == spec.get("name") and path.startswith(f"{folder}/")
    found: list[dict[str, Any]] = [_check("material", drawn, f"{folder}/{spec.get('name')}",
                                          bool(path) and drawn == path and placed)]
    wrong: list[str] = []
    if made.get("parent") != spec.get("parent") and str(made.get("parent", "")).split(".")[0] != spec.get("parent"):
        wrong.append(f"parent {made.get('parent')}")
    for key, want in _mapping(spec.get("scalars")).items():
        got = _number(_mapping(made.get("scalars")).get(key))
        if got is None or abs(got - float(want)) > PARAMETER_TOLERANCE:
            wrong.append(f"{key} {got}")
    for key, want in _mapping(spec.get("vectors")).items():
        got = [_number(v) for v in _list(_mapping(made.get("vectors")).get(key))]
        if len(got) != len(want) or any(g is None or abs(g - float(w)) > PARAMETER_TOLERANCE * max(1.0, abs(float(w)))
                                         for g, w in zip(got, want, strict=False)):
            wrong.append(f"{key} {got}")
    for key, want in _mapping(spec.get("textures")).items():
        got = str(_mapping(made.get("textures")).get(key) or "")
        if got.rsplit("/", 1)[-1].split(".")[0] != _mapping(want).get("asset"):
            wrong.append(f"{key} {got or None}")
    found.append(_check("parameters", wrong or "as planned", "as planned", not wrong))
    return found


def _bounds_check(planned: Mapping[str, Any], emitter: Mapping[str, Any]) -> dict[str, Any]:
    """A VAT emitter's bounds fixed to the planned box (the emitter's own properties, read back)."""
    properties = _mapping(emitter.get("properties"))
    mode = str(_field(properties, "CalculateBoundsMode") or "").rsplit("::", 1)[-1]
    box = _field(properties, "FixedBounds")
    valid = _field(box, "IsValid") is True
    got = [[_number(_field(_field(box, end), axis)) for axis in "XYZ"] for end in ("Min", "Max")]
    bounds = _mapping(planned.get("bounds"))
    want = [_list(bounds.get("min")), _list(bounds.get("max"))]
    return _check("bounds", {"mode": mode or None, "box": got if valid else None}, {"mode": "Fixed", "box": want},
                  mode == "Fixed" and valid and _same(got, want))


def _kind_checks(record: Mapping[str, Any], planned: Mapping[str, Any], emitter: Mapping[str, Any],
                 properties: Mapping[str, Any]) -> list[dict[str, Any]]:
    kind = planned.get("kind")
    if kind == "VAT":
        meshes = _list(_field(properties, "Meshes"))
        mesh = _reference(_field(meshes[0], "Mesh")) if meshes else ""
        overrides = _list(_field(properties, "OverrideMaterials"))
        drawn = _reference(_field(overrides[0], "ExplicitMat")) if overrides else ""
        if _field(properties, "bOverrideMaterials") is not True:
            drawn = ""
        want = str(record.get("mesh") or "")
        named = _asset(want) == planned.get("mesh")
        return [_check("mesh", mesh, planned.get("mesh"), bool(want) and mesh == want and named),
                *_material_checks(record, planned, drawn), _bounds_check(planned, emitter)]
    if kind == "FLIPBOOK":
        grid = _field(properties, "SubImageSize")
        got = [_number(_field(grid, "X")), _number(_field(grid, "Y"))]
        want = [planned.get("columns"), planned.get("rows")]
        return [_check("sub_images", got, want, got == want),
                *_material_checks(record, planned, _reference(_field(properties, "Material")))]
    counts: dict[str, int | None] = {}
    for name, _script, array in _TRAIL_ARRAYS:
        item = _spawn_input(emitter, "InitializeParticle", name)
        links = [_mapping(c) for c in _list(item.get("chain"))]
        named = [c for c in links if c.get("name") == array]
        link: Mapping[str, Any] = named[0] if named else {}
        text = _mapping(_mapping(link.get("value")).get("data")).get("PropertyValues")
        try:
            held = _list(_field(cast(object, json.loads(text)), "FloatData")) if isinstance(text, str) else None
        except json.JSONDecodeError:
            held = None
        counts[name] = None if held is None else len(held)
    want = planned.get("points")
    return [_check("points", counts, want, all(count == want for count in counts.values()))]


def _read_input(emitters: Sequence[Mapping[str, Any]], edit: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The input an ``input`` edit sets, as read back: its emitter's script's module's input, then
    each further name in the one before's ``chain``; None when any is missing."""
    found = [e for e in emitters if e.get("name") == edit.get("emitter")]
    modules = [_mapping(m) for m in _list(_mapping(found[0].get("scripts")).get(str(edit.get("script"))))] if found else []
    named = [m for m in modules if m.get("module") == edit.get("module")]
    items = _list(named[0].get("inputs")) if named else []
    item: Mapping[str, Any] | None = None
    for name in _list(edit.get("input")):
        matches = [_mapping(i) for i in items if _mapping(i).get("name") == name]
        if not matches:
            return None
        item = matches[0]
        items = _list(item.get("chain"))
    return item


def _same(got: object, want: object) -> bool:
    """Whether ``got`` (read back) is ``want`` (planned): numbers within ``PARAMETER_TOLERANCE`` of
    their size, a mapping's planned keys in any case, lists item by item, anything else equal."""
    if isinstance(want, Mapping):
        planned = cast(Mapping[str, object], want)
        return isinstance(got, Mapping) and all(_same(_field(cast(object, got), str(key)), item)
                                               for key, item in planned.items())
    if isinstance(want, list):
        wanted, items = cast(list[object], want), _list(got)
        return isinstance(got, list) and len(items) == len(wanted) and all(
            _same(g, w) for g, w in zip(items, wanted, strict=True))
    if isinstance(want, (int, float)) and not isinstance(want, bool):
        number = _number(got)
        return number is not None and abs(number - float(want)) <= PARAMETER_TOLERANCE * max(1.0, abs(float(want)))
    return got == want


def _as_planned(read: Mapping[str, Any], edit: Mapping[str, Any]) -> bool:
    """Whether an input read back holds what its edit set: a value of fields, an enum entry (by
    name or display name), a dynamic input's script, a data interface's properties or a linked
    parameter. Anything else (an HLSL expression) is not read back here, so it is not as planned."""
    value = _mapping(read.get("value"))
    kind, data = str(value.get("kind") or ""), _mapping(value.get("data"))
    if "dynamic" in edit:
        asset = str(data.get("DynamicInputAsset") or "")
        quoted = asset.split("'")[1] if asset.count("'") == 2 else asset
        return kind.endswith("_DynamicInput") and edit["dynamic"] == quoted
    if "data_interface" in edit:
        text = data.get("PropertyValues")
        try:
            held = cast(object, json.loads(text)) if isinstance(text, str) else None
        except json.JSONDecodeError:
            held = None
        return kind.endswith("_DataInterface") and _same(held, edit["data_interface"])
    if "linked" in edit:
        return _field(data.get("LinkedVariable"), "Name") == edit["linked"]
    want = edit.get("value")
    if isinstance(want, str):
        entry = str(data.get("EnumName") or "").rsplit("::", 1)[-1]
        return kind.endswith("_Enum") and want in (data.get("DisplayName"), entry)
    return want is not None and _same(data, want)


def _input_checks(planned: Mapping[str, Any], emitters: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Every input the plan sets reads back as planned (Unreal may keep an input's old value
    without an error: a value of fields with a field it lacks, say)."""
    wrong: list[str] = []
    for edit in map(_mapping, _list(planned.get("edits"))):
        if edit.get("op") != "input":
            continue
        read = _read_input(emitters, edit)
        if read is None or not _as_planned(read, edit):
            wrong.append(f"{edit.get('module')}: {' > '.join(str(n) for n in _list(edit.get('input')))}")
    return [_check("inputs", wrong or "as planned", "as planned", not wrong)]


def evaluate(record: Mapping[str, Any], planned: Mapping[str, Any]) -> dict[str, Any]:
    """
    ``fx_ue.py``'s record of a system ``plan`` planned, judged (module notes): ``passed`` and
    ``checks``. Needs neither Unreal nor Blender (it reads the shots' PNGs).
    """
    checks: list[dict[str, Any]] = []
    error, system = str(record.get("error") or ""), str(record.get("system") or "")
    kind, folder = planned.get("kind"), planned.get("folder")
    made = system or error
    placed = (record.get("kind") == kind and _asset(system) == planned.get("system")
              and (folder is None or system.startswith(f"{folder}/")))
    checks.append(_check("built", made if record.get("kind") == kind else f"a {record.get('kind')}: {made}",
                         f"{kind} {planned.get('system')}" + (f" in {folder}" if folder else ""),
                         bool(system) and not error and placed))
    readback = _mapping(record.get("readback"))
    unread = [str(e) for e in _list(readback.get("errors"))]
    checks.append(_check("readback", unread or ("no error" if readback else "nothing read"), "no error",
                         bool(readback) and not unread))
    state = _mapping(readback.get("compile"))
    scripts = _list(state.get("scripts"))
    checks.append(_check("compiled", f"{state.get('status')}, {len(scripts)} scripts", "UpToDate, no error",
                         record.get("compiled") is True and state.get("errors") is False
                         and state.get("status") in _COMPILED and bool(scripts)))
    emitters = [_mapping(e) for e in _list(readback.get("emitters"))]
    names = [e.get("name") for e in emitters]
    checks.append(_check("emitter", names, [planned.get("emitter")],
                         names == [planned.get("emitter")] and emitters[0].get("enabled") is True))
    emitter: Mapping[str, Any] = emitters[0] if emitters else {}
    renderers = [_mapping(r) for r in _list(emitter.get("renderers"))]
    classes = [r.get("class") for r in renderers]
    checks.append(_check("renderer", classes, [planned.get("renderer")], classes == [planned.get("renderer")]))
    checks += _kind_checks(record, planned, emitter, _mapping(renderers[0].get("properties")) if renderers else {})
    checks += _input_checks(planned, emitters)
    shots = [_mapping(s) for s in _list(record.get("shots"))]
    times = _list(planned.get("times"))
    checks.append(_check("shots", len(shots), len(times), len(shots) == len(times)))
    for index, shot in enumerate(shots):
        light = _light(shot.get("lit"))
        covered = 0 if light is None else _covered(light)
        checks.append(_check(f"shot.{index}", covered, MIN_COVERED, covered >= MIN_COVERED))
    for index, shot in enumerate(shots if kind == "VAT" else []):
        mask = _light(shot.get("mask"))
        covered = 0 if mask is None else _covered(mask)
        checks.append(_check(f"mask.{index}", covered, MIN_COVERED, covered >= MIN_COVERED))
    return {"passed": all(check["passed"] for check in checks), "checks": checks}


# --------------------------------------------------------------------------------------------
# A VAT's silhouettes, inside Blender


def _in_blender() -> bool:
    try:
        import bpy  # noqa: F401  # pyright: ignore[reportUnusedImport]  (only whether it imports)
    except ImportError:
        return False
    return True


def _vat_mesh(manifest: Mapping[str, Any]) -> Any:
    """The open file's mesh ``export_vat`` made (its object holds the VAT, ``agent_vat``), the one
    the export ``manifest`` lists; RuntimeError when the open file lacks it."""
    import bpy

    names = [str(mesh.get("object")) for item in _list(manifest.get("files")) if _mapping(item).get("role") == "mesh"
             for mesh in map(_mapping, _list(_mapping(item).get("meshes"))) if mesh.get("object")]
    obj = bpy.data.objects.get(names[0]) if names else None
    reference = cast(object, obj.get("agent_vat")) if obj is not None else None
    if obj is None or not isinstance(reference, str):
        raise RuntimeError(f"the open file lacks the VAT mesh {names[:1]} export_vat made: open the file the export "
                           "came from")
    return obj


def _can_make(folder: Path) -> None:
    """Refuses (naming ``out``) a folder that could not be made or written in: a file there or above
    it, or a folder above it that cannot be written in. Nothing is made."""
    if folder.exists() and not folder.is_dir():
        raise ValueError(f"out: {folder} is a file, not a folder")
    above = folder
    while not above.exists():
        above = above.parent
    if not above.is_dir():
        raise ValueError(f"out: {above} is a file, so no folder {folder} can be made")
    if not os.access(above, os.W_OK | os.X_OK):
        raise ValueError(f"out: {above} cannot be written in, so {folder} cannot be made or written")


def _vat_drawings(manifest: Mapping[str, Any], frames: Sequence[int], planned: Mapping[str, Any]) -> list[Mask]:
    """
    Blender's silhouettes of the export's VAT mesh at each of ``frames``: its vertices where
    ``agent.vfx.decode_vat`` puts them, drawn from ``VIEW`` on the plan's sphere, as ``gym``
    draws (rows top first). The open file must hold the mesh ``export_vat`` made; it is left as it
    was.
    """
    import bpy
    from agent import snapshot, vfx

    obj = _vat_mesh(manifest)
    positions = vfx.decode_vat(str(obj["agent_vat"]))
    per_meter = float(_mapping(manifest.get("units")).get("per_meter", 100.0))
    framing = _mapping(planned.get("framing"))
    centre = (gym.UE_AXES.T @ np.array(framing["centre"], dtype=np.float64)) / per_meter
    bounds = ([float(v) for v in centre], float(framing["radius"]) / per_meter)
    mesh = obj.data.copy()
    shown = bpy.data.objects.new("__agent_fx_vat", mesh)
    shown.matrix_world = obj.matrix_world
    bpy.context.scene.collection.objects.link(shown)
    masks: list[Mask] = []
    try:
        for frame in frames:
            mesh.vertices.foreach_set("co", np.ascontiguousarray(positions[frame], dtype=np.float32).ravel())
            mesh.update()
            bpy.context.view_layer.update()
            buffer = snapshot.gbuffer([shown], VIEW[0], size=gym.SIZE, bounds=bounds)
            masks.append((buffer.tri >= 0)[::-1])
    finally:
        bpy.data.objects.remove(shown)
        bpy.data.meshes.remove(mesh)
    return masks


def _silhouettes(drawings: Sequence[Mask], shots: Sequence[Mapping[str, Any]], planned: Mapping[str, Any],
                 folder: Path) -> list[dict[str, Any]]:
    """Each of Blender's silhouettes against Unreal's mask at the same time: ``time``, ``frame``,
    ``iou`` and ``passed``, with ``vat_masks_<i>.png`` (white both, red Blender's only, blue
    Unreal's only) written to ``folder``."""
    found: list[dict[str, Any]] = []
    for index, (ours, shot) in enumerate(zip(drawings, shots, strict=True)):
        light = _light(shot.get("mask"))
        theirs = None if light is None else light > 0.5
        if theirs is None or theirs.shape != ours.shape:
            iou = 0.0
        else:
            union = int((ours | theirs).sum())
            iou = int((ours & theirs).sum()) / union if union else 0.0
            both = np.zeros((*ours.shape, 3), dtype=np.uint8)
            both[ours & theirs], both[ours & ~theirs], both[~ours & theirs] = (255, 255, 255), (230, 40, 40), (40, 90, 230)
            _ = _write_png(folder / f"vat_masks_{index}.png", both)
        found.append({"time": _list(planned.get("times"))[index], "frame": _list(planned.get("frames"))[index],
                      "iou": round(iou, 4), "passed": iou >= VAT_IOU})
    return found


# --------------------------------------------------------------------------------------------
# The run


def build(kind: str, manifest: str | Path, *, name: str | None = None, project: str | Path | None = None,
          out: str | Path | None = None, lighting: str = "toon_default") -> dict[str, Any]:
    """
    Make ``NS_<name>`` in Unreal from an effect's file and shoot it (module notes), in one
    headless editor run, judged (``evaluate``); a VAT's silhouettes too inside Blender, with the
    file it came from open. Arguments are refused before Unreal starts. ``NS_<name>`` is made
    afresh: the last one is deleted first, and a system that does not compile is not saved, so a
    failed build leaves no ``NS_<name>``, not even the last one.

    :param kind: One of ``KINDS``.
    :param manifest: The effect's file (``plan``).
    :param name: The effect's name (``plan``).
    :param project: The Unreal project's folder; None: ``roundtrip.DEFAULT_PROJECT``.
    :param out: The folder for ``fx.json`` and the shots; None: ``fx/<name>`` beside the file.
    :param lighting: A sun preset's name (``gym.lighting_presets``; not a toon rig).
    :return: ``evaluate``'s ``passed`` and ``checks``, with ``kind``, ``system`` (its path in
        Unreal), ``shots`` (per time ``time``, ``lit`` and, for a VAT, ``mask``: PNGs in ``out``),
        ``silhouettes`` (a VAT's inside Blender: per time ``time``, ``frame``, ``iou`` and
        ``passed``; else None), ``log`` (the editor's) and ``path`` (``fx.json``).
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: As ``plan``, or for an unknown lighting preset, a toon rig, or an ``out``
        that cannot be made or written in (a file there or above it). Nothing is made then.
    :raises RuntimeError: If the engine's own Zen server is not running, the plugin does not
        build, Unreal writes nothing back, or (a VAT inside Blender, before Unreal starts) the open
        file lacks its mesh.
    """
    planned = plan(kind, manifest, name=name)
    for label, value in (("project", project), ("out", out)):
        if value is not None and not isinstance(cast(object, value), (str, Path)):
            raise TypeError(f"{label} must be a folder, not {type(value).__name__}")
    preset = gym.lighting_preset(lighting)
    if preset["key"]["rotation"] is not None:
        # fx_ue.py stages a sun and its post-process settings only; a rig's exposure would also
        # darken the VAT's unlit mask shot.
        raise ValueError(f"lighting: {lighting!r} is a toon rig; the effects are shot under a sun preset "
                         f"({', '.join(name for name in gym.lighting_presets() if gym.lighting_preset(name)['key']['rotation'] is None)})")
    source = Path(str(planned["source"]))
    folder = Path(out).expanduser().resolve() if out is not None else source.parent / "fx" / str(planned["name"])
    _can_make(folder)
    compare = planned["kind"] == "VAT" and _in_blender()
    if compare:
        _ = _vat_mesh(_load(source)[1])  # the silhouettes need it after the run: refused before it
    scratch = Path(tempfile.mkdtemp(prefix="agent_fx_"))
    try:
        spec, listing, shot_folder = scratch / "spec.json", scratch / "fx_ue.json", scratch / "shots"
        shot_folder.mkdir()
        _ = spec.write_text(json.dumps(planned, indent=1), encoding="utf-8")
        args = {"spec": str(spec), "out": str(listing), "shots": str(shot_folder), "size": str(gym.SIZE),
                "lighting": json.dumps(preset), "wait": repr(gym.SHADER_WAIT)}
        with gpu.lock("unreal"):
            gym._unload_critic()  # pyright: ignore[reportPrivateUsage]  (the gym's courtesy to the critic, the same worker)
            project_file = ue.make_project(Path(project or roundtrip.DEFAULT_PROJECT).expanduser(),
                                           plugins=(roundtrip.PLUGIN,))
            gym._build(project_file)  # pyright: ignore[reportPrivateUsage]  (the same plugin, the same retry)
            editor = ue.run_script(project_file, HERE / "fx_ue.py", args=args, render=True, cvars=gym.CVARS)
        if not listing.is_file():
            raise RuntimeError(f"Unreal wrote nothing back (exit code {editor.returncode}, log {editor.log}): "
                               f"{'; '.join(editor.errors[:3])}")
        got = cast(object, json.loads(listing.read_text(encoding="utf-8")))
        record: dict[str, Any] = (cast(dict[str, Any], got) if isinstance(got, dict)
                                  else {"error": f"it wrote {type(got).__name__}"})
        folder.mkdir(parents=True, exist_ok=True)
        shots: list[dict[str, Any]] = []
        for index, shot in enumerate(map(_mapping, _list(record.get("shots")))):
            moved: dict[str, Any] = {"time": shot.get("time"), "lit": None, "mask": None}
            for key in ("lit", "mask"):
                if isinstance(shot.get(key), str) and Path(shot[key]).is_file():
                    target = folder / f"{key}_{index:02d}.png"
                    _ = shutil.move(shot[key], target)
                    moved[key] = str(target)
            shots.append(moved)
        record["shots"] = shots
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    verdict = evaluate(record, planned)
    silhouettes = None
    if compare and shots:
        drawings = _vat_drawings(_load(source)[1], cast(list[int], planned["frames"]), planned)
        silhouettes = _silhouettes(drawings, shots, planned, folder)
        verdict["checks"] += [_check(f"silhouette.{index}", entry["iou"], VAT_IOU, entry["passed"])
                              for index, entry in enumerate(silhouettes)]
        verdict["passed"] = all(check["passed"] for check in verdict["checks"])
    result = {**verdict, "kind": planned["kind"], "system": record.get("system"), "shots": shots,
              "silhouettes": silhouettes, "log": str(editor.log)}
    fx_file = folder / FX_FILE
    _ = fx_file.write_text(json.dumps({"format": FX_FORMAT, "version": 1, "plan": planned, **result,
                                       "readback": record}, indent=1) + "\n", encoding="utf-8")
    return {**result, "path": str(fx_file)}
