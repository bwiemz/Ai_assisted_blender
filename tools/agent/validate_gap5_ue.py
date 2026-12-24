# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The fifth gap list's checks in Unreal Engine 5.9, headless, through ``tools/agent/unreal/ue.py``.
Run with any Python 3.11+ that has numpy, alone (no Blender test suite, validation or
other Unreal at the same time: Unreal takes 10-20 GB)::

    python3 tools/agent/validate_gap5_ue.py [--only toon|springs|combat|cinematic|roundtrip|layout|lyra] [--out DIR] [--project DIR] [--no-render] [--lyra DIR]

The engine's own Zen server must already be running (``ue.run_script`` refuses otherwise; the
engine never starts one itself, so as not to replace the machine's shared one).

``toon`` (Task 88):

1. ``export``: the installed BlenderAgent build, with this checkout's ``agent`` package, makes a
   toon ``anime_head`` (base colour, a painted ILM: specular, threshold and ramp tint differ by
   quarter; a baked face SDF; and a hair shadow mask), with hair strands of their own toon
   settings hidden inside it (an angel-ring highlight and tip alpha) and lace shaded and cut by
   its own texture (``alpha_from_base_color``), also inside it, and exports them for UE5 with
   ``toon=True``; ``verify`` must pass.
2. ``master``: ``make_project`` (``--project``, default ``~/BlenderAgent/ue/AgentCheck``) and
   ``build_toon_master.py``: the run exits 0 with no Python or shader compiler errors in its log,
   both masters compile with no errors to a pixel shader of some instructions, and M_AgentToon
   declares every contract parameter by name. The Substrate Toon BSDF's pins are recorded.
3. ``import``: ``check_toon_import.py`` runs the export's own ``import_<name>.py``: ``MI_<name>``
   is parented to M_AgentToon and holds every contract parameter at its value; every material
   slot holds the instance its material's entry in the contract names (the strands',
   ``MI_<name>_Strands``, and the lace's, ``MI_<name>_Lace``, with their own values, blend mode
   Masked at clip 0.5) and that instance's ``_Outline`` as its overlay; and every UV channel an
   instance reads survived the import, apart from the lightmap's.
4. ``render`` (unless ``--no-render``): the head screenshotted from the front, lit from its left
   (``LIGHT``; twice, 30 seconds apart, and the two must agree: shaders compiled), then from
   its right (``LIGHT_RIGHT``), against ``agent.toon.shade``'s TOON views of it under the same
   lights (step 1 renders them): for each light, the brightness ratio of the head's half on the
   character's left (the image's right) to its other half is above 1 lit from the left and
   below 1 from the right, within ``RATIO_TOLERANCE`` of Blender's. An editor that cannot take a
   screenshot offscreen is recorded as "no offscreen device", not a failure.

``springs`` (Task 109):

1. ``build``: ``make_project`` copies the ``BlenderAgentRuntime`` plugin
   (``tools/agent/unreal/Plugins``) into the project with an editor target, and
   ``ue.build_plugins`` builds it with UBT, the engine never written (an overlay; a build that
   would make engine files is refused): the build exits 0.
2. ``tests``: the plugin's automation tests (``BlenderAgent.Springs.*``) run in a headless editor
   and all pass: ``Settle`` and ``Collide`` (the C++ solver's tip after 120 steps against
   Blender's ``simulate_springs``, without and with a collider), ``Pose``, ``Json`` (the
   ``AGENT_UE`` reader) and ``Import`` (the ``.springs.json`` factory).

``combat`` (Tasks 110-111):

1. ``export``: the installed build makes a humanoid with a sword, a horizontal slash (marked with
   a sound event on frame 10 and a cancel window into the vertical slash), the vertical slash and
   a walk with its root motion extracted, exports them for UE5 with a skinned box, and writes the
   combo of the two slashes beside them (``Fighter.combo.json``); ``verify`` must pass.
2. ``build`` and ``tests``: as ``springs``, the plugin's automation tests now with
   ``BlenderAgent.Montage.Sections`` (``AgentMontageLibrary.SetSections``: section times, no
   section leading on, the montage's length, a factory montage laid out, and refusals leaving it
   as it was).
3. ``import``: ``check_combat_import.py`` runs the export's own script: each slash's notifies are
   the events file's, by class (Montage Notify, Montage Notify Window), name and time (within
   ``EVENT_TOLERANCE`` seconds); root motion is on for the walk alone; and ``AM_Fighter`` has a
   section per slash, in order, each segment its slash's sequence, starting where the one before
   ends, the montage as long as both.

``cinematic`` (Task 112):

1. ``export``: the installed build makes a humanoid with a skinned box walking (``Walk``), exports it
   for UE5 at the origin, places it (moved and turned), and films it in three shots (``MCU`` still,
   ``CU`` orbiting and ``WS`` handheld) laid out as the sequence ``Walkby``, exported for UE5 with
   the rig as its actor; ``verify`` must pass for the character.
2. ``import``: ``check_sequence_import.py`` runs the character's script, then the sequence's twice
   (no plugin needed): ``LS_Walkby`` has the sequence file's display rate and playback range, a
   binding per shot (a CineCameraActor of its focal length and filmback, with a transform key per
   file key, at its frame, its place within ``PLACE_TOLERANCE`` cm and the forward and up its
   rotation makes within ``AXIS_TOLERANCE``) and one for the actor (a SkeletalMeshActor of the
   character's mesh, placed and turned as in Blender, playing ``Walk`` over its frames), and a
   camera cut per shot over its frames showing its camera; the second run left no more bindings.

``roundtrip`` (Task 121):

1. ``build`` and ``tests``: as ``combat`` (which runs these too), the plugin's automation tests
   with ``BlenderAgent.Readback.Library`` (``AgentReadbackLibrary``: physics bodies by shape,
   collision by shape, sockets, an unbuilt mesh's levels, and None read as nothing with a warning
   each) and ``BlenderAgent.Lod.ScreenSizes`` (``AgentLodLibrary.SetScreenSizes``, which the
   import script uses for a skeletal mesh's LOD screen sizes: 5.9's Python cannot set them).
2. ``prop``: the installed build makes a crate with lightmap UVs, two LOD levels, convex collision
   and a socket, exports it for UE5 and runs ``export.verify(manifest, unreal=True)``
   (``BLENDER_AGENT_UE_PROJECT`` is ``--project``): every check passes and ``roundtrip.run`` finds
   no mismatch with what Unreal holds after the export's own script (``roundtrip_ue.py``).
3. ``character``: the primitive humanoid on the UE mannequin rig, skinned, with a ``Smile`` shape
   key on both LOD levels, a hair chain of springs against a head collider, a ragdoll and a
   slash marked with a sound event, toon-shaded, exported with ``toon``, ``physics`` and
   ``springs``; ``verify`` passes and ``roundtrip.run(render=True)`` finds no mismatch. Its
   front screenshot beside Blender's TOON view is ``<out>/roundtrip/character/ue/roundtrip_sheet.png``
   (only recorded when the editor has no offscreen device).

``layout`` (Phase D's validation of Tasks 115 and 116):

1. ``export``: the installed build makes a block whose top corner no turn maps onto another, exports
   it for UE5 with a socket there, and places it six times (turned about every axis, one scaled
   unevenly) over four cells of 4 m; a WALL_WINDOW and a PILLAR kit piece, the wall textured with a
   tiling stripes image and the pillar a flat colour, become one HLOD proxy (``hlod.merge_proxy``)
   exported with its baked texture; ``export_layout`` writes the level, skipping the proxy (a
   stand-in). ``verify`` passes for both, and the proxy's baked colour is within ``COLOUR_LIMIT``
   (mean CIE76) of the kit pieces' at each face's centre (the image at the nearest wall point's
   UV, or the pillar's colour).
2. ``import``: ``check_layout_import.py`` runs both assets' scripts, then the layout's (no plugin
   needed): both meshes and the proxy's texture import; there is an actor per cell, at its corner;
   every placement is an instance; and Unreal's own reading of each block instance's transform
   puts the socket's point within ``LAYOUT_TOLERANCE`` cm of where Blender has the corner.

``lyra`` (Task 122): ResonantHorizon's Lyra as ``validate_gap5.py``'s Phase D steps left her (toon
look, three LODs with her 57 shape keys, a ragdoll, a slash with a sound event, springs on her
hair, scarf and coat tails), from ``--lyra`` (the export step's folder, holding her
``manifest.json`` and ``lyra.blend``): ``verify`` passes and ``roundtrip.run`` (with a render
unless ``--no-render``) finds no mismatch. Without ``--lyra`` the check is skipped.

Results go to ``<out>/results_ue.json`` (default out: ``~/BlenderAgent/bench-out/gap5_ue``).
Exit code 0 when every step passed.
"""

import argparse
import functools
import json
import os
import subprocess
import sys
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS / "unreal"))

import ue

ROOT = TOOLS.parent.parent
MODULES = ROOT / "scripts" / "modules"
BLENDER = Path(os.environ.get("BLENDER_AGENT_BIN", "~/BlenderAgent/install/blender-5.3-agent/blender")).expanduser()
DEFAULT_PROJECT = Path("~/BlenderAgent/ue/AgentCheck").expanduser()
DEFAULT_OUT = Path("~/BlenderAgent/bench-out/gap5_ue").expanduser()
#: The exported asset's name (``MI_<NAME>``, ``import_<NAME>.py``).
NAME = "AgentHead"
#: The render's light, toward it in Unreal's axes: from the head's left, a little in front and above
#: (Blender's is the same with y negated).
LIGHT = (1.0, 0.3, 0.4)
#: The second light, from the head's right (``LIGHT`` mirrored).
LIGHT_RIGHT = (-1.0, 0.3, 0.4)
#: How far Unreal's brightness ratio of the head's lit half to its other half may be from
#: ``agent.toon.shade``'s (perspective against orthographic views: 1.13 against 1.17 when built).
RATIO_TOLERANCE = 0.1
#: Most mean luminance change between the two shots lit from the left for them to have settled.
SETTLED = 2.0 / 255.0
#: Log categories whose errors mean a material's shaders did not compile.
SHADER_LOGS = ("LogShaderCompilers", "LogMaterial")
#: Tolerance of parameter values read back from Unreal (stored as floats; colours as given).
TOLERANCE = 1e-4

#: Blender side of the ``toon`` export (run with ``--python``; its folder is the argument after --).
_EXPORT = '''
import sys
sys.path.insert(0, @MODULES@)
for _name in [m for m in sys.modules if m == "agent" or m.startswith("agent.")]:
    del sys.modules[_name]
import json
from pathlib import Path
import bpy
import numpy as np
import agent
from agent import export
from mathutils import Vector

out = Path(sys.argv[sys.argv.index("--") + 1])
maps = out / "maps"
maps.mkdir(parents=True, exist_ok=True)


def image(path, colour, data):
    picture = bpy.data.images.new(path.stem, 8, 8, alpha=True)
    if data:
        picture.colorspace_settings.name = "Non-Color"
    picture.pixels.foreach_set(np.tile(np.array(colour, dtype=np.float32), 64))
    picture.filepath_raw = str(path)
    picture.file_format = "PNG"
    picture.save()
    return picture


def painted_ilm(path):
    """Quarters: specular on the lower half and ramp tint 1 on the upper, threshold 0.35 on the
    left half and 0.6 on the right (alpha 0 with colour: Unreal's PNG import keeps it)."""
    picture = bpy.data.images.new(path.stem, 8, 8, alpha=True)
    picture.colorspace_settings.name = "Non-Color"
    rows, columns = np.mgrid[0:8, 0:8]
    values = np.stack([(rows < 4) * 1.0, np.where(columns < 4, 0.35, 0.6), np.zeros((8, 8)), (rows >= 4) * 1.0],
                      axis=-1)
    picture.pixels.foreach_set(values.astype(np.float32).ravel())
    picture.filepath_raw = str(path)
    picture.file_format = "PNG"
    picture.save()
    return picture


bpy.ops.wm.read_factory_settings(use_empty=True)
head = agent.retopo.anime_head(subdivisions=1)
skin = image(maps / "skin.png", (0.9, 0.75, 0.7, 1.0), False)
ilm = painted_ilm(maps / "ilm.png")
sdf = agent.face_sdf.bake(head, size=256, face_group="face", filepath=str(maps / "sdf.png"))
# Hair strands with settings of their own, inside the head where no camera sees them: their
# material slot gets its own instance, MI_<name>_Strands, cut by their tip alpha (Masked) and lit
# by an angel ring; the head gets their shadow mask (white: from inside, they shadow nothing).
centre = sum((head.matrix_world @ Vector(corner) for corner in head.bound_box), Vector()) / 8.0
guides = [[tuple(centre + Vector((0.004 * k - 0.01, 0.0, 0.01 - 0.01 * t))) for t in (0.0, 0.5, 1.0)]
          for k in range(6)]
strands = agent.hair.strands(guides, kind="RIBBON", width=0.004, name="Strands")
ring_uv = agent.hair.highlight_uvs(strands, head)
_ = agent.hair.highlight_texture(64, filepath=str(maps / "ring.png"))
ring = bpy.data.images.load(str(maps / "ring.png"))
alpha = agent.hair.tip_alpha(strands)
shadow = agent.hair.shadow_mask(head, strands, size=256, filepath=str(maps / "hair_shadow.png"))
agent.toon.setup(head, base_color=skin.name, ilm=ilm.name, sdf=sdf.name, face_group="face", hair_shadow=shadow.name,
                 ramp_tints=((1.0, 0.9, 0.9, 1.0), (0.8, 0.8, 1.0, 1.0)))
agent.toon.setup(strands, highlight=ring.name, highlight_uv=ring_uv, alpha_attribute=alpha,
                 shadow_tint=(0.2, 0.3, 0.6, 1.0), outline_color=(1.0, 0.0, 0.0, 1.0), ramp_tints=((0.5, 0.5, 1.0, 1.0),))
# Lace, also inside the head, shaded by its own texture and cut by that texture's alpha
# (AlphaFromBaseColor): its slot gets MI_<name>_Lace, Masked, with the lace as its BaseColor.
from agent.garment import details
lace = details.lace([tuple(centre + Vector((-0.01, 0.0, -0.02))), tuple(centre + Vector((0.01, 0.0, -0.02)))],
                    width=0.01, texture_size=64, filepath=str(maps / "lace.png"), name="Lace")
lace_image = next(n.image for n in lace.active_material.node_tree.nodes if n.type == 'TEX_IMAGE')
agent.toon.setup(lace, base_color=lace_image.name, alpha_from_base_color=True)
manifest = export.export_asset([head, strands, lace], target="UE5", out_dir=str(out / "ue"), name=@NAME@,
                               textures={"base_color": str(maps / "skin.png"), "face_sdf": str(maps / "sdf.png")},
                               toon=True, lods=False)
folder = Path(manifest["manifest_path"]).parent
check = export.verify(manifest["manifest_path"])
shots = {}
for side, light in @LIGHTS@.items():
    pixels = agent.snapshot.view_pixels([head], "front", "TOON", size=512, light=light)
    shot = bpy.data.images.new(f"blender_lit_{side}", 512, 512, alpha=True)
    shot.pixels.foreach_set((pixels.astype(np.float32) / 255.0).ravel())
    shot.filepath_raw = str(out / f"blender_lit_{side}.png")
    shot.file_format = "PNG"
    shot.save()
    shots[side] = shot.filepath_raw
print("AGENT_EXPORT " + json.dumps({"manifest": manifest["manifest_path"], "script": str(folder / manifest["script"]),
                                    "toon": str(folder / manifest["toon"]), "verify_ok": check["ok"],
                                    "verify_failed": check["failed"], "verify_toon": check["toon"],
                                    "blender_shots": shots}))
'''


#: Blender side of the ``combat`` export (run with ``--python``; its folder is the argument after --).
_COMBAT_EXPORT = '''
import sys
sys.path[:0] = [@MODULES@, @TESTS@]
for _name in [m for m in sys.modules if m == "agent" or m.startswith("agent.")]:
    del sys.modules[_name]
import dataclasses
import json
from pathlib import Path
import bmesh
import bpy
from agent import export
from agent.motion import combat
from mocap_rigs import Body, build, key_walk, ue

out = Path(sys.argv[sys.argv.index("--") + 1])
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.scene.render.fps = 30
body = Body(arm_angle=45.0, root=True)
rig = build("Rig", ue, body)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode='EDIT')
hand = rig.data.edit_bones["hand_r"]
sword = rig.data.edit_bones.new("sword")
sword.head, sword.tail, sword.parent = hand.tail, hand.tail + (hand.tail - hand.head).normalized() * 0.8, hand
bpy.ops.object.mode_set(mode='OBJECT')
rig.pose.bones["sword"].rotation_mode = 'QUATERNION'
mesh = bpy.data.meshes.new("Fighter")
bm = bmesh.new()
bm.loops.layers.uv.new("UVMap")
bmesh.ops.create_cube(bm, size=0.3, calc_uvs=True)
bmesh.ops.translate(bm, verts=list(bm.verts), vec=(0.0, 0.0, 1.0))
bm.to_mesh(mesh)
bm.free()
box = bpy.data.objects.new("Fighter", mesh)
bpy.context.scene.collection.objects.link(box)
box.vertex_groups.new(name="pelvis").add(list(range(len(mesh.vertices))), 1.0, 'REPLACE')
box.modifiers.new("Armature", 'ARMATURE').object = rig

slash = combat.attack(rig, "SLASH_H", weapon_bone="sword")
opener = dataclasses.replace(combat.move_of(slash), events=((10, "sfx", {"sound": "swing"}),),
                             cancel_windows=((12, 20, ("Slash_V",)),))
combat.mark(slash, opener)
follow = combat.attack(rig, "SLASH_V", weapon_bone="sword")
for action in (slash, follow):
    action.use_fake_user = True
rig.animation_data.action = None  # key_walk keys the action that plays
key_walk(rig, body)
walk = rig.animation_data.action
walk.name, walk.use_fake_user = "Walk", True
combat.root_motion(walk, rig)
rig.animation_data.action = None
manifest = export.export_asset([box], target="UE5", out_dir=str(out / "ue"), lods=False,
                               animations=["Slash_H", "Slash_V", "Walk"])
folder = Path(manifest["manifest_path"]).parent
combo = combat.combo([(slash, opener), (follow, combat.move_of(follow))])
written = combat.export_combo(combo, folder / "Fighter.combo.json")
check = export.verify(manifest["manifest_path"])
events = {a["action"]: str(folder / a["events"]) for a in manifest["animations"] if a.get("events")}
print("AGENT_EXPORT " + json.dumps({"manifest": manifest["manifest_path"], "script": str(folder / manifest["script"]),
                                    "events": events, "combo": written["path"], "verify_ok": check["ok"],
                                    "verify_failed": check["failed"]}))
'''


class Step:
    """One step's record: ok, its problems, what it found and how long it took."""

    name: str
    problems: list[str]
    found: dict[str, Any]
    start: float
    stop: float | None
    skipped: str

    def __init__(self, name: str) -> None:
        self.name = name
        self.problems = []
        self.found = {}
        self.start = time.monotonic()
        self.stop = None
        self.skipped = ""

    def end(self) -> None:
        if self.stop is None:
            self.stop = time.monotonic()

    def need(self, condition: bool, problem: str) -> bool:
        if not condition:
            self.problems.append(problem)
        return condition

    def record(self) -> dict[str, Any]:
        return {"ok": not self.problems, "problems": self.problems, "skipped": self.skipped,
                "seconds": round((self.stop or time.monotonic()) - self.start, 1), **self.found}


def export_head(out: Path, step: Step) -> dict[str, Any] | None:
    """The Blender export (step 1): what it printed, or None when it failed."""
    script = out / "export_head.py"
    lights = {side: (x, -y, z) for side, (x, y, z) in (("left", LIGHT), ("right", LIGHT_RIGHT))}  # Blender's axes
    _ = script.write_text(_EXPORT.replace("@MODULES@", repr(str(MODULES))).replace("@NAME@", repr(NAME))
                          .replace("@LIGHTS@", repr(lights)), encoding="utf-8")
    line = [str(BLENDER), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(script),
            "--", str(out)]
    done = subprocess.run(line, capture_output=True, text=True, timeout=900, check=False)
    log = out / "export_head.log"
    _ = log.write_text(done.stdout + done.stderr, encoding="utf-8")
    printed = [json.loads(text[len("AGENT_EXPORT "):]) for text in done.stdout.splitlines()
               if text.startswith("AGENT_EXPORT ")]
    if not step.need(done.returncode == 0 and len(printed) == 1, f"the Blender export failed (see {log})"):
        return None
    found = cast(dict[str, Any], printed[0])
    _ = step.need(bool(found["verify_ok"]), f"verify failed: {found['verify_failed']}")
    _ = step.need(found["verify_toon"] == {"present": True, "missing_textures": []},
                  f"verify's toon: {found['verify_toon']}")
    step.found.update(found)
    return found


def note_errors(step: Step, errors: Sequence[str], log: Path | None = None) -> None:
    """Record a run's error lines (the first 20 of each kind): Python's and the shader
    compilers' (``SHADER_LOGS``) fail the step; the rest are only recorded."""
    python = [e for e in errors if "LogPython" in e]
    other = [e for e in errors if "LogPython" not in e]
    shaders = [e for e in other if any(name in e for name in SHADER_LOGS)]
    step.found.update({"python_errors": python[:20], "other_errors": other[:20]})
    where = f" in {log}" if log is not None else ""
    _ = step.need(not python, f"Python errors{where}")
    _ = step.need(not shaders, f"shader compiler errors{where}: {shaders[:3]}")


def run_in_ue(step: Step, project: Path, script: str, args: Mapping[str, str] | None = None) -> list[dict[str, Any]]:
    """Run ``tools/agent/unreal/<script>`` in Unreal with a renderer: its reports."""
    run = ue.run_script(project, TOOLS / "unreal" / script, args=args, render=True)
    step.found.update({"log": str(run.log), "returncode": run.returncode, "ue_seconds": round(run.seconds, 1)})
    _ = step.need(run.returncode == 0, f"Unreal exited with {run.returncode} (log {run.log})")
    note_errors(step, run.errors, run.log)
    return cast(list[dict[str, Any]], ue.results(run.log.read_text(encoding="utf-8", errors="replace").splitlines()))


def _missing(names: Mapping[str, Sequence[str]], contract: Mapping[str, Any]) -> list[str]:
    """Contract parameters ``names`` (by kind, as the material library lists them) lacks."""
    kinds = {"scalars": "scalar", "vectors": "vector", "textures": "texture", "flags": "static_switch"}
    return sorted(key for group, kind in kinds.items() for key in contract[group] if key not in names.get(kind, ()))


def check_master(step: Step, reports: list[dict[str, Any]], contract: Mapping[str, Any]) -> None:
    by_step: dict[str, list[dict[str, Any]]] = {}
    for item in reports:
        by_step.setdefault(str(item.get("step")), []).append(item)
    done = by_step.get("done", [{}])[-1]
    _ = step.need(bool(done.get("ok")), f"build_toon_master did not finish: {done.get('error', 'no report')}")
    pins = by_step.get("pins", [{}])[-1]
    step.found["toon_bsdf_pins"] = pins.get("inputs")
    materials = {str(m["name"]): m for m in by_step.get("material", [])}
    for name in ("M_AgentToon", "M_AgentOutline"):
        material = materials.get(name)
        if not step.need(material is not None, f"{name} was not built"):
            continue
        assert material is not None
        _ = step.need(not material["errors"], f"{name} does not compile: {material['errors']}")
        _ = step.need(int(material.get("pixel_instructions") or 0) > 0,
                      f"{name} has no compiled pixel shader (0 instructions)")
        step.found[name] = {"errors": material["errors"], "parameters": material["parameters"],
                            "pixel_instructions": material["pixel_instructions"]}
    if "M_AgentToon" in materials:
        missing = _missing(materials["M_AgentToon"]["parameters"], contract)
        _ = step.need(not missing, f"M_AgentToon lacks contract parameters {missing}")
    if "M_AgentOutline" in materials:
        names = materials["M_AgentOutline"]["parameters"]
        _ = step.need("OutlineWidth" in names["scalar"] and "OutlineColor" in names["vector"],
                      f"M_AgentOutline lacks OutlineWidth or OutlineColor: {names}")


def _close(a: Sequence[float], b: Sequence[float]) -> bool:
    return len(a) == len(b) and all(abs(float(x) - float(y)) <= TOLERANCE for x, y in zip(a, b, strict=True))


def slot_key(name: object) -> str:
    """A material or slot name as compared (the import script's ``_slot_key``): Unreal may
    rewrite characters an FBX name carries."""
    return "".join(c if c.isalnum() else "_" for c in str(name)).lower()


def _held_otherwise(values: Mapping[str, Any], contract: Mapping[str, Any]) -> list[str]:
    """The contract parameters an instance's ``values`` (as check_toon_import reads them) differ in."""
    wrong = [k for k, v in contract["scalars"].items() if not _close([values["scalars"][k]], [v])]
    wrong += [k for k, v in contract["vectors"].items() if not _close(values["vectors"][k], v)]
    wrong += [k for k, v in contract["flags"].items() if bool(values["flags"][k]) != bool(v)]
    for key, entry in contract["textures"].items():
        stem = Path(str(entry["file"])).stem
        held = values["textures"].get(key)
        if held is None or not str(held).endswith(f"/{stem}.{stem}"):
            wrong.append(key)
    return sorted(wrong)


#: The toon contract's UV channels, each read by the material when 0 or over.
_UV_SCALARS = ("FaceMaskUV", "HighlightUV", "AlphaUV")

def check_import(step: Step, reports: list[dict[str, Any]], contract: Mapping[str, Any],
                 manifest: Mapping[str, Any]) -> None:
    """MI_<NAME> is M_AgentToon's with every contract parameter at its value, and every slot of
    the mesh holds the instance (and ``_Outline`` overlay) its material's entry in the
    contract's ``materials`` names (MI_<NAME> for a slot it does not name), each instance with
    its entry's values and, where its alpha cuts (``AlphaFromAttribute``, ``AlphaFromBaseColor``),
    blend mode Masked at clip 0.5 (otherwise not Masked); every UV channel an instance reads
    (``_UV_SCALARS``) is on the mesh and none of its LODs generates lightmap UVs into it (the
    mesh's lightmap index alone is not checked: past Lightmass's 4 channels Unreal clamps it to 3)."""
    found = [r for r in reports if r.get("step") == "import"]
    if not step.need(bool(found) and "error" not in found[-1],
                     f"the import failed: {found[-1].get('error') if found else 'no report'}"):
        return
    result = found[-1]
    step.found.update({k: result[k] for k in ("instance", "parent", "mesh", "values")})
    _ = step.need(str(result["parent"]).endswith(".M_AgentToon"), f"MI_{NAME}'s parent is {result['parent']}")
    missing = _missing(result["names"], contract)
    _ = step.need(not missing, f"MI_{NAME} lacks contract parameters {missing}")
    wrong = _held_otherwise(result["values"], contract)
    _ = step.need(not wrong, f"MI_{NAME} holds other values for {wrong}: {result['values']}")
    primary: dict[str, Any] = {**contract, "instance": f"MI_{NAME}"}
    entries = {slot_key(material): entry for material, entry in contract.get("materials", {}).items()}
    instances = result.get("instances", {})
    for entry in {str(e["instance"]): e for e in entries.values()}.values():
        name = str(entry["instance"])
        made = instances.get(name)
        if not step.need(made is not None, f"the import made no {name}"):
            continue
        _ = step.need(str(made["parent"]).endswith(".M_AgentToon"), f"{name}'s parent is {made['parent']}")
        wrong = _held_otherwise(made["values"], entry)
        _ = step.need(not wrong, f"{name} holds other values for {wrong}: {made['values']}")
        held_cut = made.get("cut")
        if not step.need(held_cut is not None, f"{name}: the import reported no blend mode"):
            continue
        if entry["flags"].get("AlphaFromAttribute", False) or entry["flags"].get("AlphaFromBaseColor", False):
            clip = held_cut["clip"]
            _ = step.need(bool(held_cut["masked"]) and clip is not None and _close([clip], [0.5]),
                          f"{name} is cut by its alpha but is not Masked at clip 0.5: {held_cut}")
        else:
            _ = step.need(not held_cut["masked"], f"{name} is Masked though its alpha cuts nothing: {held_cut}")
    mesh = result["mesh"]
    slots = mesh.get("slots", [])
    _ = step.need(bool(slots), f"the mesh has no material slots: {mesh}")
    for slot in slots:
        name = str(entries.get(slot_key(slot["name"]), primary)["instance"])
        _ = step.need(str(slot["material"]).endswith(f".{name}"),
                      f"slot {slot['name']} holds {slot['material']}, not {name}")
        _ = step.need(str(slot["overlay"]).endswith(f".{name}_Outline"),
                      f"slot {slot['name']}'s overlay is {slot['overlay']}, not {name}_Outline")
    if manifest.get("kind") == "static":
        uv = mesh["uv"]
        written = uv.get("written")  # None from a check script that does not report it: fails
        for entry in {str(e["instance"]): e for e in (primary, *entries.values())}.values():
            for key in _UV_SCALARS:
                channel = int(entry["scalars"].get(key, -1))
                _ = step.need(channel < 0 or (uv["channels"] > channel and written is not None
                                              and channel not in written),
                              f"{entry['instance']}'s {key} {channel} is not on the mesh or gets lightmap UVs: {uv}")


#: Blender side of reading screenshots: each PNG's luminance (Rec. 709 weights of its stored
#: values, rows top to bottom) saved beside it as ``<name>.npy``.
_LUMINANCE = '''
import sys
import bpy
import numpy as np

for name in sys.argv[sys.argv.index("--") + 1:]:
    picture = bpy.data.images.load(name)
    width, height = picture.size
    pixels = np.empty(width * height * 4, dtype=np.float32)
    picture.pixels.foreach_get(pixels)
    rgb = pixels.reshape(height, width, 4)[::-1, :, :3]
    np.save(name[:-len(".png")] + ".npy", rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32))
'''


def luminance(files: Sequence[Path]) -> list[npt.NDArray[np.float64]]:
    """Each screenshot's luminance in 0-1, rows top to bottom (read by Blender)."""
    script = files[0].parent / "luminance.py"
    _ = script.write_text(_LUMINANCE, encoding="utf-8")
    line = [str(BLENDER), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(script),
            "--", *(str(f) for f in files)]
    done = subprocess.run(line, capture_output=True, text=True, timeout=300, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"Blender could not read the screenshots: {done.stdout[-2000:]}{done.stderr[-2000:]}")
    return [np.load(f.with_suffix(".npy")).astype(np.float64) for f in files]


def lit_ratio(image: npt.NDArray[np.float64]) -> tuple[float, float]:
    """Mean luminance of the head's half on the character's left (the image's right) and of its
    other half; the head is what differs from the corners' colour."""
    corners = np.array([image[0, 0], image[0, -1], image[-1, 0], image[-1, -1]])
    head = np.abs(image - np.median(corners)) > 0.03
    if int(head.sum()) < 1000:
        raise ValueError("the head is not in the picture")
    columns = np.nonzero(head.any(axis=0))[0]
    middle = int((columns[0] + columns[-1]) // 2)
    return float(image[:, middle:][head[:, middle:]].mean()), float(image[:, :middle][head[:, :middle]].mean())


def judge_render(step: Step, shots: Mapping[str, npt.NDArray[np.float64]]) -> None:
    """
    Judge Unreal's screenshots (luminance: ``left_a``, ``left_b`` 30 seconds later, and
    ``right``) against ``agent.toon.shade``'s (``blender_left``, ``blender_right``): the two
    shots lit from the left alike (``SETTLED``), and for each light the ratio of the head's
    halves (its left over its right) above 1 lit from the left, below 1 from the right, and
    within ``RATIO_TOLERANCE`` of Blender's.
    """
    change = float(np.abs(shots["left_a"] - shots["left_b"]).mean())
    step.found.update({"settled": change < SETTLED, "change": round(change, 4)})
    _ = step.need(change < SETTLED, f"the shots did not settle: the two lit from the left differ by {change:.4f}")
    for side, unreal, blender in (("left", "left_b", "blender_left"), ("right", "right", "blender_right")):
        try:
            left, right = lit_ratio(shots[unreal])
            blender_left, blender_right = lit_ratio(shots[blender])
        except ValueError as ex:
            _ = step.need(False, f"lit from the {side}: {ex}")
            continue
        ratio, expected = left / right, blender_left / blender_right
        step.found.update({f"ratio_{side}": round(ratio, 3), f"blender_ratio_{side}": round(expected, 3)})
        brighter = ratio > 1.0 if side == "left" else ratio < 1.0
        _ = step.need(brighter and abs(ratio - expected) <= RATIO_TOLERANCE,
                      f"lit from the {side}, the head's halves are {left:.3f} (its left) and {right:.3f}: ratio "
                      f"{ratio:.3f}, toon.shade's {expected:.3f}")


def check_render(step: Step, reports: list[dict[str, Any]], blender_shots: Mapping[str, str]) -> None:
    found = [r for r in reports if r.get("step") == "render"]
    if not found:
        step.skipped = "no render report"
        return
    result = found[-1]
    if not result.get("ok"):
        if "no offscreen device" in str(result.get("error", "")):
            step.skipped = str(result["error"])
            return
        _ = step.need(False, f"the render failed: {result.get('error')}")
        return
    files = {Path(str(f)).stem.removeprefix("lit_"): Path(str(f)) for f in result.get("files", [])}
    if not step.need(sorted(files) == ["left_a", "left_b", "right"], f"the render wrote {sorted(files)}"):
        return
    paths = {**files, **{f"blender_{side}": Path(path) for side, path in blender_shots.items()}}
    step.found.update({"files": {k: str(v) for k, v in paths.items()}})
    judge_render(step, dict(zip(paths, luminance(list(paths.values())), strict=True)))


def toon(out: Path, project: Path, render: bool) -> list[Step]:
    steps: list[Step] = []
    folder = out / "toon"
    folder.mkdir(parents=True, exist_ok=True)

    def begin(name: str) -> Step:
        if steps:
            steps[-1].end()
        steps.append(Step(name))
        return steps[-1]

    try:
        return _toon(folder, project, render, begin, steps)
    finally:
        if steps:
            steps[-1].end()


def _toon(folder: Path, project: Path, render: bool, begin: Callable[[str], Step], steps: list[Step]) -> list[Step]:
    exported = export_head(folder, begin("export"))
    if exported is None:
        return steps
    contract = cast(dict[str, Any], json.loads(Path(exported["toon"]).read_text(encoding="utf-8")))
    manifest = cast(dict[str, Any], json.loads(Path(exported["manifest"]).read_text(encoding="utf-8")))
    project_file = ue.make_project(project)
    step = begin("master")
    check_master(step, run_in_ue(step, project_file, "build_toon_master.py"), contract)
    if step.problems:
        return steps
    step = begin("import")
    args = {"script": str(exported["script"]), "light": ",".join(str(v) for v in LIGHT),
            "light_right": ",".join(str(v) for v in LIGHT_RIGHT)}
    if render:
        args["shots"] = str(folder / "shots")
    reports = run_in_ue(step, project_file, "check_toon_import.py", args)
    check_import(step, reports, contract, manifest)
    if render:
        check_render(begin("render"), reports, cast(dict[str, str], exported["blender_shots"]))
    return steps


#: The code plugin the springs check builds, and the prefix of its automation tests.
PLUGIN = "BlenderAgentRuntime"
SPRING_TESTS = "BlenderAgent.Springs"
#: Every one of its tests: all must run and pass.
SPRING_TEST_NAMES = ("Settle", "Collide", "Pose", "Json", "Import")


def build_and_test(project: Path, tests: str, names: Sequence[str], *,
                   exact: bool = True) -> tuple[list[Step], Path | None]:
    """Make the project with the plugin, build it, then run its automation tests whose names start
    with ``tests`` (no renderer): the steps, and the project when every test ran and passed. With
    ``exact``, the tests that ran must be ``names``; without, they must include them (the plugin's
    later tests, which run beside them, must pass as well)."""
    project_file = ue.make_project(project, plugins=(PLUGIN,))
    steps = [Step("build")]
    try:
        built = ue.build_plugins(project_file)
    except RuntimeError as refused:  # It would have changed the engine: nothing was built.
        _ = steps[0].need(False, str(refused))
        steps[0].end()
        return steps, None
    steps[0].found.update({"log": str(built.log), "returncode": built.returncode, "build_seconds": round(built.seconds, 1),
                           "retried": built.retried, "errors": built.errors[:20]})
    ok = steps[0].need(built.returncode == 0, f"the build failed with {built.returncode} (see {built.log})")
    steps[0].end()
    if not ok:
        return steps, None
    step = Step("tests")
    steps.append(step)
    run = ue.run_automation(project_file, tests)
    lines = run.log.read_text(encoding="utf-8", errors="replace").splitlines()
    results = ue.automation_results(lines)
    step.found.update({"log": str(run.log), "returncode": run.returncode, "ue_seconds": round(run.seconds, 1),
                       "results": results, "tips": [line.strip() for line in lines if "cm apart" in line][:4]})
    expected = {f"{tests}.{name}" for name in names}
    if exact:
        _ = step.need(set(results) == expected, f"tests that ran: {sorted(results)}, not {sorted(expected)}")
    else:
        _ = step.need(expected <= set(results), f"tests that did not run: {sorted(expected - set(results))}")
    failed = sorted(name for name, result in results.items() if result != "Success")
    _ = step.need(not failed, f"failed: {failed} (see {run.log})")
    _ = step.need(run.returncode == 0, f"Unreal exited with {run.returncode} (log {run.log})")
    step.end()
    return steps, project_file if not step.problems else None


def springs(out: Path, project: Path, render: bool) -> list[Step]:
    """Build the plugin in the project, then run its automation tests (no renderer either way)."""
    del out, render  # Nothing to write but the logs, which are the project's; no screenshots.
    steps, _ = build_and_test(project, SPRING_TESTS, SPRING_TEST_NAMES)
    return steps


#: Every automation test of the plugin (``BlenderAgent.*``): springs', the montage library's, and
#: the readback and LOD libraries' (Task 121).
PLUGIN_TEST_NAMES = (*(f"Springs.{name}" for name in SPRING_TEST_NAMES), "Montage.Sections", "Readback.Library",
                     "Lod.ScreenSizes")
#: Seconds a notify's time in Unreal may differ from the events file's.
EVENT_TOLERANCE = 2e-3
#: Montage Notify and Montage Notify Window, the classes the import gives markers and windows.
NOTIFY_CLASSES = ("AnimNotify_PlayMontageNotify", "AnimNotify_PlayMontageNotifyWindow")


def export_combat(out: Path, step: Step) -> dict[str, Any] | None:
    """The Blender export (``combat`` step 1): what it printed, or None when it failed."""
    script = out / "export_combat.py"
    _ = script.write_text(_COMBAT_EXPORT.replace("@MODULES@", repr(str(MODULES)))
                          .replace("@TESTS@", repr(str(ROOT / "tests" / "python" / "agent"))), encoding="utf-8")
    line = [str(BLENDER), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(script),
            "--", str(out)]
    done = subprocess.run(line, capture_output=True, text=True, timeout=900, check=False)
    log = out / "export_combat.log"
    _ = log.write_text(done.stdout + done.stderr, encoding="utf-8")
    printed = [json.loads(text[len("AGENT_EXPORT "):]) for text in done.stdout.splitlines()
               if text.startswith("AGENT_EXPORT ")]
    if not step.need(done.returncode == 0 and len(printed) == 1, f"the Blender export failed (see {log})"):
        return None
    found = cast(dict[str, Any], printed[0])
    _ = step.need(bool(found["verify_ok"]), f"verify failed: {found['verify_failed']}")
    step.found.update(found)
    return found


def _expected_notifies(events: Mapping[str, Any]) -> list[tuple[str, str, float, float]]:
    """The notifies an events file asks for: (class, name, time, duration), in time order."""
    marks = [(NOTIFY_CLASSES[0], str(n["name"]), float(n["time"]), 0.0) for n in events["notifies"]]
    windows = [(NOTIFY_CLASSES[1], str(w["name"]), float(w["time"]), float(w["duration"])) for w in events["windows"]]
    return sorted([*marks, *windows], key=lambda n: (n[2], n[1]))


def check_combat_import(step: Step, reports: list[dict[str, Any]], exported: Mapping[str, Any]) -> None:
    """``combat`` step 3: the notifies, root motion and montage against what Blender wrote."""
    by_step = {str(r.get("step")): r for r in reports}
    if not step.need("sequences" in by_step and "montages" in by_step, f"the check reported {sorted(by_step)}"):
        return
    sequences = cast(dict[str, dict[str, Any]], by_step["sequences"]["sequences"])
    step.found["sequences"] = sequences
    missing = sorted(action for action, found in sequences.items() if found.get("missing"))
    if not step.need(not missing and set(sequences) == {"Slash_H", "Slash_V", "Walk"},
                     f"sequences {sorted(sequences)}, missing {missing}"):
        return
    for action, path in cast(dict[str, str], exported["events"]).items():
        expected = _expected_notifies(cast(dict[str, Any], json.loads(Path(path).read_text(encoding="utf-8"))))
        got = [(str(n["class"]), str(n["name"]), float(n["time"]), float(n["duration"])) for n in sequences[action]["notifies"]]
        same = len(got) == len(expected) and all(
            a[:2] == b[:2] and abs(a[2] - b[2]) <= EVENT_TOLERANCE and abs(a[3] - b[3]) <= EVENT_TOLERANCE
            for a, b in zip(got, expected, strict=True))
        _ = step.need(same, f"{action}'s notifies {got} are not its events file's {expected}")
    _ = step.need("ev:sfx" in {n[1] for n in _expected_notifies(json.loads(Path(exported["events"]["Slash_H"]).read_text(encoding="utf-8")))}
                  and any(n["name"] == "cancel:Slash_V" for n in sequences["Slash_H"]["notifies"]),
                  "Slash_H lacks its sound event or its cancel window")
    roots = {action: bool(found["root_motion"]) for action, found in sequences.items()}
    _ = step.need(roots == {"Slash_H": False, "Slash_V": False, "Walk": True}, f"root motion on: {roots}")
    montages = by_step["montages"]
    step.found["montages"] = montages
    _ = step.need(bool(montages.get("plugin")), "unreal.AgentMontageLibrary is missing: the plugin is not loaded")
    montage = cast(dict[str, Any] | None, cast(dict[str, Any], montages["montages"]).get(Path(exported["combo"]).name))
    if not step.need(montage is not None, f"no montage for {exported['combo']}"):
        return
    assert montage is not None
    _ = step.need(montage["sections"] == ["Slash_H", "Slash_V"], f"sections {montage['sections']}")
    segments = cast(list[dict[str, Any]], montage["segments"])
    paths = [sequences[a]["path"] for a in ("Slash_H", "Slash_V")]
    _ = step.need([s["sequence"] for s in segments] == paths, f"segments {segments}, not {paths}")
    lengths = [float(sequences[a]["length"]) for a in ("Slash_H", "Slash_V")]
    starts = [float(s["start"]) for s in segments]
    _ = step.need(len(starts) == 2 and abs(starts[0]) <= 1e-4 and abs(starts[1] - lengths[0]) <= 1e-3,
                  f"segment starts {starts} for lengths {lengths}")
    _ = step.need(abs(float(montage["length"]) - sum(lengths)) <= 1e-2, f"montage length {montage['length']}, not {sum(lengths)}")


def combat(out: Path, project: Path, render: bool) -> list[Step]:
    """Export the attacks, walk and combo; build the plugin and run its tests; import and check."""
    del render  # The import check needs no renderer.
    folder = out / "combat"
    folder.mkdir(parents=True, exist_ok=True)
    step = Step("export")
    exported = export_combat(folder, step)
    step.end()
    if exported is None:
        return [step]
    # The plugin's later gap lists' tests run beside these, and must pass too.
    built, project_file = build_and_test(project, "BlenderAgent", PLUGIN_TEST_NAMES, exact=False)
    steps = [step, *built]
    if project_file is None:
        return steps
    step = Step("import")
    steps.append(step)
    run = ue.run_script(project_file, TOOLS / "unreal" / "check_combat_import.py", args={"script": str(exported["script"])})
    step.found.update({"log": str(run.log), "returncode": run.returncode, "ue_seconds": round(run.seconds, 1)})
    _ = step.need(run.returncode == 0, f"Unreal exited with {run.returncode} (log {run.log})")
    note_errors(step, run.errors, run.log)
    reports = cast(list[dict[str, Any]], ue.results(run.log.read_text(encoding="utf-8", errors="replace").splitlines()))
    check_combat_import(step, reports, exported)
    step.end()
    return steps


#: Blender side of the ``cinematic`` export (run with ``--python``; its folder is the argument after --).
_CINEMATIC_EXPORT = '''
import sys
sys.path[:0] = [@MODULES@, @TESTS@]
for _name in [m for m in sys.modules if m == "agent" or m.startswith("agent.")]:
    del sys.modules[_name]
import json
from pathlib import Path
import bmesh
import bpy
from agent import cinematic, export
from mocap_rigs import Body, build, key_walk, ue

out = Path(sys.argv[sys.argv.index("--") + 1])
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.scene.render.fps = 30
body = Body(root=True)
rig = build("Rig", ue, body)
mesh = bpy.data.meshes.new("Walker")
bm = bmesh.new()
bm.loops.layers.uv.new("UVMap")
bmesh.ops.create_cube(bm, size=0.3, calc_uvs=True)
bmesh.ops.translate(bm, verts=list(bm.verts), vec=(0.0, 0.0, 1.0))
bm.to_mesh(mesh)
bm.free()
box = bpy.data.objects.new("Walker", mesh)
bpy.context.scene.collection.objects.link(box)
box.vertex_groups.new(name="pelvis").add(list(range(len(mesh.vertices))), 1.0, 'REPLACE')
box.modifiers.new("Armature", 'ARMATURE').object = rig
key_walk(rig, body)
rig.animation_data.action.name = "Walk"
manifest = export.export_asset([box], target="UE5", out_dir=str(out / "Walker"), lods=False, animations=["Walk"])
check = export.verify(manifest["manifest_path"])
rig.location = (1.5, -2.0, 0.0)  # placed and turned in the scene, not in its asset
rig.rotation_euler.z = 0.6
cameras = [cinematic.shot(rig, bone="head", framing="MCU", start=1, end=20),
           cinematic.shot(rig, bone="head", framing="CU", move="ORBIT", start=21, end=40),
           cinematic.shot(rig, bone="head", framing="WS", move="HANDHELD", start=41, end=49, seed=3)]
made = cinematic.sequence(cameras, name="Walkby")
written = cinematic.export_sequence(made, out, actors={"Rig": manifest["manifest_path"]})
folder = Path(manifest["manifest_path"]).parent
print("AGENT_EXPORT " + json.dumps({"manifest": manifest["manifest_path"], "character": str(folder / manifest["script"]),
                                    "sequence": written["path"], "script": written["script"],
                                    "verify_ok": check["ok"], "verify_failed": check["failed"]}))
'''
#: Centimetres a key's place in Unreal may be from the sequence file's.
PLACE_TOLERANCE = 1e-3
#: How far the forward and up a key's rotation makes may be from the file's (unit vectors).
AXIS_TOLERANCE = 1e-4


def export_cinematic(out: Path, step: Step) -> dict[str, Any] | None:
    """The Blender export (``cinematic`` step 1): what it printed, or None when it failed."""
    script = out / "export_cinematic.py"
    _ = script.write_text(_CINEMATIC_EXPORT.replace("@MODULES@", repr(str(MODULES)))
                          .replace("@TESTS@", repr(str(ROOT / "tests" / "python" / "agent"))), encoding="utf-8")
    line = [str(BLENDER), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(script),
            "--", str(out)]
    done = subprocess.run(line, capture_output=True, text=True, timeout=900, check=False)
    log = out / "export_cinematic.log"
    _ = log.write_text(done.stdout + done.stderr, encoding="utf-8")
    printed = [json.loads(text[len("AGENT_EXPORT "):]) for text in done.stdout.splitlines()
               if text.startswith("AGENT_EXPORT ")]
    if not step.need(done.returncode == 0 and len(printed) == 1, f"the Blender export failed (see {log})"):
        return None
    found = cast(dict[str, Any], printed[0])
    _ = step.need(bool(found["verify_ok"]), f"verify failed: {found['verify_failed']}")
    step.found.update(found)
    return found


def _keys_match(got: Sequence[Sequence[Any]], expected: Sequence[Sequence[float]]) -> bool:
    """Transform keys read back (frame, place, forward, up) against the sequence file's."""
    if len(got) != len(expected) or any(len(k) != 10 for k in got):
        return False
    read = np.array(got, dtype=float)
    want = np.array(expected, dtype=float)
    return bool(np.array_equal(read[:, 0], want[:, 0])
                and np.abs(read[:, 1:4] - want[:, 1:4]).max() <= PLACE_TOLERANCE
                and np.abs(read[:, 4:] - want[:, 4:]).max() <= AXIS_TOLERANCE)


def check_sequence(step: Step, reports: list[dict[str, Any]], data: Mapping[str, Any]) -> None:
    """``cinematic`` step 2: the Level Sequence against the sequence file."""
    by_step = {str(r.get("step")): r for r in reports}
    if not step.need("character" in by_step and "sequence" in by_step, f"the check reported {sorted(by_step)}"):
        return
    found = by_step["sequence"]
    step.found["sequence"] = found
    if not step.need(bool(found.get("found")), f"no Level Sequence {found.get('path')}"):
        return
    first, last = cast(list[int], data["frames"])
    _ = step.need(found["rate"] == data["rate"], f"display rate {found['rate']}, not {data['rate']}")
    _ = step.need(found["playback"] == [first, last + 1], f"playback {found['playback']}, not {[first, last + 1]}")
    shots = cast(list[dict[str, Any]], data["shots"])
    actors = cast(list[dict[str, Any]], data["actors"])
    bindings = cast(list[dict[str, Any]], found["bindings"])
    names = [str(b["name"]) for b in bindings]
    expected = [str(s["camera"]) for s in shots] + [str(a["name"]) for a in actors]
    if not step.need(sorted(names) == sorted(expected), f"bindings {names}, not {expected} (after a second run)"):
        return
    by_name = {str(b["name"]): b for b in bindings}
    for shot in shots:
        binding = by_name[str(shot["camera"])]
        where = f"camera {shot['camera']}"
        _ = step.need(binding["class"] == "CineCameraActor", f"{where} is a {binding['class']}")
        _ = step.need(abs(float(binding.get("focal_length", -1.0)) - float(shot["focal_length"])) <= TOLERANCE,
                      f"{where}'s focal length {binding.get('focal_length')}, not {shot['focal_length']}")
        _ = step.need(np.allclose(binding.get("sensor", [0.0, 0.0]), shot["sensor"], atol=TOLERANCE),
                      f"{where}'s filmback {binding.get('sensor')}, not {shot['sensor']}")
        transforms = cast(list[dict[str, Any]], binding["transforms"])
        if not step.need(len(transforms) == 1, f"{where} has {len(transforms)} transform sections"):
            continue
        (transform,) = transforms
        _ = step.need((transform["start"], transform["end"]) == (shot["start"], shot["end"] + 1),
                      f"{where}'s transform over {transform['start']}-{transform['end']}")
        _ = step.need(_keys_match(transform["keys"], shot["keys"]),
                      f"{where}'s keys {transform['keys'][:2]}... are not the file's {shot['keys'][:2]}...")
    for actor in actors:
        binding = by_name[str(actor["name"])]
        where = f"actor {actor['name']}"
        _ = step.need(binding["class"] == "SkeletalMeshActor", f"{where} is a {binding['class']}")
        mesh = str(binding.get("mesh"))
        _ = step.need(mesh.rsplit("/", 1)[0] == actor["destination"] and mesh.rsplit("/", 1)[-1].startswith(actor["mesh"]),
                      f"{where}'s mesh {mesh}, not {actor['destination']}/{actor['mesh']}")
        transforms = cast(list[dict[str, Any]], binding["transforms"])
        place = [[first, *actor["location"], *actor["forward"], *actor["up"]]]
        _ = step.need(len(transforms) == 1 and _keys_match(transforms[0]["keys"], place),
                      f"{where} is placed {[t['keys'] for t in transforms]}, not {place}")
        got = [(str(a["animation"]).rsplit("/", 1)[-1], a["start"], a["end"]) for a in binding["animations"]]
        want = [(str(a["file"]), a["start"], a["end"] + 1) for a in actor["animations"]]
        _ = step.need(len(got) == len(want) and all(g[0].startswith(w[0]) and g[1:] == w[1:]
                                                    for g, w in zip(got, want, strict=True)),
                      f"{where} plays {got}, not {want}")
    cuts = [(c["start"], c["end"], c["camera"]) for c in found["cuts"]]
    want_cuts = [(s["start"], s["end"] + 1, s["camera"]) for s in shots]
    _ = step.need(cuts == want_cuts, f"camera cuts {cuts}, not {want_cuts}")


def cinematic(out: Path, project: Path, render: bool) -> list[Step]:
    """Export the walking character and its sequence; import both in Unreal and read it back."""
    del render  # The check reads the sequence; it renders nothing.
    folder = out / "cinematic"
    folder.mkdir(parents=True, exist_ok=True)
    step = Step("export")
    exported = export_cinematic(folder, step)
    step.end()
    if exported is None:
        return [step]
    steps = [step]
    step = Step("import")
    steps.append(step)
    project_file = ue.make_project(project)
    run = ue.run_script(project_file, TOOLS / "unreal" / "check_sequence_import.py",
                        args={"character": str(exported["character"]), "sequence": str(exported["script"])})
    step.found.update({"log": str(run.log), "returncode": run.returncode, "ue_seconds": round(run.seconds, 1)})
    _ = step.need(run.returncode == 0, f"Unreal exited with {run.returncode} (log {run.log})")
    note_errors(step, run.errors, run.log)
    reports = cast(list[dict[str, Any]], ue.results(run.log.read_text(encoding="utf-8", errors="replace").splitlines()))
    data = cast(dict[str, Any], json.loads(Path(exported["sequence"]).read_text(encoding="utf-8")))
    check_sequence(step, reports, data)
    step.end()
    return steps

#: Blender side of the ``roundtrip`` checks (run with ``--python``; its folder is the argument
#: after --, then ``prop`` or ``character``). The prop goes through ``export.verify(unreal=True)``
#: (the project from ``BLENDER_AGENT_UE_PROJECT``), the character through ``roundtrip.run`` with a
#: render, placed beside Blender's TOON view of it on a sheet. ``_ROUNDTRIP_CASES`` is all of it but
#: the last line, which runs a case.
_ROUNDTRIP_CASES = """
import sys
sys.path[:0] = [@MODULES@, @TESTS@, @UNREAL@]
for _name in [m for m in sys.modules if m == "agent" or m.startswith("agent.")]:
    del sys.modules[_name]
import dataclasses
import json
from pathlib import Path
import bmesh
import bpy
import numpy as np
import agent
from agent import export, rig, uv
from agent.mocap import character
from agent.motion import combat
from agent.rig import physics
from mathutils import Vector

out = Path(sys.argv[sys.argv.index("--") + 1])
case = sys.argv[sys.argv.index("--") + 2]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.scene.render.fps = 30


def prop():
    # A crate cut three ways with one corner pulled out, so its LOD has fewer triangles; lightmap
    # UVs before the LODs (they carry them), convex collision and a socket on top.
    mesh = bpy.data.meshes.new("Crate")
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")
    bmesh.ops.create_cube(bm, size=1.0, calc_uvs=True)
    bmesh.ops.translate(bm, verts=list(bm.verts), vec=(0.0, 0.0, 0.5))
    bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=2, use_grid_fill=True)
    min(bm.verts, key=lambda v: (v.co.y, -v.co.z, -v.co.x)).co = (0.5, -0.8, 1.2)
    bm.to_mesh(mesh)
    bm.free()
    crate = bpy.data.objects.new("Crate", mesh)
    bpy.context.scene.collection.objects.link(crate)
    uv.lightmap(crate, resolution=64)
    manifest = export.export_asset([crate], target="UE5", out_dir=str(out / "ue"), lods=[1.0, 0.5],
                                   collision="CONVEX", sockets=[{"name": "Top", "location": (0.0, 0.0, 1.0)}])
    report = export.verify(manifest["manifest_path"], unreal=True)
    return {"manifest": manifest["manifest_path"], "verify_ok": report["ok"], "verify_failed": report["failed"],
            "roundtrip": report["unreal"]}


def make_hero():
    # The primitive humanoid on the UE mannequin rig, skinned, with a smile, a hair chain of springs
    # against a head collider, a ragdoll, and a slash marked with a sound event; toon-shaded and
    # exported for UE5. validate_gap6_ue.py's gym builds it too.
    from test_rig_physics import mannequin
    arm, body = mannequin()
    body.name = "Hero"
    mesh = body.data
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
    _ = body.shape_key_add(name="Basis", from_mix=False)
    smile = body.shape_key_add(name="Smile", from_mix=False)
    top = max(v.co.z for v in mesh.vertices)
    for v in mesh.vertices:
        if v.co.z > top - 0.12:
            smile.data[v.index].co = v.co + Vector((0.0, -0.01, 0.005))
    head = str(character.characterize(arm).bone("head"))
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode='EDIT')
    bones = arm.data.edit_bones
    start = bones[head].head + Vector((0.0, 0.1, 0.12))
    chain = []
    for i in range(3):
        bone = bones.new(f"hair_{i + 1:02d}")
        bone.head, bone.tail = start + Vector((0.0, 0.0, -0.06 * i)), start + Vector((0.0, 0.0, -0.06 * (i + 1)))
        bone.parent = bones[chain[-1]] if chain else bones[head]
        bone.use_connect = bool(chain)
        chain.append(bone.name)
    bpy.ops.object.mode_set(mode='OBJECT')
    _ = rig.set_spring(arm, chain, rig.SpringSettings(stiffness=0.5))
    rig.set_colliders(arm, [rig.Capsule(head, 0.09, Vector(), Vector((0.0, 0.1, 0.0)))])
    _ = physics.ragdoll(arm, body)
    slash = combat.attack(arm, "SLASH_H", name="Slash")
    combat.mark(slash, dataclasses.replace(combat.move_of(slash), events=((10, "sfx", {"sound": "swing"}),)))
    slash.use_fake_user = True
    arm.animation_data.action = None
    maps = out / "maps"
    maps.mkdir(parents=True, exist_ok=True)
    skin = bpy.data.images.new("skin", 8, 8, alpha=True)
    skin.pixels.foreach_set(np.tile(np.array((0.9, 0.75, 0.7, 1.0), dtype=np.float32), 64))
    skin.filepath_raw, skin.file_format = str(maps / "skin.png"), "PNG"
    skin.save()
    agent.toon.setup(body, base_color=skin.name)
    return export.export_asset([body], target="UE5", out_dir=str(out / "ue"), lods=[1.0, 0.5],
                               animations=["Slash"], textures={"base_color": str(maps / "skin.png")},
                               toon=True, physics=True, springs=True)


def hero():
    manifest = make_hero()
    report = export.verify(manifest["manifest_path"])
    import roundtrip
    result = roundtrip.run(manifest["manifest_path"], project=Path(@PROJECT@), render=True)
    return {"manifest": manifest["manifest_path"], "verify_ok": report["ok"], "verify_failed": report["failed"],
            "roundtrip": result}
"""
_ROUNDTRIP_EXPORT = _ROUNDTRIP_CASES + """

print("AGENT_EXPORT " + json.dumps(prop() if case == "prop" else hero()))
"""

#: Seconds a round-trip case may take: an export, the plugin build and an editor run (with a
#: render and the shaders it compiles for the character).
ROUNDTRIP_TIMEOUT = 3600


def roundtrip_case(out: Path, project: Path, case: str, step: Step) -> None:
    """One ``roundtrip`` case in the installed build: its export, then the round-trip; the step
    fails on anything ``verify`` failed or any mismatch."""
    script = out / "export_roundtrip.py"
    _ = script.write_text(_ROUNDTRIP_EXPORT.replace("@MODULES@", repr(str(MODULES)))
                          .replace("@TESTS@", repr(str(ROOT / "tests" / "python" / "agent")))
                          .replace("@UNREAL@", repr(str(TOOLS / "unreal"))).replace("@PROJECT@", repr(str(project))),
                          encoding="utf-8")
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    line = [str(BLENDER), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(script),
            "--", str(folder), case]
    env = {**os.environ, "BLENDER_AGENT_UE_PROJECT": str(project)}
    done = subprocess.run(line, capture_output=True, text=True, timeout=ROUNDTRIP_TIMEOUT, check=False, env=env)
    log = folder / "export.log"
    _ = log.write_text(done.stdout + done.stderr, encoding="utf-8")
    printed = [json.loads(text[len("AGENT_EXPORT "):]) for text in done.stdout.splitlines()
               if text.startswith("AGENT_EXPORT ")]
    if not step.need(done.returncode == 0 and len(printed) == 1, f"the {case} case failed (see {log})"):
        return
    found = cast(dict[str, Any], printed[0])
    step.found.update(found)
    judge_roundtrip(step, found)


def judge_roundtrip(step: Step, found: Mapping[str, Any]) -> None:
    """A case's verdict: ``verify`` passed apart from the round-trip's own checks, and the
    round-trip found no mismatch (a render that could not be taken is only recorded)."""
    failed = [f for f in cast(list[dict[str, Any]], found["verify_failed"]) if not str(f.get("check", "")).startswith("unreal ")]
    _ = step.need(not failed, f"verify failed: {failed}")
    result = cast(dict[str, Any], found["roundtrip"])
    _ = step.need(bool(result["passed"]) and not result["mismatches"], f"mismatches: {result['mismatches']}")


def roundtrip(out: Path, project: Path, render: bool) -> list[Step]:
    """Build the plugin and run its tests (the readback library's too); then the prop through
    ``verify(unreal=True)`` and the toon character through ``roundtrip.run`` with a render."""
    del render  # The character's sheet is the case's own output; the verdict reads no pixels.
    folder = out / "roundtrip"
    folder.mkdir(parents=True, exist_ok=True)
    # The plugin's later gap lists' tests run beside these, and must pass too.
    steps, project_file = build_and_test(project, "BlenderAgent", PLUGIN_TEST_NAMES, exact=False)
    if project_file is None:
        return steps
    for case in ("prop", "character"):
        step = Step(case)
        steps.append(step)
        roundtrip_case(folder, project, case, step)
        step.end()
    return steps


#: Blender side of the ``layout`` check (run with ``--python``; its folder is the argument after --).
_LAYOUT_EXPORT = '''
import sys
sys.path[:0] = [@MODULES@]
for _name in [m for m in sys.modules if m == "agent" or m.startswith("agent.")]:
    del sys.modules[_name]
import json
import math
from pathlib import Path
import bmesh
import bpy
import numpy as np
from agent import export, kit, style
from agent.export import hlod
from agent.export.engines import to_engine
from agent.export.layout import export_layout
from agent.image import read as read_pixels
from mathutils import Euler, Vector, geometry
from mathutils.bvhtree import BVHTree

out = Path(sys.argv[sys.argv.index("--") + 1])
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

# A block whose top corner TIP no turn or mirror maps onto another of its corners.
TIP = (0.5, -0.3, 0.8)
mesh = bpy.data.meshes.new("Block")
bm = bmesh.new()
bm.loops.layers.uv.new("UVMap")
bmesh.ops.create_cube(bm, size=1.0, calc_uvs=True)
bmesh.ops.scale(bm, vec=(1.0, 0.6, 0.8), verts=list(bm.verts))
bmesh.ops.translate(bm, vec=(0.0, 0.0, 0.4), verts=list(bm.verts))
bm.to_mesh(mesh)
bm.free()
block = bpy.data.objects.new("Block", mesh)
scene.collection.objects.link(block)
made = export.export_asset([block], target="UE5", out_dir=str(out / "Block"), lods=False,
                           sockets=[{"name": "Tip", "location": TIP}])
checks = [export.verify(made["manifest_path"])]
# Linked copies turned about every axis, one scaled unevenly, over four cells of 4 m.
for k, (at, degrees, scale) in enumerate([((1.0, 2.0, 0.0), (0, 0, 90), (1, 1, 1)),
                                          ((3.0, 1.0, 0.5), (30, 0, 0), (1, 1, 1)),
                                          ((-1.0, 3.0, 0.0), (0, 45, 20), (1.0, 2.0, 0.5)),
                                          ((5.0, -3.0, 0.2), (10, 20, 30), (1, 1, 1)),
                                          ((6.5, 4.5, 0.0), (-15, 60, -120), (0.5, 0.5, 0.5))]):
    copy = bpy.data.objects.new("Block.%d" % k, mesh)
    scene.collection.objects.link(copy)
    copy.location = at
    copy.rotation_euler = Euler([math.radians(d) for d in degrees], "XYZ")
    copy.scale = scale
bpy.context.view_layer.update()
blocks = [o for o in scene.objects if o.data is mesh]
tips = [(to_engine("UE5") @ np.array(o.matrix_world @ Vector(TIP))).tolist() for o in blocks]

# Kit pieces with an image texture (stripes, tiling over the pieces' world-aligned UVs) and a
# flat colour, stood in for by one HLOD proxy.
stripes = bpy.data.images.new("KitStripes", 64, 64)
pixels = np.zeros((64, 64, 4), dtype=np.float32)
pixels[:, :32] = (0.75, 0.35, 0.2, 1.0)
pixels[:, 32:] = (0.15, 0.55, 0.6, 1.0)
stripes.pixels.foreach_set(pixels.ravel())
stripes.filepath_raw = str(out / "kit_stripes.png")
stripes.file_format = "PNG"
stripes.save()
PILLAR = (0.7, 0.7, 0.62)


def material(name, colour=None, image=None):
    made = bpy.data.materials.new(name)
    made.use_nodes = True
    tree = made.node_tree
    principled = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    if image is None:
        principled.inputs["Base Color"].default_value = (*colour, 1.0)
    else:
        node = tree.nodes.new("ShaderNodeTexImage")
        node.image = image
        tree.links.new(node.outputs["Color"], principled.inputs["Base Color"])
    return made


wall = kit.piece("WALL_WINDOW", name="Wall")
pillar = kit.piece("PILLAR", name="Pillar")
wall.location = (0.0, 10.0, 0.0)
pillar.location = (-0.6, 10.0, 0.0)
wall.data.materials.append(material("Wall", image=stripes))
pillar.data.materials.append(material("Pillar", colour=PILLAR))
bpy.context.view_layer.update()
proxy = hlod.merge_proxy([wall, pillar], ratio=0.25, bake_size=256, name="HLOD_Kit", out_dir=str(out / "bake"))


def surface(obj):
    data = obj.data
    world = [obj.matrix_world @ v.co for v in data.vertices]
    uv = data.uv_layers["UVMap"].data
    corners = [[(world[data.loops[i].vertex_index], uv[i].uv.to_3d()) for i in p.loop_indices] for p in data.polygons]
    return BVHTree.FromPolygons(world, [tuple(p.vertices) for p in data.polygons]), corners


def uv_at(corners, point):
    first = corners[0]
    for second, third in zip(corners[1:-1], corners[2:]):
        if geometry.intersect_point_tri(point, first[0], second[0], third[0]) is not None:
            break
    found = geometry.barycentric_transform(point, first[0], second[0], third[0], first[1], second[1], third[1])
    return found.x % 1.0, found.y % 1.0


def encoded(linear):
    c = np.clip(np.asarray(linear, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1.0 / 2.4) - 0.055)


# The baked colour at each proxy face's centre against the source's there: the stripes image at the
# nearest wall point's UV, or the pillar's colour (Task 115's measure, test_hlod's colour_error).
source_pixels = read_pixels(stripes, origin="BOTTOM")
node = next(n for n in proxy.active_material.node_tree.nodes if n.type == "TEX_IMAGE")
baked = read_pixels(node.image, origin="BOTTOM")
layer = proxy.data.uv_layers.active
sources = {"Wall": surface(wall), "Pillar": surface(pillar)}
found, wanted, areas = [], [], []
for polygon in proxy.data.polygons:
    u = sum(layer.data[i].uv.x for i in polygon.loop_indices) / polygon.loop_total
    v = sum(layer.data[i].uv.y for i in polygon.loop_indices) / polygon.loop_total
    found.append(baked[min(int(v * baked.shape[0]), baked.shape[0] - 1), min(int(u * baked.shape[1]), baked.shape[1] - 1), :3])
    centre = proxy.matrix_world @ polygon.center
    hits = {name: tree.find_nearest(centre) for name, (tree, _) in sources.items()}
    name = min(hits, key=lambda n: hits[n][3])
    if name == "Pillar":
        wanted.append(encoded(PILLAR))
    else:
        su, sv = uv_at(sources["Wall"][1][hits[name][2]], hits[name][0])
        wanted.append(source_pixels[min(int(sv * 64), 63), min(int(su * 64), 63), :3])
    areas.append(polygon.area)
difference = np.linalg.norm(style._lab(np.array(found)) - style._lab(np.array(wanted)), axis=1)
colour_error = float(np.average(difference, weights=areas))

proxy.data.calc_loop_triangles()
hlod_made = export.export_asset([proxy], target="UE5", out_dir=str(out / "HLOD_Kit"), lods=False,
                                textures={"base_color": str(out / "bake" / "HLOD_Kit_base_color.png")})
checks.append(export.verify(hlod_made["manifest_path"]))
# The proxy stands in for the kit pieces: the layout skips it (it is drawn far off in their place).
placed = export_layout(blocks + [proxy], str(out / "level" / "Level.json"), cell_size=4.0, names={mesh.name: "Block"})
scripts = [str(Path(m["manifest_path"]).parent / m["script"]) for m in (made, hlod_made)]
print("AGENT_EXPORT " + json.dumps({
    "name": "Level", "assets": scripts, "layout_file": placed["filepath"], "layout_script": placed["script"],
    "probe": made["sockets"][0]["location"], "probe_asset": mesh.name, "tips": tips,
    "colour_error": colour_error, "proxy_triangles": len(proxy.data.loop_triangles),
    "proxy_skipped": proxy.name in placed["skipped"],
    "verify_ok": all(c["ok"] for c in checks), "verify_failed": [f for c in checks for f in c["failed"]]}))
'''
#: Centimetres a block's corner may be from where Blender puts it (Unreal keeps float32 transforms).
LAYOUT_TOLERANCE = 0.05
#: The most the HLOD's mean colour difference (CIE76) from its sources may be (Task 115's bar).
COLOUR_LIMIT = 5.0


def export_layout_case(out: Path, step: Step) -> dict[str, Any] | None:
    """The Blender export (``layout`` step 1): what it printed, or None when it failed."""
    script = out / "export_layout.py"
    _ = script.write_text(_LAYOUT_EXPORT.replace("@MODULES@", repr(str(MODULES))), encoding="utf-8")
    line = [str(BLENDER), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(script),
            "--", str(out)]
    done = subprocess.run(line, capture_output=True, text=True, timeout=900, check=False)
    log = out / "export_layout.log"
    _ = log.write_text(done.stdout + done.stderr, encoding="utf-8")
    printed = [json.loads(text[len("AGENT_EXPORT "):]) for text in done.stdout.splitlines()
               if text.startswith("AGENT_EXPORT ")]
    if not step.need(done.returncode == 0 and len(printed) == 1, f"the Blender export failed (see {log})"):
        return None
    found = cast(dict[str, Any], printed[0])
    _ = step.need(bool(found["verify_ok"]), f"verify failed: {found['verify_failed']}")
    _ = step.need(bool(found["proxy_skipped"]), "the layout placed the HLOD proxy beside the pieces it stands in for")
    _ = step.need(float(found["colour_error"]) < COLOUR_LIMIT,
                  f"the HLOD's baked colour is {found['colour_error']:.2f} ΔE from its kit pieces' (most {COLOUR_LIMIT})")
    step.found.update(found)
    return found


def check_layout(step: Step, reports: list[dict[str, Any]], exported: Mapping[str, Any],
                 layout: Mapping[str, Any]) -> None:
    """``layout`` step 2: the assets imported, an actor per cell at its corner, Static (its root and
    its instanced components: the HLOD builder merges only Static ones), every placement an
    instance, and each block's corner where Blender has it."""
    by_step = {str(r.get("step")): r for r in reports}
    if not step.need("assets" in by_step and "layout" in by_step, f"the check reported {sorted(by_step)}"):
        return
    for asset in cast(list[dict[str, Any]], by_step["assets"]["assets"]):
        _ = step.need(bool(asset["loads"]), f"{asset['mesh']} did not import")
        missing = [key for key, there in cast(dict[str, bool], asset["textures"]).items() if not there]
        _ = step.need(not missing, f"{asset['name']}'s textures {missing} did not import")
    actors = cast(list[dict[str, Any]], by_step["layout"]["actors"])
    step.found["actors"] = actors
    cells = {f"{exported['name']}_{c['cell'][0]}_{c['cell'][1]}": c["origin"]
             for c in cast(list[dict[str, Any]], layout["cells"])}
    labels = sorted(str(a["label"]) for a in actors)
    if not step.need(labels == sorted(cells), f"actors {labels}, not {sorted(cells)}"):
        return
    counts: dict[str, int] = {}
    probes: list[list[float]] = []
    for actor in actors:
        corner = cells[str(actor["label"])]
        _ = step.need(bool(np.allclose(actor["location"], corner, atol=LAYOUT_TOLERANCE)),
                      f"{actor['label']} stands at {actor['location']}, not at its cell's corner {corner}")
        _ = step.need(actor.get("mobility") == "STATIC",
                      f"{actor['label']}'s root is {actor.get('mobility')}, not STATIC")
        for component in cast(list[dict[str, Any]], actor["components"]):
            _ = step.need(component.get("mobility") == "STATIC",
                          f"{actor['label']}'s {component['mesh']} instances are {component.get('mobility')}, "
                          "not STATIC: no HLOD source")
            counts[str(component["mesh"])] = counts.get(str(component["mesh"]), 0) + int(component["count"])
            probes.extend(cast(list[list[float]], component.get("probes", [])))
    content = cast(dict[str, str], layout["content"])
    wanted = {content[asset]: int(count) for asset, count in cast(dict[str, int], layout["assets"]).items()}
    _ = step.need(counts == wanted, f"instances by mesh {counts}, not {wanted}")
    tips = np.array(exported["tips"], dtype=np.float64).reshape(-1, 3)
    got = np.array(probes, dtype=np.float64).reshape(-1, 3)
    if not step.need(len(got) == len(tips), f"{len(got)} block corners placed, not {len(tips)}"):
        return
    nearest = np.linalg.norm(tips[:, None, :] - got[None, :, :], axis=2).min(axis=1)
    step.found["corner_error_cm"] = float(nearest.max())
    # Not "> tolerance": a corner Unreal could not compute (NaN) compares false with anything.
    far = [tips[k].round(3).tolist() for k in np.flatnonzero(~(nearest <= LAYOUT_TOLERANCE))]
    _ = step.need(not far, f"{len(far)} block corners are not where Blender has them (within {LAYOUT_TOLERANCE} cm), "
                           f"e.g. {far[:2]}, the nearest {float(nearest.max()):.3f} cm off")


def layout(out: Path, project: Path, render: bool) -> list[Step]:
    """Export turned blocks and an HLOD of textured kit pieces; place them with the layout's own
    script in Unreal and read back where each block's corner went."""
    del render  # The check reads transforms; it renders nothing.
    folder = out / "layout"
    folder.mkdir(parents=True, exist_ok=True)
    step = Step("export")
    exported = export_layout_case(folder, step)
    step.end()
    if exported is None:
        return [step]
    steps = [step]
    step = Step("import")
    steps.append(step)
    data = cast(dict[str, Any], json.loads(Path(exported["layout_file"]).read_text(encoding="utf-8")))
    project_file = ue.make_project(project)
    probe = ",".join(str(float(v)) for v in exported["probe"])
    run = ue.run_script(project_file, TOOLS / "unreal" / "check_layout_import.py",
                        args={"assets": os.pathsep.join(exported["assets"]), "layout": str(exported["layout_script"]),
                              "name": str(exported["name"]), "probe": probe,
                              "probe_mesh": data["content"][exported["probe_asset"]]})
    step.found.update({"log": str(run.log), "returncode": run.returncode, "ue_seconds": round(run.seconds, 1)})
    _ = step.need(run.returncode == 0, f"Unreal exited with {run.returncode} (log {run.log})")
    note_errors(step, run.errors, run.log)
    reports = cast(list[dict[str, Any]], ue.results(run.log.read_text(encoding="utf-8", errors="replace").splitlines()))
    check_layout(step, reports, exported, data)
    step.end()
    return steps


#: Blender side of the ``lyra`` check: run in the installed build on the ``lyra.blend`` that
#: ``validate_gap5.py``'s export step saved beside her manifest (the arguments after -- are the
#: manifest and the project): ``verify``, then ``roundtrip.run`` with a render beside her TOON view.
_LYRA_ROUNDTRIP = """
import sys
sys.path[:0] = [@MODULES@, @UNREAL@]
for _name in [m for m in sys.modules if m == "agent" or m.startswith("agent.")]:
    del sys.modules[_name]
import json
from pathlib import Path
from agent import export
import roundtrip

manifest, project = sys.argv[sys.argv.index("--") + 1:sys.argv.index("--") + 3]
report = export.verify(manifest)
result = roundtrip.run(manifest, project=Path(project), render=@RENDER@)
print("AGENT_EXPORT " + json.dumps({"manifest": manifest, "verify_ok": report["ok"], "verify_failed": report["failed"],
                                    "roundtrip": result}))
"""


def lyra(out: Path, project: Path, render: bool, export: Path | None = None) -> list[Step]:
    """Lyra as ``validate_gap5.py`` exported her (``export``, its ``--lyra``: the folder holding
    her ``manifest.json`` and ``lyra.blend``) through ``roundtrip.run``, with a render when
    ``render``; skipped without the folder."""
    step = Step("character")
    if export is None:
        step.skipped = "no --lyra: give the folder validate_gap5.py's export step wrote (<out_dir>/ue)"
        step.end()
        return [step]
    export = export.expanduser().resolve()
    missing = [name for name in ("lyra.blend", "manifest.json") if not (export / name).is_file()]
    if not step.need(not missing, f"{export} holds no {' or '.join(missing)}: run validate_gap5.py's export step"):
        step.end()
        return [step]
    folder = out / "lyra"
    folder.mkdir(parents=True, exist_ok=True)
    script = folder / "lyra_roundtrip.py"
    _ = script.write_text(_LYRA_ROUNDTRIP.replace("@MODULES@", repr(str(MODULES)))
                          .replace("@UNREAL@", repr(str(TOOLS / "unreal"))).replace("@RENDER@", repr(render)),
                          encoding="utf-8")
    line = [str(BLENDER), "--background", "--factory-startup", str(export / "lyra.blend"), "--python-exit-code", "1",
            "--python", str(script), "--", str(export / "manifest.json"), str(project)]
    done = subprocess.run(line, capture_output=True, text=True, timeout=ROUNDTRIP_TIMEOUT, check=False)
    log = folder / "lyra_roundtrip.log"
    _ = log.write_text(done.stdout + done.stderr, encoding="utf-8")
    printed = [json.loads(text[len("AGENT_EXPORT "):]) for text in done.stdout.splitlines()
               if text.startswith("AGENT_EXPORT ")]
    if step.need(done.returncode == 0 and len(printed) == 1, f"Lyra's round-trip failed (see {log})"):
        found = cast(dict[str, Any], printed[0])
        step.found.update(found)
        judge_roundtrip(step, found)
    step.end()
    return [step]


CHECKS: dict[str, Callable[[Path, Path, bool], list[Step]]] = {"toon": toon, "springs": springs, "combat": combat,
                                                               "cinematic": cinematic, "roundtrip": roundtrip,
                                                               "layout": layout, "lyra": lyra}


def crashed(error: BaseException) -> Step:
    """The step recording a check that raised ``error`` (with its traceback): the checks after it
    still run, and the results are written."""
    step = Step("crashed")
    _ = step.need(False, f"{type(error).__name__}: {error}")
    step.found["traceback"] = "".join(traceback.format_exception(error))
    step.end()
    return step


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    _ = parser.add_argument("--only", choices=sorted(CHECKS), action="append", help="checks to run (default all)")
    _ = parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    _ = parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    _ = parser.add_argument("--no-render", action="store_true", help="skip the screenshot checks")
    _ = parser.add_argument("--lyra", type=Path, help="for lyra: the folder validate_gap5.py's export step wrote")
    options = parser.parse_args(argv)
    checks = {**CHECKS, "lyra": functools.partial(lyra, export=cast(Path | None, options.lyra))}
    out = cast(Path, options.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not ue.zen_listening():
        print(f"the engine's own Zen server is not running on port {ue.ZEN_PORT}: start it first", file=sys.stderr)
        return 2
    results: dict[str, Any] = {}
    for name in cast(list[str] | None, options.only) or sorted(CHECKS):
        try:
            steps = checks[name](out, cast(Path, options.project), not options.no_render)
        except Exception as ex:  # noqa: BLE001 - recorded as the check's failure; the others still run
            steps = [crashed(ex)]
        results[name] = {step.name: step.record() for step in steps}
    ok = all(step["ok"] for check in results.values() for step in check.values())
    _ = (out / "results_ue.json").write_text(json.dumps({"ok": ok, "checks": results}, indent=1) + "\n",
                                             encoding="utf-8")
    for name, check in results.items():
        for step_name, step in check.items():
            state = "skip" if step["skipped"] else ("ok" if step["ok"] else "FAIL")
            print(f"{name}.{step_name}: {state} ({step['seconds']} s) {'; '.join(step['problems'])}{step['skipped']}")
    print(f"results: {out / 'results_ue.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
