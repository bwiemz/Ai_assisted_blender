# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The sixth gap list's checks in Unreal Engine 5.9, headless, through ``tools/agent/unreal``. Run
with any Python 3.11+ that has numpy, alone (no Blender test suite, validation, critic or other
Unreal at the same time: Unreal takes 10-20 GB)::

    python3 tools/agent/validate_gap6_ue.py [--only gym] [--only perf] [--only polish] [--only roundtrip]
        [--only cloth] [--only anim] [--only fx] [--only world] [--only pcg] [--only lighting]
        [--only gameplay] [--out DIR] [--project DIR]

The engine's own Zen server must already be running (``ue.run_script`` refuses otherwise; the
engine never starts one itself, so as not to replace the machine's shared one).

``gym`` (Task 131): the installed BlenderAgent build, with this checkout's ``agent`` package,
makes gap list 5's toon character (``validate_gap5_ue.py``'s round-trip hero: the primitive
humanoid on the UE mannequin rig, toon-shaded, with LODs, springs, a ragdoll and a slash), exports
it for UE5 (``verify`` must pass) and runs ``gym.run`` on it inside Blender: ``TURNTABLE_8`` under
``toon_default``. Every view's silhouette IoU must be at least ``gym.PASS_IOU`` and its light, mid
and dark shares within ``gym.PASS_SHARE_DELTA`` of Blender's; each view's numbers, the sheet and
``gym.json`` are recorded (``<out>/gym/character/gym``).

``gym`` also runs the animated contact strip (Task 132) on gap list 5's Lyra export
(``STRIP_SOURCE``, copied to ``<out>/gym/strip/export`` first): the installed build opens its
``lyra.blend``, writes the copy's import script afresh from its manifest, toon contract and events
(the script gap list 5 wrote imports her animations at 1/100 of her skeleton's size; the files
are unchanged) and runs ``gym.strip`` on ``Lyra_Slash`` from ``three_quarter`` at 8 times. Every
time's IoU must be at least ``gym.STRIP_IOU``; each time's numbers and the sheet are recorded.

``polish`` (Task 144): the same hero, unwrapped (``agent.uv.unwrap``: its UV map is a placeholder
that cannot carry a texture), its parts found (``agent.parts.auto``) and one material operator of
each kind applied (``POLISH_OPS``, each on the first part, by name, it takes), exported for UE5
(``verify`` must pass; the toon contract's polish scalars on, ``PolishMask`` written with texels
of each effect), then
``gym.run`` on ``POLISH_VIEWS`` (every view must pass, its editor log hold no shader compiler
error, and the wear show in Unreal's shots: ``WORN_LEVEL``), then ``check_toon_import.py`` reads
``MI_Hero`` back: its parent declaring every contract parameter, and each, the polish's with them,
at its value and ``PolishMask`` the export's texture.

``perf`` (Task 156): gap list 5's Lyra export (``STRIP_SOURCE``, copied to ``<out>/perf/lyra``,
its import script written afresh as for the strip) at tier T1, and a kit piece at T2: the
installed build makes a ``WALL_WINDOW`` (``agent.kit``), toon-shaded with a striped base colour
texture, and exports it for UE5 with one more LOD (``verify`` must pass). ``perf.report`` measures
each in Unreal; every value must be measured (each check's, every material's shader instructions,
a level with sections, its own texture memory, the HLOD reading), and no overlay dropped (the
toon masters carry the skeletal mesh usage, so Lyra's outline must be drawn). Whether each is
within its tier's budgets is recorded with the numbers: it judges the asset, not the run.

``roundtrip`` (Task 157): the plugins built and every automation test of them run
(``PLUGIN_TESTS``, through ``plugin_tests``), then gap list 5's Lyra export (``STRIP_SOURCE``, copied to
``<out>/roundtrip/lyra``, its import script written afresh as for the strip: it builds her
ragdoll through the plugin) through ``roundtrip.run``. It must find no mismatch, and her physics
asset must read back every body and joint of her ragdoll JSON (12 and 11).

``cloth`` (Task 158): the plugins built and their automation tests run (as for ``roundtrip``),
then Lyra's copy
(``<out>/cloth/lyra``) with her coat as cloth: the installed build opens its ``lyra.blend``, pins
every vertex of her mesh no coat spring bone weighs (``CLOTH_GROUPS``), makes the coat's mask
(``agent.rig.cloth_mask``, ``CLOTH_MAX_DISTANCE``) and writes her cloth JSON (``export_cloth``:
her one slot, ``CLOTH_MATERIAL``, at ``CLOTH_PRESET``), names it in the manifest, renames her
``CLOTH_NAME`` (her own folder, ``/Game/LyraCloth``: no other case re-imports Lyra over a mesh
carrying cloth) and writes the import script afresh: it binds the cloth and gives her mesh the post-process Anim Blueprint that
runs her springs. Through ``roundtrip.run`` it must find no mismatch (each vertex's max distance
and backstop within 1e-3 of the JSON's), the cloth must be bound to her slot's section at LOD 0
with vertices free to move, the post-process Anim Blueprint set, and in a 2 s play of her slash
each hair spring's tip must move over ``HAIR_MOTION`` cm from where it is without the springs.

``anim`` (Task 159): a walk retargeted to Lyra. The installed build opens the ``lyra.blend`` of
Lyra's copy (``<out>/anim/lyra``) and re-exports her at rest as ``ANIM_TARGET`` with her retarget
chains (her springs' too) and unit-scale bones (``export_asset(chains=True, unit_bones=True)``:
Unreal's IK retargeter strips bone scale; ``<out>/anim/lyra_unit``); then makes gap list 5's
primitive humanoid on the UE mannequin rig (``agent.rig.build_rig`` without IK controls, which
would override the FK keys ``agent.motion`` makes; skinned), gives it ``ANIM_ACTIONS``: an idle
(``agent.motion.template``'s IDLE) and a walk and a run (``agent.motion.locomotion``, in place),
and exports it at rest the same way as ``ANIM_SOURCE`` with the three (``<out>/anim/mannequin``;
the mesh file holds the scene's pose, which Unreal takes as the reference pose). Both must pass
``verify``. ``anim.setup`` then makes her IK rig and Control Rig and the mannequin's IK rig, and
retargets the clips to her: every check must pass
(the walk retargeted, its pelvis path within ``anim.PATH_TOLERANCE`` of the mannequin's scaled by
their legs' lengths, her leg bones whole in every frame; the Control Rig's rest, FK and IK), and
the walk (``ANIM_ACTION``) must be among the clips retargeted. Before it, the plugins are built
and their automation tests run (as for ``roundtrip``); ``anim.setup`` is given ``locomotion``
(Task 160: each of Idle, Walk and Run its action), so it makes her locomotion Anim Blueprint and
motion-matching database of the retargeted clips too, and ``ANIM_CHECKS`` must be among its
checks, passed.

``fx`` (Task 161): the plugins built and their automation tests run (as for ``roundtrip``), then the
installed build opens the ``lyra.blend`` of Lyra's copy (``<out>/fx/lyra``): smears her slash
(``agent.motion.combat.smear`` on her body, the move's active frames) and re-exports her at rest
with it as ``SMEAR_TARGET`` (``<out>/fx/smear``; ``verify`` must pass), writes the slash's weapon
trail (``combat.export_trail`` on ``TRAIL_BONE``, ``TRAIL_ALONG``: ``<out>/fx/effects/Slash.trail.json``),
then, in an empty file, renders a glowing burst into a flipbook (``agent.vfx.render_flipbook``,
``FLIPBOOK_GRID``: ``Burst.png``) and bakes a waving flag into a VAT (``agent.vfx.export_vat``,
``VAT_FRAMES``), exported for UE5 with ``vat=True`` (``<out>/fx/vat``; ``verify`` must pass), and
runs ``fx.build("VAT")`` there, with the flag open, so its silhouettes are judged against
``decode_vat``'s. ``fx.build`` then makes the trail's and the flipbook's systems. Each system must
pass every check (compiled with no error, the renderer and its material or points as planned, a
drawn shot at each of ``fx.SHOTS`` times, the VAT's silhouette IoU at least ``fx.VAT_IOU`` at each).
Last, ``check_combat_import.py`` imports the smeared export: her mesh must have the ``smear`` morph
target, and her slash's ``smear`` curve, read frame by frame, must be over ``SMEAR_LEVEL`` on
exactly the frames the smear keyed.

``world`` (Task 162): the plugins built and their automation tests run (as for ``roundtrip``), then the
installed build makes gap list 5's district terrain (``validate_gap5.py``'s: hills, the road grid
conformed into it) and its middle block's buildings (as ``validate_gap6.py``'s ``import_block``),
and writes into ``<out>/world``: the terrain's UE5 heightmap (``terrain/district.png`` and its
sidecar), its ``WORLD_MASKS`` as 8-bit masks, each building exported for UE5 centred on its
footprint (``assets/Building<k>``) and placed by a collection instance where it stood, gap list 5's
street lamp exported (``assets/Lamp``) and its copies within ``WORLD_LAMP_REACH`` m of the block
placed, and the layout of both (``layout/block_layout.json``). ``world.build`` then makes the level
``WORLD_NAME`` from them, with HLOD layers ``WORLD_LAYERS``: it must pass every check (the
landscape's extent and height range within ``world.TOLERANCE`` of the sidecar's, each layer
painted, every placement made in its HLOD layer, HLOD actors of both layers), with the layout's
placement count planned.

``pcg`` (Task 163): the plugins built and their automation tests run (the Agent JSON node's
``BlenderAgent.PCG.Json`` among them), then the installed build writes into ``<out>/pcg``, in an
empty file: ``PCG_PROPS``, boxes exported for UE5 (``assets/<prop>``) and placed by linked
duplicates, and their layout (``layout/props_layout.json``); points scattered on gap list 5's hills
(``validate_gap5.py``'s ground) where they are gentle (``PCG_SCATTER``: density and spacing), each
a prop with chance ``PCG_PROP_SHARE`` and foliage otherwise, with a Scale
(``scatter/scatter_points.json``, ``agent.terrain.export_points``); and a blockout's gameplay
markers (``PCG_BLOCKOUT``: ground, a tower and a platform, and a tagged spawn point;
``gameplay/blockout_gameplay.json``), which must hold ledges and grapple points. ``pcg.build``
then makes the level ``PCG_NAME`` with a graph per file: it must pass every check (each graph
generated, with each mesh's instances as planned), each graph planned with the count Blender wrote
(``PCG_COUNTS``: the layout's placements, the scattered points, the ledges and grapple points).

``lighting`` (Task 164): the masters built afresh in Unreal (``build_toon_master.py``): the run
exits 0 with no Python or shader compiler errors in its log, and ``M_AgentPostOutline`` compiles
with no errors and declares ``Width``, ``DepthThreshold``, ``NormalThreshold`` and ``Color``. Then
the installed build makes the ``gym`` case's hero, exports it for UE5 (``verify`` must pass) and
runs ``gym.run`` on it, ``TURNTABLE_8``, under each of ``LIGHTING_PRESETS`` (each run's editor log
kept beside its results, ``<out>/lighting/<preset>``). Under every rig the lighting must be staged
as asked (``gym.applied`` finds nothing), every view's silhouette IoU be at least ``gym.PASS_IOU``
and the editor's log hold no shader compiler error; under ``LIGHTING_JUDGED``, every view's light,
mid and dark shares must also be within ``gym.PASS_SHARE_DELTA`` of Blender's TOON, lit from the
rig's key direction. The other rigs' shares are recorded.

``gameplay`` (Task 165): the plugins built and their automation tests run (the gameplay data's,
traversal queries', vehicle data's and traversal abilities' among them), then the installed build
makes gap list 5's district middle block (as ``world``: hills, the road grid conformed into them,
the block's buildings) and writes into ``<out>/gameplay`` its gameplay markers
(``agent.gameplay.export_gameplay`` for UE5, its climbable walls marked and a spawn point tagged:
``gameplay/district_gameplay.json``; gap list 5 wrote none), which must hold markers of every kind
(ledges, vaults, grapple points, climbable walls and a tag), the block's buildings as one static
asset (``export_asset``: ``district/``) with ``sight_pairs`` picked against them in Unreal's space
(a grapple point seen from an eye, another hidden), and a car (``GAMEPLAY_CAR``: a box body on four
tube wheels) rigged (``agent.vehicle.rig``) and exported (``export_vehicle``:
``vehicle/car_vehicle.json``). ``gameplay_queries`` puts queries to the markers (``queries.json``,
each with the file's own answer), and ``check_gameplay_import.py`` imports both files into
``GAMEPLAY_FOLDER`` (not saved) through the plugin's factories, asks its traversal library the
queries, stands the district at the editor level's origin and asks the library, in that level,
whether each sight pair's eye sees its grapple point (``sight.json``), and sets a spawned car's
movement component up with the vehicle (the car a Blueprint of ``WheeledVehiclePawn``, as a game's
is): each file must come in as the plugin's data asset holding what it says, each query be
answered with the file's nearest marker (``GAMEPLAY_TOLERANCE``), the district stand where Blender
has it and each sight pair be answered as Blender sees it, and the vehicle's wheel setups, mass and
centre of mass be the file's.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / "unreal"))

# validate_gap5_ue is beside this file, whose folder is first on sys.path (above) as it runs as a
# script: gap list 5's runner, Step and round-trip hero.
import anim  # tools/agent/unreal
import fx  # tools/agent/unreal
import gym  # tools/agent/unreal
import pcg  # tools/agent/unreal
import perf  # tools/agent/unreal
import roundtrip  # tools/agent/unreal
import ue  # tools/agent/unreal
import validate_gap5_ue as gap5  # pyright: ignore[reportImplicitRelativeImport]
import world  # tools/agent/unreal
from agent_labels import gpu  # scripts/modules: gym puts it on the path

DEFAULT_OUT = Path("~/BlenderAgent/bench-out/gap6_ue").expanduser()
#: Seconds the gym case may take: the hero's export, the plugin build and an editor run with 16
#: shots (and the shaders the import compiles).
GYM_TIMEOUT = 3600
#: Gap list 5's Lyra export (its close-out): lyra.blend, the manifest and Lyra_Slash (27 frames at 24 fps).
STRIP_SOURCE = Path("~/BlenderAgent/bench-out/gap5_close/ue").expanduser()
STRIP_ACTION = "Lyra_Slash"
STRIP_FRAMES = 8

#: Blender side of ``gym``: gap list 5's round-trip cases (its hero), then the gym on the hero.
#: Its folder is the argument after --, then the case (``character``, read by the cases' header).
_GYM_MAIN = """

manifest = make_hero()
report = export.verify(manifest["manifest_path"])
import gym
result = gym.run(manifest["manifest_path"], views="TURNTABLE_8", lighting="toon_default", project=Path(@PROJECT@),
                 out=str(out / "gym"))
print("AGENT_GYM " + json.dumps({"manifest": manifest["manifest_path"], "verify_ok": report["ok"],
                                 "verify_failed": report["failed"], "gym": result}))
"""


#: Blender side of the strip, in the export's own file: its manifest, out folder and project
#: are the arguments after --. The import script is written afresh, as this checkout's export
#: writes it (``agent.export.engines.export_asset``).
_STRIP_MAIN = """
import json
import sys
from pathlib import Path
sys.path[:0] = [@MODULES@, @UNREAL@]
for _name in [m for m in sys.modules if m == "agent" or m.startswith("agent.")]:
    del sys.modules[_name]
import gym
from agent.export._unreal import unreal_script
manifest, out, project = sys.argv[sys.argv.index("--") + 1:][:3]
folder = Path(manifest).parent
data = json.loads(Path(manifest).read_text(encoding="utf-8"))
toon = json.loads((folder / data["toon"]).read_text(encoding="utf-8")) if data.get("toon") else None
events = {a["events"]: json.loads((folder / a["events"]).read_text(encoding="utf-8"))
          for a in data["animations"] if a.get("events")}
(folder / data["script"]).write_text(unreal_script(data, str(folder), toon=toon, events=events), encoding="utf-8")
result = gym.strip(manifest, @ACTION@, frames=@FRAMES@, view="three_quarter", project=project, out=out)
print("AGENT_STRIP " + json.dumps(result))
"""


#: ``polish``'s operators and parameters, in order (``agent.polish``'s material operators).
POLISH_OPS: tuple[tuple[str, dict[str, float]], ...] = (
    ("edge_wear", {"amount": 0.6, "width": 0.3}), ("shadow_tint_from_ao", {"strength": 0.8}),
    ("roughness_breakup", {"amount": 0.3}), ("top_down_gradient", {"top": 1.2, "bottom": 0.8}))
#: The polish scalars the contract must hold with one operator of each kind applied.
POLISH_ON = {"EdgeWear": 1.0, "AOTint": 1.0, "RoughBreakup": 0.5, "GradientTop": 1.3, "GradientBottom": 0.7}
#: The gym's views for ``polish``.
POLISH_VIEWS = ("front", "three_quarter", "back")
#: Shots' pixels are worn where every channel is over this (the hero's lit skin is under it,
#: edge wear toward white over it), and a view is judged from this many worn pixels in Blender's.
WORN_LEVEL = 0.85
WORN_SHOWN = 20
#: A PolishMask texel with no effect (``agent.export.engines``' encoding: wear, AO, 0.5 + breakup,
#: (0.3 + gradient) / 0.6).
POLISH_NONE = (0.0, 0.0, 0.5, 0.5)

#: Blender side of ``polish``: gap list 5's hero, polished just before its export (``make_hero``
#: exports it: ``export_asset`` is wrapped), then the gym. Its folder is the argument after --.
_POLISH_MAIN = """

from agent import parts as polish_parts, polish
_export_asset = export.export_asset
applied = {}


def _polished_export(objects, **options):
    kept = [o.name for o in objects]  # a refused operator restores the file: look objects up again by name
    name = kept[0]
    _ = uv.unwrap(bpy.data.objects[name])  # the hero's UV map is a placeholder (every face the whole square)
    if not polish_parts.has_parts(bpy.data.objects[name]):
        _ = polish_parts.auto(bpy.data.objects[name])
    names = sorted(polish_parts.names(bpy.data.objects[name]).values())
    for op, params in @OPS@:
        for part in names:
            try:
                _ = polish.apply(bpy.data.objects[name], op, part, **params)
            except ValueError:
                continue  # restored: the next part
            applied[op] = part
            break
    return _export_asset([bpy.data.objects[n] for n in kept], **options)


export.export_asset = _polished_export
manifest = make_hero()
report = export.verify(manifest["manifest_path"])
folder = Path(manifest["manifest_path"]).parent
written = json.loads((folder / manifest["toon"]).read_text(encoding="utf-8"))
mask = bpy.data.images.load(str(folder / written["textures"]["PolishMask"]["file"]))
mask.colorspace_settings.name = "Non-Color"
size = np.zeros(2, dtype=np.int32)
mask.size.foreach_get(size)
texels = np.zeros(int(size[0]) * int(size[1]) * 4, dtype=np.float32)
mask.pixels.foreach_get(texels)
texels = np.abs(texels.reshape(-1, 4) - np.array(@NONE@)) > 0.02
mask_texels = {effect: int(texels[:, i].sum()) for i, effect in enumerate(("wear", "ao", "breakup", "gradient"))}
import gym
result = gym.run(manifest["manifest_path"], views=@VIEWS@, lighting="toon_default", project=Path(@PROJECT@),
                 out=str(out / "gym"))
worn = {}
for shot in result["shots"]:
    counts = []
    for path in (Path(result["sheet"]).parent / f"blender_{shot['view']}.png", Path(shot["lit"])):
        picture = bpy.data.images.load(str(path))
        picture.colorspace_settings.name = "Non-Color"
        size = np.zeros(2, dtype=np.int32)
        picture.size.foreach_get(size)
        pixels = np.zeros(int(size[0]) * int(size[1]) * 4, dtype=np.float32)
        picture.pixels.foreach_get(pixels)
        counts.append(int((pixels.reshape(-1, 4)[:, :3].min(axis=1) > @WORN@).sum()))
    worn[shot["view"]] = counts
print("AGENT_POLISH " + json.dumps({"manifest": manifest["manifest_path"], "verify_ok": report["ok"],
                                    "verify_failed": report["failed"], "applied": applied, "mask_texels": mask_texels,
                                    "worn": worn, "gym": result}))
"""


def _script(project: Path) -> str:
    cases = gap5._ROUNDTRIP_CASES  # pyright: ignore[reportPrivateUsage]  (gap list 5's hero, built the same way)
    return ((cases + _GYM_MAIN).replace("@MODULES@", repr(str(gap5.MODULES)))
            .replace("@TESTS@", repr(str(gap5.ROOT / "tests" / "python" / "agent")))
            .replace("@UNREAL@", repr(str(TOOLS / "unreal"))).replace("@PROJECT@", repr(str(project))))


#: The toon rigs the lighting case runs the gym under, and the one judged against Blender's TOON.
LIGHTING_PRESETS = ("toon_day", "toon_dusk", "toon_interior")
LIGHTING_JUDGED = "toon_day"
#: Seconds the lighting case's Blender side may take: the hero's export, then an editor run a rig.
LIGHTING_TIMEOUT = 5400
#: M_AgentPostOutline's parameters, by kind.
POST_OUTLINE_PARAMETERS = {"scalar": ("Width", "DepthThreshold", "NormalThreshold"), "vector": ("Color",)}

#: Blender side of ``lighting``: the hero (as the gym case's), then ``gym.run`` under each rig,
#: each run's editor log copied beside its results (the next run writes the same file).
_LIGHTING_MAIN = """

manifest = make_hero()
report = export.verify(manifest["manifest_path"])
import shutil
import gym
for preset in @PRESETS@:
    try:
        result = gym.run(manifest["manifest_path"], views="TURNTABLE_8", lighting=preset, project=Path(@PROJECT@),
                         out=str(out / preset))
    except Exception as ex:
        print("AGENT_LIGHTING " + json.dumps({"preset": preset, "error": f"{type(ex).__name__}: {ex}"}))
        continue
    kept = out / preset / "editor.log"
    shutil.copyfile(result["log"], kept)
    result["log"] = str(kept)
    print("AGENT_LIGHTING " + json.dumps({"preset": preset, "manifest": manifest["manifest_path"],
                                          "verify_failed": report["failed"], "gym": result}, default=str))
"""


def _lighting_script(project: Path) -> str:
    cases = gap5._ROUNDTRIP_CASES  # pyright: ignore[reportPrivateUsage]  (gap list 5's hero, built the same way)
    return ((cases + _LIGHTING_MAIN).replace("@MODULES@", repr(str(gap5.MODULES)))
            .replace("@TESTS@", repr(str(gap5.ROOT / "tests" / "python" / "agent")))
            .replace("@UNREAL@", repr(str(TOOLS / "unreal"))).replace("@PROJECT@", repr(str(project)))
            .replace("@PRESETS@", repr(list(LIGHTING_PRESETS))))


def judge_post_outline(step: gap5.Step, reports: Sequence[Mapping[str, Any]], log_lines: Sequence[str] = ()) -> None:
    """build_toon_master's verdict on ``M_AgentPostOutline``: the run finished, and the material
    compiled with no errors, into a pixel shader of some instructions, declaring
    ``POST_OUTLINE_PARAMETERS``, with no shader compiler error naming it in the build's log
    (``log_lines``: recompile_material reports the material's own errors, not its shaders')."""
    nothing: Mapping[str, Any] = {}
    done = next((item for item in reversed(reports) if item.get("step") == "done"), nothing)
    _ = step.need(bool(done.get("ok")), f"build_toon_master did not finish: {done.get('error', 'no report')}")
    material = next((item for item in reports if item.get("step") == "material"
                     and item.get("name") == "M_AgentPostOutline"), None)
    if not step.need(material is not None, "M_AgentPostOutline was not built"):
        return
    assert material is not None
    _ = step.need(not material["errors"], f"M_AgentPostOutline does not compile: {material['errors']}")
    instructions = material.get("pixel_instructions")
    _ = step.need(isinstance(instructions, int) and instructions > 0,
                  f"M_AgentPostOutline has no pixel shader instructions ({instructions!r}): it compiled to nothing")
    errors, _warnings = ue.parse_log(log_lines)
    shaders = [e for e in errors if "M_AgentPostOutline" in e and any(name in e for name in gap5.SHADER_LOGS)]
    _ = step.need(not shaders, f"M_AgentPostOutline's shaders do not compile: {shaders[:3]}")
    names = cast(Mapping[str, Sequence[str]], material["parameters"])
    missing = [name for kind, wanted in POST_OUTLINE_PARAMETERS.items() for name in wanted
               if name not in names.get(kind, ())]
    _ = step.need(not missing, f"M_AgentPostOutline lacks the parameters {missing}")
    step.found["M_AgentPostOutline"] = {"errors": material["errors"], "parameters": material["parameters"],
                                        "pixel_instructions": material.get("pixel_instructions")}


def judge_lighting(step: gap5.Step, found: Mapping[str, Any], *, judged: bool, log_lines: Sequence[str]) -> None:
    """The gym's verdict under one rig: ``verify`` passed (apart from its Unreal checks), the
    lighting staged as asked, ``TURNTABLE_8``'s 8 views each with an IoU of at least
    ``gym.PASS_IOU`` (and, when ``judged``, a share delta of at most ``gym.PASS_SHARE_DELTA``) and
    no shader compiler error in the editor's log (``log_lines``); each view's numbers recorded."""
    if found.get("error"):
        _ = step.need(False, f"gym.run failed under {found.get('preset')}: {found['error']}")
        return
    failed = [f for f in cast(list[dict[str, Any]], found["verify_failed"]) if not str(f.get("check", "")).startswith("unreal ")]
    _ = step.need(not failed, f"verify failed: {failed}")
    result = cast(dict[str, Any], found["gym"])
    views = cast(list[dict[str, Any]], result["compare"])
    step.found["views"] = {entry["view"]: {"iou": entry["iou"], "share_delta": entry["share_delta"],
                                           "shares_blender": [round(v, 4) for v in entry["shares_blender"]],
                                           "shares_ue": [round(v, 4) for v in entry["shares_ue"]]} for entry in views}
    step.found.update(sheet=result.get("sheet"), gym_json=result.get("path"), staged=result.get("staged"),
                      applied=result.get("applied"))
    _ = step.need(len(views) == 8, f"{len(views)} views compared, not TURNTABLE_8's 8")
    problems = cast(list[str] | None, result.get("applied"))
    _ = step.need(problems == [], f"the lighting was not staged as asked: {'; '.join(problems or ['no readback'])}")
    for entry in views:
        _ = step.need(float(entry["iou"]) >= gym.PASS_IOU, f"{entry['view']}: IoU {entry['iou']} (at least {gym.PASS_IOU})")
        if judged:
            _ = step.need(float(entry["share_delta"]) <= gym.PASS_SHARE_DELTA,
                          f"{entry['view']}: share delta {entry['share_delta']} (at most {gym.PASS_SHARE_DELTA})")
    errors, _warnings = ue.parse_log(log_lines)
    shaders = [e for e in errors if any(name in e for name in gap5.SHADER_LOGS)]
    step.found["shader_errors"] = shaders[:20]
    _ = step.need(not shaders, f"shader compiler errors in the gym's log: {shaders[:3]}")


def lighting_check(out: Path, project: Path) -> list[gap5.Step]:
    """The masters built (``M_AgentPostOutline`` compiling), then the hero through ``gym.run``
    under each toon rig, in the installed build (module notes)."""
    built = gap5.Step("post_outline")
    project_file = ue.make_project(project, plugins=(roundtrip.PLUGIN,))
    with gpu.lock("unreal"):
        gym._unload_critic()  # pyright: ignore[reportPrivateUsage]  (the gym's courtesy to the critic, the same worker)
        reports = gap5.run_in_ue(built, project_file, "build_toon_master.py")
    build_log = Path(str(built.found.get("log")))
    judge_post_outline(built, reports, build_log.read_text(encoding="utf-8", errors="replace").splitlines()
                       if build_log.is_file() else [])
    built.end()
    folder = out / "lighting"
    folder.mkdir(parents=True, exist_ok=True)
    script = folder / "lighting_case.py"
    _ = script.write_text(_lighting_script(project), encoding="utf-8")
    line = [str(gap5.BLENDER), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(script),
            "--", str(folder), "character"]
    env = {**os.environ, "BLENDER_AGENT_UE_PROJECT": str(project)}
    done = subprocess.run(line, capture_output=True, text=True, timeout=LIGHTING_TIMEOUT, check=False, env=env)
    log = folder / "lighting_case.log"
    _ = log.write_text(done.stdout + done.stderr, encoding="utf-8")
    printed = [cast(dict[str, Any], json.loads(text[len("AGENT_LIGHTING "):])) for text in done.stdout.splitlines()
               if text.startswith("AGENT_LIGHTING ")]
    by_preset = {str(found["preset"]): found for found in printed}
    steps = [built]
    for preset in LIGHTING_PRESETS:
        step = gap5.Step(preset)
        found = by_preset.get(preset)
        if step.need(found is not None, f"the lighting case shot nothing under {preset} (exit code {done.returncode}, "
                                        f"see {log})"):
            assert found is not None
            editor_log = Path(str(cast(dict[str, Any], found.get("gym") or {}).get("log")))
            lines = editor_log.read_text(encoding="utf-8", errors="replace").splitlines() if editor_log.is_file() else []
            _ = step.need(bool(found.get("error")) or editor_log.is_file(), f"no editor log for {preset} ({editor_log})")
            judge_lighting(step, found, judged=preset == LIGHTING_JUDGED, log_lines=lines)
        step.end()
        steps.append(step)
    return steps


def judge_gym(step: gap5.Step, found: Mapping[str, Any]) -> None:
    """The gym's verdict: ``verify`` passed (apart from its Unreal checks) and every view passed,
    with each view's numbers recorded."""
    failed = [f for f in cast(list[dict[str, Any]], found["verify_failed"]) if not str(f.get("check", "")).startswith("unreal ")]
    _ = step.need(not failed, f"verify failed: {failed}")
    result = cast(dict[str, Any], found["gym"])
    views = cast(list[dict[str, Any]], result["compare"])
    step.found["views"] = {entry["view"]: {"iou": entry["iou"], "share_delta": entry["share_delta"],
                                           "shares_blender": [round(v, 4) for v in entry["shares_blender"]],
                                           "shares_ue": [round(v, 4) for v in entry["shares_ue"]]} for entry in views}
    step.found["sheet"], step.found["gym_json"] = result["sheet"], result["path"]
    _ = step.need(len(views) == 8, f"{len(views)} views compared, not TURNTABLE_8's 8")
    for entry in views:
        _ = step.need(bool(entry["passed"]), f"{entry['view']}: IoU {entry['iou']} (at least {gym.PASS_IOU}), "
                                             f"share delta {entry['share_delta']} (at most {gym.PASS_SHARE_DELTA})")


def judge_strip(step: gap5.Step, result: Mapping[str, Any]) -> None:
    """The strip's verdict: ``STRIP_FRAMES`` times, each with an IoU of at least ``gym.STRIP_IOU``
    and Unreal's pose moving where Blender's does, with each time's numbers recorded."""
    frames = cast(list[dict[str, Any]], result["frames"])
    step.found["frames"] = [{"time": round(entry["time"], 4), "frame": entry["frame"], "iou": entry["iou"],
                             "share_delta": entry["share_delta"], "unreal_still": entry["unreal_still"]}
                            for entry in frames]
    step.found["sheet"], step.found["strip_json"] = result["sheet"], result["path"]
    _ = step.need(len(frames) == STRIP_FRAMES, f"{len(frames)} times shot, not {STRIP_FRAMES}")
    for entry in frames:
        still = "; Unreal's pose did not move from the previous time" if entry["unreal_still"] else ""
        _ = step.need(bool(entry["passed"]), f"{entry['time']:.3f} s: IoU {entry['iou']} (at least {gym.STRIP_IOU}){still}")


def strip_check(out: Path, project: Path) -> gap5.Step:
    """``gym.strip`` on a copy of gap list 5's Lyra export, in the installed build (module notes)."""
    step = gap5.Step("strip")
    folder = out / "gym" / "strip"
    export = folder / "export"
    if not step.need((STRIP_SOURCE / "manifest.json").is_file(), f"no Lyra export in {STRIP_SOURCE}"):
        step.end()
        return step
    _ = shutil.copytree(STRIP_SOURCE, export, dirs_exist_ok=True)
    script = folder / "strip_case.py"
    text = (_STRIP_MAIN.replace("@MODULES@", repr(str(gap5.MODULES))).replace("@UNREAL@", repr(str(TOOLS / "unreal")))
            .replace("@ACTION@", repr(STRIP_ACTION)).replace("@FRAMES@", str(STRIP_FRAMES)))
    _ = script.write_text(text, encoding="utf-8")
    line = [str(gap5.BLENDER), "--background", "--factory-startup", str(export / "lyra.blend"), "--python-exit-code",
            "1", "--python", str(script), "--", str(export / "manifest.json"), str(folder / "out"), str(project)]
    done = subprocess.run(line, capture_output=True, text=True, timeout=GYM_TIMEOUT, check=False)
    log = folder / "strip_case.log"
    _ = log.write_text(done.stdout + done.stderr, encoding="utf-8")
    printed = [json.loads(text[len("AGENT_STRIP "):]) for text in done.stdout.splitlines()
               if text.startswith("AGENT_STRIP ")]
    if step.need(done.returncode == 0 and len(printed) == 1, f"the strip case failed (see {log})"):
        judge_strip(step, cast(dict[str, Any], printed[0]))
    step.end()
    return step


def gym_check(out: Path, project: Path) -> list[gap5.Step]:
    """The hero through ``gym.run``, then the Lyra strip, in the installed build (module notes)."""
    step = gap5.Step("character")
    folder = out / "gym" / "character"
    folder.mkdir(parents=True, exist_ok=True)
    script = folder / "gym_case.py"
    _ = script.write_text(_script(project), encoding="utf-8")
    line = [str(gap5.BLENDER), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(script),
            "--", str(folder), "character"]
    env = {**os.environ, "BLENDER_AGENT_UE_PROJECT": str(project)}
    done = subprocess.run(line, capture_output=True, text=True, timeout=GYM_TIMEOUT, check=False, env=env)
    log = folder / "gym_case.log"
    _ = log.write_text(done.stdout + done.stderr, encoding="utf-8")
    printed = [json.loads(text[len("AGENT_GYM "):]) for text in done.stdout.splitlines() if text.startswith("AGENT_GYM ")]
    if step.need(done.returncode == 0 and len(printed) == 1, f"the gym case failed (see {log})"):
        found = cast(dict[str, Any], printed[0])
        step.found["manifest"] = found["manifest"]
        judge_gym(step, found)
    step.end()
    return [step, strip_check(out, project)]


def judge_polish_export(step: gap5.Step, found: Mapping[str, Any], toon: Mapping[str, Any]) -> None:
    """The polished export's verdict: an operator of each kind applied, ``verify`` passed (apart
    from its Unreal checks), the toon contract (``toon``, as written) with the polish on, and its
    PolishMask holding some texels of each effect (``mask_texels``)."""
    applied = cast(dict[str, str], found["applied"])
    step.found["applied"] = applied
    _ = step.need(sorted(applied) == sorted(op for op, _ in POLISH_OPS),
                  f"operators applied {sorted(applied)}, not {sorted(op for op, _ in POLISH_OPS)}")
    failed = [f for f in cast(list[dict[str, Any]], found["verify_failed"]) if not str(f.get("check", "")).startswith("unreal ")]
    _ = step.need(not failed, f"verify failed: {failed}")
    scalars = cast(dict[str, float], toon["scalars"])
    held = {key: scalars.get(key) for key in POLISH_ON}
    step.found["polish_scalars"] = held
    step.found["ao_tint_colour"] = cast(dict[str, Any], toon["vectors"]).get("AOTintColor")
    _ = step.need(held == POLISH_ON, f"the contract's polish scalars are {held}, not {POLISH_ON}")
    textures = cast(dict[str, Any], toon["textures"])
    _ = step.need("PolishMask" in textures, f"the contract has no PolishMask texture: {sorted(textures)}")
    texels = cast(dict[str, int], found["mask_texels"])
    step.found["mask_texels"] = texels
    empty = sorted(effect for effect, count in texels.items() if count <= 0)
    _ = step.need(not empty, f"PolishMask has no texel of {empty}: its UVs do not carry the polish")


def judge_polish_gym(step: gap5.Step, result: Mapping[str, Any], log_lines: Sequence[str],
                     worn: Mapping[str, Sequence[int]]) -> None:
    """The gym's verdict on the polished hero: each of ``POLISH_VIEWS`` shot and passed, with
    its numbers recorded, no shader compiler error in the editor's log (``log_lines``), and the
    wear showing in Unreal: in each view where Blender's shot has at least ``WORN_SHOWN`` worn
    pixels (``worn``: per view Blender's count, then Unreal's), Unreal's has at least half as many."""
    views = cast(list[dict[str, Any]], result["compare"])
    step.found["views"] = {entry["view"]: {"iou": entry["iou"], "share_delta": entry["share_delta"]} for entry in views}
    step.found["sheet"] = result.get("sheet")
    _ = step.need([entry["view"] for entry in views] == list(POLISH_VIEWS),
                  f"views {[entry['view'] for entry in views]} compared, not {list(POLISH_VIEWS)}")
    for entry in views:
        _ = step.need(bool(entry["passed"]), f"{entry['view']}: IoU {entry['iou']} (at least {gym.PASS_IOU}), "
                                             f"share delta {entry['share_delta']} (at most {gym.PASS_SHARE_DELTA})")
    errors, _warnings = ue.parse_log(log_lines)
    shaders = [e for e in errors if any(name in e for name in gap5.SHADER_LOGS)]
    step.found["shader_errors"] = shaders[:20]
    _ = step.need(not shaders, f"shader compiler errors in the gym's log: {shaders[:3]}")
    step.found["worn_pixels"] = {view: list(counts) for view, counts in worn.items()}
    for view, (blender, unreal) in worn.items():
        _ = step.need(blender < WORN_SHOWN or 2 * unreal >= blender,
                      f"{view}: the wear shows in {unreal} of Unreal's pixels, {blender} of Blender's")


def judge_polish_instance(step: gap5.Step, reports: Sequence[Mapping[str, Any]], toon: Mapping[str, Any]) -> None:
    """``check_toon_import``'s verdict: MI_<name>'s parent declares every contract parameter
    (an older master leaves the polish's values on the instance doing nothing) and the instance
    holds each at its value, the polish scalars and ``PolishMask`` with them."""
    imported = [r for r in reports if r.get("step") == "import" and "values" in r]
    if not step.need(len(imported) == 1, f"check_toon_import reported no import: {list(reports)[-3:]}"):
        return
    values = cast(dict[str, Any], imported[0]["values"])
    step.found["instance"] = imported[0].get("instance")
    missing = gap5._missing(cast(dict[str, list[str]], imported[0]["names"]), toon)  # pyright: ignore[reportPrivateUsage]  (gap list 5's name check)
    _ = step.need(not missing, f"MI_Hero's parent declares no {missing}: a master older than the contract")
    step.found["polish_values"] = {key: values["scalars"].get(key) for key in POLISH_ON}
    step.found["polish_mask"] = values["textures"].get("PolishMask")
    wrong = gap5._held_otherwise(values, toon)  # pyright: ignore[reportPrivateUsage]  (gap list 5's comparison, as its toon check makes it)
    _ = step.need(not wrong, f"MI holds {wrong} otherwise than the contract")


def polish_check(out: Path, project: Path) -> list[gap5.Step]:
    """The polished hero through its export, the gym and the instance's parameters (module notes)."""
    step = gap5.Step("export")
    folder = out / "polish"
    folder.mkdir(parents=True, exist_ok=True)
    script = folder / "polish_case.py"
    cases = gap5._ROUNDTRIP_CASES  # pyright: ignore[reportPrivateUsage]  (gap list 5's hero, built the same way)
    text = ((cases + _POLISH_MAIN).replace("@MODULES@", repr(str(gap5.MODULES)))
            .replace("@TESTS@", repr(str(gap5.ROOT / "tests" / "python" / "agent")))
            .replace("@UNREAL@", repr(str(TOOLS / "unreal"))).replace("@PROJECT@", repr(str(project)))
            .replace("@OPS@", repr(POLISH_OPS)).replace("@VIEWS@", repr(list(POLISH_VIEWS)))
            .replace("@NONE@", repr(list(POLISH_NONE))).replace("@WORN@", repr(WORN_LEVEL)))
    _ = script.write_text(text, encoding="utf-8")
    line = [str(gap5.BLENDER), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(script),
            "--", str(folder), "character"]
    env = {**os.environ, "BLENDER_AGENT_UE_PROJECT": str(project)}
    done = subprocess.run(line, capture_output=True, text=True, timeout=GYM_TIMEOUT, check=False, env=env)
    log = folder / "polish_case.log"
    _ = log.write_text(done.stdout + done.stderr, encoding="utf-8")
    printed = [json.loads(text[len("AGENT_POLISH "):]) for text in done.stdout.splitlines()
               if text.startswith("AGENT_POLISH ")]
    if not step.need(done.returncode == 0 and len(printed) == 1, f"the polish case failed (see {log})"):
        step.end()
        return [step]
    found = cast(dict[str, Any], printed[0])
    manifest_path = Path(str(found["manifest"]))
    manifest = cast(dict[str, Any], json.loads(manifest_path.read_text(encoding="utf-8")))
    toon = cast(dict[str, Any], json.loads((manifest_path.parent / str(manifest["toon"])).read_text(encoding="utf-8")))
    step.found["manifest"] = str(manifest_path)
    judge_polish_export(step, found, toon)
    step.end()
    shots = gap5.Step("gym")
    result = cast(dict[str, Any], found["gym"])
    editor_log = Path(str(result["log"]))
    if shots.need(editor_log.is_file(), f"the gym wrote no editor log ({editor_log})"):
        judge_polish_gym(shots, result, editor_log.read_text(encoding="utf-8", errors="replace").splitlines(),
                         cast(dict[str, list[int]], found["worn"]))
    shots.end()
    read = gap5.Step("instance")
    project_file = ue.make_project(project, plugins=(roundtrip.PLUGIN,))
    reports = gap5.run_in_ue(read, project_file, "check_toon_import.py",
                             {"script": str(manifest_path.parent / str(manifest["script"]))})
    judge_polish_instance(read, reports, toon)
    read.end()
    return [step, shots, read]


#: ``perf``'s tiers: Lyra's, the kit piece's.
PERF_TIERS = {"lyra": "T1", "kit": "T2"}
#: Seconds the Blender side of ``perf`` may take (an import script written, a kit piece exported).
PERF_BLENDER_TIMEOUT = 900

#: Blender side of ``perf``: Lyra's copy's import script written afresh (as the strip's), then the
#: kit piece made and exported. Its folder and Lyra's copy's manifest are the arguments after --.
_PERF_MAIN = """
import json
import sys
from pathlib import Path
sys.path[:0] = [@MODULES@]
for _name in [m for m in sys.modules if m == "agent" or m.startswith("agent.")]:
    del sys.modules[_name]
import bpy
import numpy as np
from agent import export, kit, toon
from agent.export._unreal import unreal_script
out, lyra = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out)
folder = Path(lyra).parent
data = json.loads(Path(lyra).read_text(encoding="utf-8"))
contract = json.loads((folder / data["toon"]).read_text(encoding="utf-8")) if data.get("toon") else None
events = {a["events"]: json.loads((folder / a["events"]).read_text(encoding="utf-8"))
          for a in data["animations"] if a.get("events")}
(folder / data["script"]).write_text(unreal_script(data, str(folder), toon=contract, events=events), encoding="utf-8")
bpy.ops.wm.read_factory_settings(use_empty=True)
stripes = bpy.data.images.new("KitStripes", 256, 256)
pixels = np.zeros((256, 256, 4), dtype=np.float32)
pixels[:, :128] = (0.75, 0.35, 0.2, 1.0)
pixels[:, 128:] = (0.15, 0.55, 0.6, 1.0)
stripes.pixels.foreach_set(pixels.ravel())
stripes.filepath_raw = str(out / "kit_stripes.png")
stripes.file_format = "PNG"
stripes.save()
wall = kit.piece("WALL_WINDOW", name="KitWall")
_ = toon.setup(wall, base_color=stripes.name)
made = export.export_asset([wall], target="UE5", out_dir=str(out / "kit"), name="KitWall",
                           textures={"base_color": str(out / "kit_stripes.png")}, toon=True, lods=(1.0, 0.5))
report = export.verify(made["manifest_path"])
print("AGENT_PERF_CASES " + json.dumps({"kit": made["manifest_path"], "verify_ok": report["ok"],
                                        "verify_failed": report["failed"]}))
"""


def judge_perf(step: gap5.Step, found: Mapping[str, Any], tier: str) -> None:
    """``perf.report``'s result: for ``tier``, every value measured (each check's, every
    material's shader instructions, a level with sections, the export's own texture memory, the
    HLOD reading, never "included" for a skeletal mesh), no overlay dropped; its numbers and
    verdict recorded (over budget is a finding about the asset)."""
    for key in ("passed", "tier", "kind", "levels", "materials", "dropped_overlays", "texture_memory_mb", "nanite",
                "hlod", "checks", "path"):
        step.found[key] = found.get(key)
    dropped = found.get("dropped_overlays")
    _ = step.need(dropped == [], f"overlays Unreal drops for want of the skeletal mesh usage: {dropped}")
    _ = step.need(found.get("tier") == tier, f"the report is for {found.get('tier')}, not {tier}")
    for check in cast(list[dict[str, Any]], found.get("checks") or []):
        _ = step.need(check.get("value") is not None, f"{check.get('name')}: Unreal measured no value")
    for material in cast(list[dict[str, Any]], found.get("materials") or []):
        _ = step.need(bool(material.get("pixel_instructions")),
                      f"{material.get('name')}: no pixel shader instructions (no shader compiled)")
    levels = cast(list[dict[str, Any]], found.get("levels") or [])
    if step.need(bool(levels), "Unreal read no level"):
        _ = step.need(all(int(level.get("sections") or 0) > 0 for level in levels),
                      f"a level with no section: {[level.get('sections') for level in levels]}")
    memory = found.get("texture_memory_mb")
    _ = step.need(memory is None or float(cast(float, memory)) > 0.0,
                  "no texture memory: the export's own textures were not found")
    hlod = cast(dict[str, Any], found.get("hlod") or {})
    if step.need(hlod.get("included") is not None, f"no HLOD reading: {hlod.get('error')}"):
        _ = step.need(found.get("kind") != "skeletal" or hlod.get("included") is False,
                      "the HLOD reading says a skeletal mesh goes into HLODs, which Unreal's builds never take")


def perf_check(out: Path, project: Path) -> list[gap5.Step]:
    """Lyra at T1 and a kit piece at T2 through ``perf.report`` (module notes)."""
    step = gap5.Step("export")
    folder = out / "perf"
    lyra = folder / "lyra"
    if lyra.exists():
        shutil.rmtree(lyra)
    folder.mkdir(parents=True, exist_ok=True)
    _ = shutil.copytree(STRIP_SOURCE, lyra)
    script = folder / "perf_case.py"
    _ = script.write_text(_PERF_MAIN.replace("@MODULES@", repr(str(gap5.MODULES))), encoding="utf-8")
    line = [str(gap5.BLENDER), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(script),
            "--", str(folder), str(lyra / "manifest.json")]
    done = subprocess.run(line, capture_output=True, text=True, timeout=PERF_BLENDER_TIMEOUT, check=False)
    log = folder / "perf_case.log"
    _ = log.write_text(done.stdout + done.stderr, encoding="utf-8")
    printed = [json.loads(text[len("AGENT_PERF_CASES "):]) for text in done.stdout.splitlines()
               if text.startswith("AGENT_PERF_CASES ")]
    if not step.need(done.returncode == 0 and len(printed) == 1, f"the perf case failed (see {log})"):
        step.end()
        return [step]
    made = cast(dict[str, Any], printed[0])
    step.found["kit"] = made["kit"]
    failed = [f for f in cast(list[dict[str, Any]], made["verify_failed"]) if not str(f.get("check", "")).startswith("unreal ")]
    _ = step.need(not failed, f"the kit piece's verify failed: {failed}")
    step.end()
    steps = [step]
    for case, manifest in (("lyra", lyra / "manifest.json"), ("kit", Path(str(made["kit"])))):
        measured = gap5.Step(case)
        try:
            found = perf.report(str(manifest), tier=PERF_TIERS[case], project=project)
        except (RuntimeError, ValueError) as ex:
            _ = measured.need(False, f"perf.report failed: {ex}")
        else:
            judge_perf(measured, found, PERF_TIERS[case])
        measured.end()
        steps.append(measured)
    return steps


#: Every automation test of the plugins (``BlenderAgent.*``): gap list 5's, the physics
#: library's, the cloth library's, the anim-graph library's, the motion-matching plugin's, the
#: effects library's, the world library's, the Agent JSON PCG node's, and the gameplay data's,
#: traversal queries', vehicle data's and traversal abilities'. The ``roundtrip``, ``cloth``,
#: ``anim``, ``fx``, ``world``, ``pcg`` and ``gameplay`` cases each build both plugins and run them
#: all (``plugin_tests``): Unreal runs every test the plugins declare, so each case expects them all.
PLUGIN_TESTS = (*gap5.PLUGIN_TEST_NAMES, "Physics.Build", "Physics.Denied", "Cloth.Build", "Cloth.Rebuild",
                "Cloth.Fail", "Cloth.Drop", "Cloth.DropAll", "AnimGraph.PostProcess", "AnimGraph.Locomotion",
                "MotionMatching.Database", "Fx.Edit", "Fx.Compile", "World.HLODSetup", "PCG.Json",
                "Gameplay.Import", "Gameplay.Query", "Vehicle.Apply", "Abilities.Target", "Montage.LongerSlot")
#: Seconds the Blender side of ``roundtrip`` may take (an import script written).
ROUNDTRIP_BLENDER_TIMEOUT = 600

#: Blender side of ``roundtrip``: the import script of Lyra's copy written afresh, as this
#: checkout's export writes it (as the strip's). Its manifest is the argument after --.
_ROUNDTRIP_MAIN = """
import json
import sys
from pathlib import Path
sys.path[:0] = [@MODULES@]
for _name in [m for m in sys.modules if m == "agent" or m.startswith("agent.")]:
    del sys.modules[_name]
from agent.export._unreal import unreal_script
manifest = Path(sys.argv[sys.argv.index("--") + 1])
folder = manifest.parent
data = json.loads(manifest.read_text(encoding="utf-8"))
contract = json.loads((folder / data["toon"]).read_text(encoding="utf-8")) if data.get("toon") else None
events = {a["events"]: json.loads((folder / a["events"]).read_text(encoding="utf-8"))
          for a in data["animations"] if a.get("events")}
(folder / data["script"]).write_text(unreal_script(data, str(folder), toon=contract, events=events), encoding="utf-8")
print("AGENT_SCRIPT " + json.dumps({"script": str(folder / data["script"]), "physics": data.get("physics")}))
"""


def judge_ragdoll(step: gap5.Step, result: Mapping[str, Any], record: Mapping[str, Any],
                  physics: Mapping[str, Any]) -> None:
    """``roundtrip.run``'s ``result`` on Lyra: no mismatch, and her physics asset (``record``, the
    readback) holding every body and joint of her ragdoll JSON (``physics``), the counts recorded."""
    held = cast(dict[str, Any], record.get("physics") or {})
    bodies, joints = len(held.get("bodies") or []), len(held.get("joints") or [])
    want_bodies, want_joints = len(physics.get("bodies") or []), len(physics.get("joints") or [])
    step.found.update({"bodies": bodies, "joints": joints, "expected_bodies": want_bodies,
                       "expected_joints": want_joints, "asset": held.get("asset"), "path": result.get("path"),
                       "mismatches": result.get("mismatches"), "notes": result.get("notes")})
    if not step.need(bool(held.get("asset")), "no physics asset was read back"):
        return
    _ = step.need(bool(result.get("passed")) and not result.get("mismatches"),
                  f"mismatches: {[m.get('field') for m in cast(list[dict[str, Any]], result.get('mismatches') or [])]}")
    _ = step.need(bodies == want_bodies, f"{bodies} bodies read back, not the JSON's {want_bodies}")
    _ = step.need(joints == want_joints, f"{joints} joints read back, not the JSON's {want_joints}")


def _lyra_case(folder: Path, main: str, tag: str, *, blend: bool = False, extra: Sequence[str] = (),
               timeout: float = ROUNDTRIP_BLENDER_TIMEOUT) -> tuple[Path, list[dict[str, Any]], Path, int]:
    """Gap list 5's Lyra export (``STRIP_SOURCE``) copied afresh to ``folder``/lyra, then the
    Blender script ``main`` run on the copy's manifest (and ``extra`` after it) by the installed
    build (on the copy's ``lyra.blend`` when ``blend``), for at most ``timeout`` seconds: the copy,
    the JSON of each line it printed starting ``tag``, its log (``folder``/<name>_case.log) and its
    exit code."""
    lyra = folder / "lyra"
    if lyra.exists():
        shutil.rmtree(lyra)
    folder.mkdir(parents=True, exist_ok=True)
    _ = shutil.copytree(STRIP_SOURCE, lyra)
    script = folder / f"{folder.name}_case.py"
    _ = script.write_text(main.replace("@MODULES@", repr(str(gap5.MODULES))), encoding="utf-8")
    line = [str(gap5.BLENDER), "--background", "--factory-startup", *([str(lyra / "lyra.blend")] if blend else []),
            "--python-exit-code", "1", "--python", str(script), "--", str(lyra / "manifest.json"), *extra]
    done = subprocess.run(line, capture_output=True, text=True, timeout=timeout, check=False)
    log = folder / f"{folder.name}_case.log"
    _ = log.write_text(done.stdout + done.stderr, encoding="utf-8")
    printed = [cast(dict[str, Any], json.loads(text[len(tag):])) for text in done.stdout.splitlines()
               if text.startswith(tag)]
    return lyra, printed, log, done.returncode


def plugin_tests(project: Path) -> tuple[list[gap5.Step], Path | None]:
    """Both plugins built in the project and every automation test of them run
    (``gap5.build_and_test``): its steps, and the project when every test ran and passed."""
    _ = ue.make_project(project, plugins=(roundtrip.PLUGIN, anim.MOTION_PLUGIN))
    return gap5.build_and_test(project, "BlenderAgent", PLUGIN_TESTS)


def roundtrip_check(out: Path, project: Path) -> list[gap5.Step]:
    """The plugin's automation tests, then Lyra's copy through ``roundtrip.run`` (module notes)."""
    with gpu.lock("unreal"):
        gym._unload_critic()  # pyright: ignore[reportPrivateUsage]  (the gym's courtesy to the critic, the same worker)
        steps, project_file = plugin_tests(project)
        if project_file is None:
            return steps
        step = gap5.Step("lyra")
        steps.append(step)
        lyra, printed, log, code = _lyra_case(out / "roundtrip", _ROUNDTRIP_MAIN, "AGENT_SCRIPT ")
        if not step.need(code == 0 and len(printed) == 1 and bool(printed[0].get("physics")),
                         f"the import script was not written, or Lyra has no ragdoll (see {log})"):
            step.end()
            return steps
        physics = json.loads((lyra / str(printed[0]["physics"])).read_text(encoding="utf-8"))
        try:
            result = roundtrip.run(str(lyra / "manifest.json"), project=project)
        except (RuntimeError, ValueError) as ex:
            _ = step.need(False, f"roundtrip.run failed: {ex}")
        else:
            record = json.loads(Path(str(result["path"])).read_text(encoding="utf-8"))
            judge_ragdoll(step, result, record, physics)
        step.end()
    return steps


#: Lyra's coat as cloth: the vertex groups (by prefix: her coat's spring bones) whose vertices
#: are free, every other vertex of her mesh pinned; her one slot, the cloth's; its preset; and the
#: max distance at the coat's tails (metres).
#: The name Lyra's copy is imported as in the cloth case: ``/Game/LyraCloth``, apart from the
#: other cases' ``/Game/Lyra``, so that none of them re-imports Lyra over a mesh carrying cloth.
CLOTH_NAME = "LyraCloth"
CLOTH_GROUPS = "coat_"
CLOTH_MATERIAL = "AgentToon_SK_Lyra"
CLOTH_PRESET = "coat"
CLOTH_MAX_DISTANCE = 0.15
#: Centimetres each hair spring's tip must move over in the post-process play.
HAIR_MOTION = 1.0

#: Blender side of ``cloth``: on Lyra's copied lyra.blend, her coat's cloth JSON and the import
#: script written afresh (module notes). Her manifest is the argument after --.
_CLOTH_MAIN = """
import json
import sys
from pathlib import Path
sys.path[:0] = [@MODULES@]
for _name in [m for m in sys.modules if m == "agent" or m.startswith("agent.")]:
    del sys.modules[_name]
import bpy
from agent.export._unreal import unreal_script
from agent.rig import physics
manifest = Path(sys.argv[sys.argv.index("--") + 1])
folder = manifest.parent
data = json.loads(manifest.read_text(encoding="utf-8"))
lyra = bpy.data.objects[data["files"][0]["meshes"][0]["object"]]
coat = {group.index for group in lyra.vertex_groups if group.name.startswith(@GROUPS@)}
held = [v.index for v in lyra.data.vertices if not any(g.group in coat and g.weight > 0.0 for g in v.groups)]
lyra.vertex_groups.new(name="cloth_pinned").add(held, 1.0, "REPLACE")
physics.cloth_mask(lyra, pinned_group="cloth_pinned", max_distance=@MAX_DISTANCE@)
cloth = physics.export_cloth([lyra], str(folder / "Lyra.cloth.json"), cloths={@MATERIAL@: @PRESET@})
data["cloth"] = "Lyra.cloth.json"
data["name"] = @NAME@
manifest.write_text(json.dumps(data, indent=1), encoding="utf-8")
contract = json.loads((folder / data["toon"]).read_text(encoding="utf-8")) if data.get("toon") else None
events = {a["events"]: json.loads((folder / a["events"]).read_text(encoding="utf-8"))
          for a in data["animations"] if a.get("events")}
(folder / data["script"]).write_text(unreal_script(data, str(folder), toon=contract, events=events), encoding="utf-8")
values = cloth["cloths"][0]["max_distance"]
print("AGENT_CLOTH " + json.dumps({"cloth": data["cloth"], "springs": data.get("springs"), "points": len(values),
                                   "pinned": len(held), "free": sum(1 for value in values if value > 0.0)}))
"""


def _distances(item: Mapping[str, Any]) -> list[float]:
    """A cloth readback's max distances (centimetres), none when it has none."""
    return cast(list[float], item.get("max_distance") or [])


def judge_cloth(step: gap5.Step, result: Mapping[str, Any], record: Mapping[str, Any], cloth: Mapping[str, Any],
                springs: Mapping[str, Any]) -> None:
    """``roundtrip.run``'s ``result`` on Lyra with her coat as cloth: no mismatch (its compare holds
    each cloth's vertices and masks to the JSON's within ``roundtrip.CLOTH_TOLERANCE``); each cloth
    of her cloth JSON (``cloth``) bound to a section of its slot at its LOD in the readback
    (``record``), some vertex of it free; the post-process Anim Blueprint set; and the tip (last
    bone) of each of her hair springs (``springs``' chains named ``hair*``) moved over
    ``HAIR_MOTION`` cm in the play. What was read back is recorded."""
    held = cast(list[dict[str, Any]], record.get("cloth") or [])
    step.found.update({"path": result.get("path"), "mismatches": result.get("mismatches"), "notes": result.get("notes"),
                       "cloth": [{"material": item.get("material"), "lod": item.get("lod"), "section": item.get("section"),
                                  "vertices": len(item.get("vertices") or []),
                                  "free": sum(1 for value in _distances(item) if value > 0.0),
                                  "max_distance": max(_distances(item), default=0.0)} for item in held]})
    _ = step.need(bool(result.get("passed")) and not result.get("mismatches"),
                  f"mismatches: {[m.get('field') for m in cast(list[dict[str, Any]], result.get('mismatches') or [])]}")
    for entry in cast(list[dict[str, Any]], cloth.get("cloths") or []):
        material = str(entry.get("material"))
        bound = [item for item in held if item.get("material") is not None
                 and roundtrip.slot_key(item["material"]) == roundtrip.slot_key(material)
                 and item.get("lod") == entry.get("lod") and isinstance(item.get("section"), int) and item["section"] >= 0]
        if step.need(bool(bound), f"no cloth was bound to a section of {material} at LOD {entry.get('lod')}"):
            _ = step.need(any(value > 0.0 for item in bound for value in _distances(item)),
                          f"every vertex of {material}'s cloth is pinned: none is free to move")
    play = cast(dict[str, Any] | None, record.get("post_process"))
    blueprint = play.get("blueprint") if play else None
    step.found.update({"blueprint": blueprint, "animation": play.get("animation") if play else None})
    if not step.need(bool(blueprint), "no post-process Anim Blueprint was read back on her mesh"):
        return
    motion = cast(dict[str, Any], (play or {}).get("motion") or {})
    tips = [str(chain["bones"][-1]) for chain in cast(list[dict[str, Any]], springs.get("springs") or [])
            if str(chain.get("name", "")).startswith("hair") and chain.get("bones")]
    step.found["hair"] = {tip: motion.get(tip) for tip in tips}
    if not step.need(bool(tips), "her springs have no hair chain to judge the play by"):
        return
    for tip in tips:
        moved = motion.get(tip)
        if not isinstance(moved, (int, float)):
            _ = step.need(False, f"{tip} was not measured in the play")
        else:
            _ = step.need(moved > HAIR_MOTION, f"{tip} moved {moved:.3f} cm in the play, not over {HAIR_MOTION} cm")


def cloth_main() -> str:
    """The cloth case's Blender script (``_CLOTH_MAIN`` with its values)."""
    return (_CLOTH_MAIN.replace("@GROUPS@", repr(CLOTH_GROUPS)).replace("@MAX_DISTANCE@", repr(CLOTH_MAX_DISTANCE))
            .replace("@MATERIAL@", repr(CLOTH_MATERIAL)).replace("@PRESET@", repr(CLOTH_PRESET))
            .replace("@NAME@", repr(CLOTH_NAME)))


def cloth_check(out: Path, project: Path) -> list[gap5.Step]:
    """The plugin's automation tests, then Lyra's copy with her coat as cloth through
    ``roundtrip.run`` (module notes)."""
    with gpu.lock("unreal"):
        gym._unload_critic()  # pyright: ignore[reportPrivateUsage]  (the gym's courtesy to the critic, the same worker)
        steps, project_file = plugin_tests(project)
        if project_file is None:
            return steps
        step = gap5.Step("lyra")
        steps.append(step)
        lyra, printed, log, code = _lyra_case(out / "cloth", cloth_main(), "AGENT_CLOTH ", blend=True)
        if not step.need(code == 0 and len(printed) == 1 and bool(printed[0].get("springs")),
                         f"her cloth JSON or import script was not written, or she has no springs (see {log})"):
            step.end()
            return steps
        made = printed[0]
        step.found.update({"points": made.get("points"), "pinned": made.get("pinned"), "free_points": made.get("free")})
        cloth = json.loads((lyra / str(made["cloth"])).read_text(encoding="utf-8"))
        springs = json.loads((lyra / str(made["springs"])).read_text(encoding="utf-8"))
        try:
            result = roundtrip.run(str(lyra / "manifest.json"), project=project)
        except (RuntimeError, ValueError) as ex:
            _ = step.need(False, f"roundtrip.run failed: {ex}")
        else:
            record = json.loads(Path(str(result["path"])).read_text(encoding="utf-8"))
            judge_cloth(step, result, record, cloth, springs)
        step.end()
    return steps


#: ``anim``'s source clips, as ``agent.motion`` names their actions: an idle (``template``'s IDLE)
#: and a walk and a run (``locomotion``'s gaits); the walk is the clip the retargeting is judged on,
#: and each state of the locomotion Anim Blueprint plays the action of its name.
ANIM_ACTIONS = ("Idle", "Walk", "Run")
ANIM_ACTION = "Walk"
#: The checks ``anim.setup`` makes with ``locomotion`` (Task 160): each must be in its result.
ANIM_CHECKS = ("locomotion.compiled", "locomotion.states", "locomotion.clips", "locomotion.transitions",
               "locomotion.play", "motion.schema", "motion.database",
               *(f"motion.match.{state}" for state in anim.LOCOMOTION_STATES))
#: ``anim``'s exports' names, which are their folders in Unreal: fresh ones, because Unreal keeps
#: an existing skeleton's reference pose when an import replaces its mesh, and Lyra's and the
#: mannequin's earlier imports (gap list 5's, and before unit bones) hold the unit scale on their
#: root bones.
ANIM_TARGET = "AnimLyra"
ANIM_SOURCE = "AnimMannequin"

#: Blender side of ``anim``, in the copy's lyra.blend: Lyra re-exported with her chains and unit
#: bones, then the mannequin made, walked and exported the same way, beside her copy (module
#: notes). Her copy's manifest is the argument after --.
_ANIM_MAIN = """
import json
import sys
from pathlib import Path
sys.path[:0] = [@MODULES@, @TESTS@]
for _name in [m for m in sys.modules if m == "agent" or m.startswith("agent.")]:
    del sys.modules[_name]
import bpy
from agent import export, motion, rig, sculpt, skin
from mathutils import Matrix
manifest = Path(sys.argv[sys.argv.index("--") + 1])
folder = manifest.parent.parent
data = json.loads(manifest.read_text(encoding="utf-8"))
body = bpy.data.objects[data["files"][0]["meshes"][0]["object"]]
arm = body.find_armature()
# At rest, as gap list 5 exported her: unassigning an action leaves its last pose behind.
if arm.animation_data is not None:
    arm.animation_data.action = None
for bone in arm.pose.bones:
    bone.matrix_basis = Matrix.Identity(4)
lyra = export.export_asset([body], target="UE5", out_dir=str(folder / "lyra_unit"), name=@TARGET@, lods=False,
                           animations=False, springs=bool(data.get("springs")), chains=True, unit_bones=True)
lyra_report = export.verify(lyra["manifest_path"])
chains = json.loads((Path(lyra["manifest_path"]).parent / lyra["chains"]).read_text(encoding="utf-8"))
bpy.ops.wm.read_factory_settings(use_empty=True)
from test_rig_builder import humanoid
body = humanoid()
sculpt.remesh(body, 0.015)
# No IK controls: agent.motion keys FK, which build_rig's IK constraints would override.
arm = rig.build_rig(rig.markers_from_mesh(body), controls=False)
skin.bind(body, arm, max_influences=4)
idle = motion.template(arm, "IDLE")
walk = motion.locomotion(arm, gait="WALK")
run = motion.locomotion(arm, gait="RUN")
# At rest for the mesh file, as Lyra above: the file holds the scene's pose, which Unreal takes as the
# skeleton's reference pose (the clips play only in their own files).
arm.animation_data.action = None
for bone in arm.pose.bones:
    bone.matrix_basis = Matrix.Identity(4)
made = export.export_asset([body], target="UE5", out_dir=str(folder / "mannequin"), name=@SOURCE@,
                           lods=False, animations=[idle.name, walk.name, run.name], chains=True, unit_bones=True)
report = export.verify(made["manifest_path"])
print("AGENT_ANIM " + json.dumps({"lyra": lyra["manifest_path"], "lyra_verify_failed": lyra_report["failed"],
                                  "chains": len(chains["chains"]), "mannequin": made["manifest_path"],
                                  "actions": [idle.name, walk.name, run.name],
                                  "animations": [a["action"] for a in made["animations"]],
                                  "verify_failed": report["failed"]}))
"""


def judge_anim(step: gap5.Step, found: Mapping[str, Any], action: str) -> None:
    """``anim.setup``'s result: a retargeted clip of ``action``, and every check passed (each
    failed one a problem, with its value and limit); its assets, clips and checks recorded."""
    for key in ("passed", "name", "source", "assets", "clips", "checks", "path"):
        step.found[key] = found.get(key)
    clips = cast(list[dict[str, Any]], found.get("clips") or [])
    _ = step.need(any(c.get("action") == action and c.get("status") == "RETARGETED" for c in clips),
                  f"no retargeted clip of {action}: {[(c.get('action'), c.get('status')) for c in clips]}")
    checks = cast(list[dict[str, Any]], found.get("checks") or [])
    missing = [name for name in ANIM_CHECKS if name not in {c.get("name") for c in checks}]
    _ = step.need(not missing, f"no locomotion or motion-matching checks {missing} (setup ran without locomotion?)")
    for check in checks:
        _ = step.need(bool(check.get("passed")),
                      f"{check.get('name')}: {check.get('value')} (limit {check.get('limit')})")


def anim_check(out: Path, project: Path) -> list[gap5.Step]:
    """Lyra and the walking mannequin exported with their chains and unit bones, then the walk
    retargeted to her through ``anim.setup`` (module notes)."""
    step = gap5.Step("export")
    folder = out / "anim"
    for made_before in ("lyra_unit", "mannequin"):
        if (folder / made_before).exists():
            shutil.rmtree(folder / made_before)
    main = (_ANIM_MAIN.replace("@TESTS@", repr(str(gap5.ROOT / "tests" / "python" / "agent")))
            .replace("@TARGET@", repr(ANIM_TARGET))
            .replace("@SOURCE@", repr(ANIM_SOURCE)))
    _, printed, log, code = _lyra_case(folder, main, "AGENT_ANIM ", blend=True)
    if not step.need(code == 0 and len(printed) == 1, f"the anim case failed (see {log})"):
        step.end()
        return [step]
    made = printed[0]
    step.found.update({key: made.get(key) for key in ("lyra", "chains", "mannequin", "actions", "animations")})
    for who, key in (("Lyra", "lyra_verify_failed"), ("the mannequin", "verify_failed")):
        failed = [f for f in cast(list[dict[str, Any]], made[key]) if not str(f.get("check", "")).startswith("unreal ")]
        _ = step.need(not failed, f"{who}'s verify failed: {failed}")
    _ = step.need(made.get("animations") == list(ANIM_ACTIONS),
                  f"the mannequin exported {made.get('animations')}, not {list(ANIM_ACTIONS)}")
    step.end()
    with gpu.lock("unreal"):
        gym._unload_critic()  # pyright: ignore[reportPrivateUsage]  (the gym's courtesy to the critic, the same worker)
        tests, project_file = plugin_tests(project)
    if project_file is None:
        return [step, *tests]
    setup = gap5.Step("setup")
    try:
        found = anim.setup(str(made["lyra"]), retarget_from=str(made["mannequin"]), project=project,
                           locomotion=dict(zip(ANIM_ACTIONS, ANIM_ACTIONS)))
    except (RuntimeError, ValueError) as ex:
        _ = setup.need(False, f"anim.setup failed: {ex}")
    else:
        judge_anim(setup, found, ANIM_ACTION)
    setup.end()
    return [step, *tests, setup]


#: ``fx``: her smeared re-export's name, the trail's bone and where its blade runs along it (shares
#: of the bone's 6.5 cm), the flipbook's columns, rows and cell size, and the VAT's frames.
SMEAR_TARGET = "SmearLyra"
TRAIL_BONE = "weapon_r"
TRAIL_ALONG = (1.0, 12.0)
FLIPBOOK_GRID = (4, 2, 128)
VAT_FRAMES = (1, 12)
#: A morph curve's value (0..1) over which the smear shows.
SMEAR_LEVEL = 0.01
#: Seconds the Blender side of ``fx`` may take: the exports, the renders and one editor run.
FX_TIMEOUT = 3600

#: Blender side of ``fx``, in the copy's lyra.blend (module notes). Its manifest and the Unreal
#: project are the arguments after --.
_FX_MAIN = """
import json
import math
import sys
from pathlib import Path
sys.path[:0] = [@MODULES@, @UNREAL@]
for _name in [m for m in sys.modules if m == "agent" or m.startswith("agent.")]:
    del sys.modules[_name]
import bpy
from bpy_extras import anim_utils
from mathutils import Matrix
from agent import export, vfx
from agent.motion import combat
import fx
manifest, project = (Path(a) for a in sys.argv[sys.argv.index("--") + 1:][:2])
folder = manifest.parent.parent
effects = folder / "effects"
effects.mkdir(parents=True, exist_ok=True)
data = json.loads(manifest.read_text(encoding="utf-8"))
body = bpy.data.objects[data["files"][0]["meshes"][0]["object"]]
arm = body.find_armature()
slash = bpy.data.actions[@ACTION@]
key = combat.smear(body, arm, slash)
smeared_frames = []
for slot in slash.slots:
    bag = anim_utils.action_get_channelbag_for_slot(slash, slot) if slot.target_id_type == "KEY" else None
    for curve in (bag.fcurves if bag is not None else []):
        if curve.data_path == f'key_blocks["{key}"].value':
            smeared_frames = sorted({round(point.co.x) for point in curve.keyframe_points if point.co.y > 0.5})
trail = combat.export_trail(arm, slash, bone=@BONE@, base=@BASE@, tip=@TIP@,
                            filepath=str(effects / "Slash.trail.json"))
# At rest for the mesh file, as the anim case exports her.
arm.animation_data.action = None
for bone in arm.pose.bones:
    bone.matrix_basis = Matrix.Identity(4)
smeared = export.export_asset([body], target="UE5", out_dir=str(folder / "smear"), name=@TARGET@, lods=False,
                              animations=[slash.name])
smear_report = export.verify(smeared["manifest_path"])
scene = bpy.context.scene
smear = {"frames": smeared_frames, "first": int(round(slash.frame_range[0])),
         "fps": scene.render.fps / scene.render.fps_base, "action": slash.name}

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps, scene.render.fps_base = 24, 1.0
burst = bpy.data.objects.new("Burst", bpy.data.meshes.new("Burst"))
scene.collection.objects.link(burst)
import bmesh
made = bmesh.new()
bmesh.ops.create_icosphere(made, subdivisions=3, radius=0.5)
made.to_mesh(burst.data)
made.free()
glow = bpy.data.materials.new("Glow")
glow.diffuse_color = (1.0, 0.75, 0.3, 1.0)
burst.data.materials.append(glow)
for frame, size in ((1, 0.2), (8, 1.0)):
    burst.scale = (size, size, size)
    burst.keyframe_insert("scale", frame=frame)
columns, rows, cell = @GRID@
sheet = vfx.render_flipbook(burst, frame_start=1, frame_end=8, columns=columns, rows=rows, cell=cell,
                            out_path=str(effects / "Burst.png"), engine="BLENDER_WORKBENCH")

flag = bpy.data.objects.new("Flag", bpy.data.meshes.new("Flag"))
scene.collection.objects.link(flag)
made = bmesh.new()
bmesh.ops.create_grid(made, x_segments=24, y_segments=12, size=0.5)
made.to_mesh(flag.data)
made.free()
flag.rotation_euler = (math.pi / 2, 0.0, 0.0)  # upright, waving out of its plane
flag.location = (0.0, 0.0, 1.0)
wave = flag.modifiers.new("Wave", "WAVE")
wave.height, wave.width, wave.narrowness, wave.speed = 0.25, 0.7, 1.0, 0.06
start, end = @VAT_FRAMES@
baked = vfx.export_vat(flag, frame_start=start, frame_end=end, out_dir=str(folder / "vat_bake"))
played = bpy.data.objects[baked["object"]]
vat = export.export_asset([played], target="UE5", out_dir=str(folder / "vat"), name="Flag", lods=False, vat=True)
vat_report = export.verify(vat["manifest_path"])
vat_built = fx.build("VAT", vat["manifest_path"], project=str(project))
print("AGENT_FX " + json.dumps({
    "smear": smear, "smear_manifest": smeared["manifest_path"], "smear_script": str(Path(smeared["manifest_path"]).parent / smeared["script"]),
    "smear_verify_failed": smear_report["failed"], "trail": trail["path"], "trail_points": trail["frames"],
    "flipbook": sheet["manifest"], "vat": vat["manifest_path"], "vat_verify_failed": vat_report["failed"],
    "vat_built": vat_built}))
"""


def judge_fx(step: gap5.Step, result: Mapping[str, Any], kind: str) -> None:
    """``fx.build``'s result for ``kind``: every check passed (each failed one a problem, with its
    value and limit), and a VAT's silhouettes judged; the system, checks, shots and files recorded."""
    for key in ("system", "checks", "shots", "silhouettes", "path", "log"):
        step.found[key] = result.get(key)
    if not step.need(result.get("kind") == kind, f"fx.build made a {result.get('kind')}, not a {kind}"):
        return
    for check in cast(list[dict[str, Any]], result.get("checks") or []):
        _ = step.need(bool(check.get("passed")), f"{check.get('name')}: {check.get('value')} (limit {check.get('limit')})")
    if kind == "VAT":
        silhouettes = cast(list[dict[str, Any]] | None, result.get("silhouettes"))
        _ = step.need(silhouettes is not None and len(silhouettes) == fx.SHOTS,
                      f"the VAT's silhouettes were not judged inside Blender ({silhouettes!r})")


def _curve_at(times: Sequence[float], values: Sequence[float], at: float) -> float:
    """A curve's keys read at ``at``: linearly between them, held past either end."""
    if not times:
        return 0.0
    if at <= times[0]:
        return float(values[0])
    for (t0, v0), (t1, v1) in zip(zip(times, values, strict=True), zip(times[1:], values[1:], strict=True), strict=False):
        if at <= t1:
            return float(v0) if t1 <= t0 else float(v0) + (float(v1) - float(v0)) * (at - t0) / (t1 - t0)
    return float(values[-1])


def judge_smear(step: gap5.Step, reports: Sequence[Mapping[str, Any]], smear: Mapping[str, Any]) -> None:
    """``check_combat_import``'s readback of the smeared export: a mesh with the ``smear`` morph
    target, and the slash's ``smear`` curve over ``SMEAR_LEVEL`` on exactly ``smear``'s frames
    (read at each frame of the sequence, from its ``first`` at its ``fps``)."""
    by_step = {str(r.get("step")): r for r in reports}
    if not step.need("sequences" in by_step and "morphs" in by_step, f"the check reported {sorted(by_step)}"):
        return
    morphs = cast(dict[str, list[str]], by_step["morphs"].get("morphs") or {})
    step.found["morphs"] = morphs
    _ = step.need(any("smear" in names for names in morphs.values()), f"no smear morph target on {morphs}")
    sequences = cast(dict[str, dict[str, Any]], by_step["sequences"].get("sequences") or {})
    sequence: dict[str, Any] = sequences.get(str(smear["action"])) or {}
    if not step.need(bool(sequence) and not sequence.get("missing"), f"no sequence of {smear['action']}: {sorted(sequences)}"):
        return
    curves = cast(dict[str, dict[str, list[float]]], sequence.get("curves") or {})
    curve = curves.get("smear")
    if not step.need(curve is not None, f"no smear curve on {smear['action']}: {sorted(curves)}"):
        return
    assert curve is not None
    fps, first = float(smear["fps"]), int(smear["first"])
    count = round(float(sequence.get("length") or 0.0) * fps) + 1
    shown = [first + k for k in range(count)
             if _curve_at(curve["times"], curve["values"], k / fps) > SMEAR_LEVEL]
    expected = sorted(int(f) for f in cast(list[int], smear["frames"]))
    step.found.update({"frames_expected": expected, "frames_unreal": shown})
    _ = step.need(bool(expected) and shown == expected,
                  f"the smear curve shows on frames {shown}, not the smear's {expected}")


def fx_check(out: Path, project: Path) -> list[gap5.Step]:
    """The plugins' tests, then the effects made in Blender and built in Unreal, then Lyra's smear
    read back (module notes)."""
    with gpu.lock("unreal"):
        gym._unload_critic()  # pyright: ignore[reportPrivateUsage]  (the gym's courtesy to the critic, the same worker)
        tests, project_file = plugin_tests(project)
    if project_file is None:
        return tests
    step = gap5.Step("export")
    folder = out / "fx"
    for made_before in ("smear", "vat", "vat_bake", "effects"):
        if (folder / made_before).exists():
            shutil.rmtree(folder / made_before)
    main = (_FX_MAIN.replace("@UNREAL@", repr(str(TOOLS / "unreal"))).replace("@ACTION@", repr(STRIP_ACTION))
            .replace("@BONE@", repr(TRAIL_BONE)).replace("@BASE@", repr(TRAIL_ALONG[0]))
            .replace("@TIP@", repr(TRAIL_ALONG[1])).replace("@TARGET@", repr(SMEAR_TARGET))
            .replace("@GRID@", repr(FLIPBOOK_GRID)).replace("@VAT_FRAMES@", repr(VAT_FRAMES)))
    _, printed, log, code = _lyra_case(folder, main, "AGENT_FX ", blend=True, extra=(str(project),), timeout=FX_TIMEOUT)
    if not step.need(code == 0 and len(printed) == 1, f"the fx case failed (see {log})"):
        step.end()
        return [*tests, step]
    made = printed[0]
    step.found.update({key: made.get(key) for key in ("smear", "smear_manifest", "trail", "trail_points", "flipbook",
                                                      "vat")})
    for what, key in (("the smeared Lyra", "smear_verify_failed"), ("the VAT", "vat_verify_failed")):
        failed = [f for f in cast(list[dict[str, Any]], made[key]) if not str(f.get("check", "")).startswith("unreal ")]
        _ = step.need(not failed, f"{what}'s verify failed: {failed}")
    step.end()
    steps = [*tests, step]
    vat = gap5.Step("vat")
    judge_fx(vat, cast(dict[str, Any], made["vat_built"]), "VAT")
    vat.end()
    steps.append(vat)
    for kind, key in (("TRAIL", "trail"), ("FLIPBOOK", "flipbook")):
        built = gap5.Step(key)
        try:
            result = fx.build(kind, str(made[key]), project=project)
        except (RuntimeError, ValueError) as ex:
            _ = built.need(False, f"fx.build failed: {ex}")
        else:
            judge_fx(built, result, kind)
        built.end()
        steps.append(built)
    smear = gap5.Step("smear")
    with gpu.lock("unreal"):
        gym._unload_critic()  # pyright: ignore[reportPrivateUsage]  (as above)
        run = ue.run_script(project_file, TOOLS / "unreal" / "check_combat_import.py",
                            args={"script": str(made["smear_script"])})
    smear.found.update({"log": str(run.log), "returncode": run.returncode})
    _ = smear.need(run.returncode == 0, f"Unreal exited with {run.returncode} (log {run.log})")
    reports = cast(list[dict[str, Any]], ue.results(run.log.read_text(encoding="utf-8", errors="replace").splitlines()))
    judge_smear(smear, reports, cast(dict[str, Any], made["smear"]))
    smear.end()
    steps.append(smear)
    return steps


#: The level ``world`` makes, and its HLOD layers (instancing, merged mesh).
WORLD_NAME = "District"
WORLD_LAYERS = ("Instanced", "Merged")
#: The terrain masks ``world`` paints (``agent.terrain.masks``'s).
WORLD_MASKS = ("slope", "height")
#: Metres round the middle block within which its street lamps are placed.
WORLD_LAMP_REACH = 10.0
#: Seconds the Blender side of ``world`` may take: the district and its exports.
WORLD_BLENDER_TIMEOUT = 1800

#: Blender side of ``world``, in an empty file (module notes). Its folder is the argument after --.
_WORLD_MAIN = """
import json
import sys
from pathlib import Path
sys.path[:0] = [@MODULES@, @TOOLS@]
for _name in [m for m in sys.modules if m == "agent" or m.startswith("agent.")]:
    del sys.modules[_name]
import bpy
import numpy as np
from mathutils import Matrix, Vector
from agent import building, city, export, terrain
import validate_gap5 as gap5
folder = Path(sys.argv[sys.argv.index("--") + 1])
bpy.ops.wm.read_factory_settings(use_empty=True)
size, cell, heights = gap5._GROUND
hf = terrain.generate(size, cell_size=cell, kind="HILLS", height_range=heights, seed=7)
graph = city.road_network(gap5._DISTRICT, kind="GRID", seed=7)
flat = city.conform_terrain(hf, graph, sidewalk=gap5._SIDEWALK)
sidecar = terrain.export_heightmap(flat, str(folder / "terrain" / "district.png"), engine="UE5")
fields = terrain.masks(flat)
masks = terrain.export_masks({name: fields[name] for name in @MASKS@}, str(folder / "terrain"), bit_depth=8)
blocks = city.blocks(graph, sidewalk=gap5._SIDEWALK)
middle = int(np.argmin([float(np.linalg.norm(block.mean(axis=0))) for block in blocks]))
lots = city.lots(blocks[middle], seed=middle)
made = city.populate(lots, style="VICTORIAN", floors=(2, 5), seed=7, heightfield=flat, name="Block")
placed, names, manifests, failed = [], {}, [], []
built = [child for child in made.children if any(obj.type == "MESH" for obj in child.all_objects)]
for index, child in enumerate(built):
    record = json.loads(child[building.BUILDING_RECORD])
    corners = np.array(record["footprint"])[:, :2]
    centre = Vector((*corners.mean(axis=0), float(record["level"])))
    for obj in child.all_objects:
        if obj.parent is None:
            obj.matrix_world = Matrix.Translation(-centre) @ obj.matrix_world
    asset = f"Building{index:02d}"
    exported = export.export_asset([obj for obj in child.all_objects if obj.type == "MESH"], target="UE5",
                                   out_dir=str(folder / "assets" / asset), name=asset, lods=False)
    failed += [f for f in export.verify(exported["manifest_path"])["failed"]
               if not str(f.get("check", "")).startswith("unreal ")]
    manifests.append(exported["manifest_path"])
    holder = bpy.data.objects.new(f"{child.name}_at", None)
    holder.instance_type = "COLLECTION"
    holder.instance_collection = child
    holder.location = centre
    bpy.context.scene.collection.objects.link(holder)
    names[child.name] = asset
    placed.append(holder)
lamp = gap5._prop("Lamp", [((0.0, 0.0, 2.25), (0.16, 0.16, 4.5)), ((0.0, -0.45, 4.4), (0.25, 0.9, 0.12))])
furniture = city.furniture(graph, {"lamp": lamp}, heightfield=flat, name="Lamps")
low, high = blocks[middle].min(axis=0) - @REACH@, blocks[middle].max(axis=0) + @REACH@
lamps = [obj for obj in furniture.objects if all(low[k] <= obj.location[k] <= high[k] for k in range(2))]
if lamps:
    lamp.hide_set(False)
    lamp.hide_render = False
    exported = export.export_asset([lamp], target="UE5", out_dir=str(folder / "assets" / "Lamp"), name="Lamp",
                                   lods=False)
    manifests.append(exported["manifest_path"])
    names[lamp.data.name] = "Lamp"
layout = export.layout.export_layout([*placed, *lamps], str(folder / "layout" / "block_layout.json"), names=names)
print("AGENT_WORLD " + json.dumps({
    "heightmap": str(folder / "terrain" / "district.json"), "masks": {k: str(v) for k, v in masks.items()},
    "layout": layout["filepath"], "assets": manifests, "buildings": len(placed), "lamps": len(lamps),
    "placements": len(layout["placements"]), "cells": len(layout["cells"]), "verify_failed": failed,
    "height_range_m": [sidecar["height_min_m"], sidecar["height_max_m"]], "size": [sidecar["width"], sidecar["height"]]}))
"""


def judge_world(step: gap5.Step, result: Mapping[str, Any], made: Mapping[str, Any]) -> None:
    """``world.build``'s result for the district: every check passed (each failed one a problem,
    with its value and limit), planned with ``made``'s placement count (the layout Blender wrote),
    and an ``hlod.<layer>`` check for each of ``WORLD_LAYERS`` (each layer holds placements); the
    level, checks, logs and report recorded."""
    for key in ("map", "checks", "logs", "path"):
        step.found[key] = result.get(key)
    checks = cast(list[dict[str, Any]], result.get("checks") or [])
    for check in checks:
        _ = step.need(bool(check.get("passed")), f"{check.get('name')}: {check.get('value')} (limit {check.get('limit')})")
    by_name = {str(check.get("name")): check for check in checks}
    planned = by_name.get("placements", {}).get("limit")
    _ = step.need(planned == made.get("placements"),
                  f"the level was planned with {planned} placements, not the layout's {made.get('placements')}")
    for layer in WORLD_LAYERS:
        _ = step.need(f"hlod.HL_{layer}" in by_name, f"no hlod.HL_{layer} check: that HLOD layer holds no placement")


def world_check(out: Path, project: Path) -> list[gap5.Step]:
    """The plugins' tests, then the district made in Blender and built into a World Partition level
    in Unreal (module notes)."""
    with gpu.lock("unreal"):
        gym._unload_critic()  # pyright: ignore[reportPrivateUsage]  (the gym's courtesy to the critic, the same worker)
        tests, project_file = plugin_tests(project)
    if project_file is None:
        return tests
    step = gap5.Step("export")
    folder = out / "world"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    script = folder / "world_case.py"
    _ = script.write_text(_WORLD_MAIN.replace("@MODULES@", repr(str(gap5.MODULES))).replace("@TOOLS@", repr(str(TOOLS)))
                          .replace("@MASKS@", repr(WORLD_MASKS)).replace("@REACH@", repr(WORLD_LAMP_REACH)),
                          encoding="utf-8")
    line = [str(gap5.BLENDER), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(script),
            "--", str(folder)]
    done = subprocess.run(line, capture_output=True, text=True, timeout=WORLD_BLENDER_TIMEOUT, check=False)
    log = folder / "world_case.log"
    _ = log.write_text(done.stdout + done.stderr, encoding="utf-8")
    printed = [cast(dict[str, Any], json.loads(text[len("AGENT_WORLD "):])) for text in done.stdout.splitlines()
               if text.startswith("AGENT_WORLD ")]
    if not step.need(done.returncode == 0 and len(printed) == 1, f"the world case failed (see {log})"):
        step.end()
        return [*tests, step]
    made = printed[0]
    step.found.update({key: made.get(key) for key in ("size", "height_range_m", "buildings", "lamps", "placements",
                                                      "cells", "layout")})
    _ = step.need(not made["verify_failed"], f"an asset's verify failed: {made['verify_failed']}")
    _ = step.need(int(made["buildings"]) > 0 and int(made["lamps"]) > 1,
                  f"{made['buildings']} buildings and {made['lamps']} lamps: each HLOD layer needs placements")
    step.end()
    built = gap5.Step("world")
    try:
        result = world.build(str(made["heightmap"]), layout=str(made["layout"]),
                             masks=cast(dict[str, str], made["masks"]), assets=cast(list[str], made["assets"]),
                             hlod_layers=WORLD_LAYERS, name=WORLD_NAME, project=project)
    except (RuntimeError, ValueError) as ex:
        _ = built.need(False, f"world.build failed: {ex}")
    else:
        judge_world(built, result, made)
    built.end()
    return [*tests, step, built]


#: The level ``pcg`` makes.
PCG_NAME = "Exports"
#: The props ``pcg`` exports and places: per prop its boxes (centre, size, in metres) and the
#: spots (x, y) its copies stand on.
PCG_PROPS = (("Lamp", (((0.0, 0.0, 2.25), (0.16, 0.16, 4.5)), ((0.0, -0.45, 4.4), (0.25, 0.9, 0.12))),
              ((-12.0, -6.0), (-4.0, -6.0), (4.0, -6.0), (12.0, -6.0))),
             ("Crate", (((0.0, 0.0, 0.4), (0.8, 0.8, 0.8)),), ((-8.0, 6.0), (0.0, 6.0), (8.0, 6.0))))
#: The scatter's candidates per square metre and least spacing (metres).
PCG_SCATTER = (0.002, 6.0)
#: The chance a scattered point is a prop (else foliage).
PCG_PROP_SHARE = 0.25
#: The gameplay blockout: per piece its boxes (centre, size, in metres).
PCG_BLOCKOUT = (("Ground", (((0.0, 0.0, -0.1), (80.0, 80.0, 0.2)),)),
                ("Tower", (((0.0, 20.0, 4.0), (12.0, 12.0, 8.0)),)),
                ("Platform", (((-20.0, 0.0, 1.25), (6.0, 10.0, 2.5)),)))
#: Per graph, the export case's counts its planned instances add up to.
PCG_COUNTS = {"layout": ("placements",), "points": ("scattered",), "gameplay": ("ledges", "grapple_points")}
#: Seconds the Blender side of ``pcg`` may take: two props' exports, the scatter and the markers.
PCG_BLENDER_TIMEOUT = 900

#: Blender side of ``pcg``, in an empty file (module notes). Its folder is the argument after --.
_PCG_MAIN = """
import json
import sys
from pathlib import Path
sys.path[:0] = [@MODULES@, @TOOLS@]
for _name in [m for m in sys.modules if m == "agent" or m.startswith("agent.")]:
    del sys.modules[_name]
import bpy
import numpy as np
from agent import export, gameplay, terrain
import validate_gap5 as gap5
folder = Path(sys.argv[sys.argv.index("--") + 1])
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
manifests, placed, names, failed = [], [], {}, []
for asset, parts, spots in @PROPS@:
    prop = gap5._prop(asset, parts)
    prop.hide_set(False)
    prop.hide_render = False
    exported = export.export_asset([prop], target="UE5", out_dir=str(folder / "assets" / asset), name=asset,
                                   lods=False)
    failed += [f for f in export.verify(exported["manifest_path"])["failed"]
               if not str(f.get("check", "")).startswith("unreal ")]
    manifests.append(exported["manifest_path"])
    names[prop.data.name] = asset
    for index, (x, y) in enumerate(spots):
        standing = bpy.data.objects.new(f"{asset}_{index}", prop.data)
        standing.location = (x, y, 0.0)
        standing.rotation_euler[2] = 0.5 * index
        scene.collection.objects.link(standing)
        placed.append(standing)
layout = export.layout.export_layout(placed, str(folder / "layout" / "props_layout.json"), names=names)
size, cell, heights = gap5._GROUND
hf = terrain.generate(size, cell_size=cell, kind="HILLS", height_range=heights, seed=7)
gentle = np.clip(1.0 - 2.0 * terrain.masks(hf)["slope"], 0.0, 1.0)
density, spacing = @SCATTER@
points = terrain.scatter(hf, gentle, density=density, min_distance=spacing, seed=7)
rng = np.random.default_rng(7)
kinds = ["prop" if value < @PROP_SHARE@ else "foliage" for value in rng.random(len(points))]
scales = [round(0.8 + 0.6 * float(value), 3) for value in rng.random(len(points))]
scattered = terrain.export_points(points, str(folder / "scatter" / "scatter_points.json"),
                                  attributes={"Kind": kinds, "Scale": scales})
level = []
for piece, parts in @BLOCKOUT@:
    obj = gap5._prop(piece, parts)
    obj.hide_set(False)
    obj.hide_render = False
    level.append(obj)
spawn = bpy.data.objects.new("Spawn", None)
spawn.location = (0.0, -10.0, 0.0)
scene.collection.objects.link(spawn)
gameplay.tag(spawn, "spawn", team=1)
markers = gameplay.export_gameplay([*level, spawn], str(folder / "gameplay" / "blockout_gameplay.json"))
print("AGENT_PCG " + json.dumps({
    "layout": layout["filepath"], "assets": manifests, "placements": len(layout["placements"]),
    "points": scattered["filepath"], "scattered": scattered["count"],
    "kinds": {kind: kinds.count(kind) for kind in sorted(set(kinds))},
    "gameplay": markers["filepath"], "ledges": len(markers["ledges"]),
    "grapple_points": len(markers["grapple_points"]), "tags": len(markers["tags"]), "verify_failed": failed}))
"""


def judge_pcg(step: gap5.Step, result: Mapping[str, Any], made: Mapping[str, Any]) -> None:
    """``pcg.build``'s result for the exports: every check passed (each failed one a problem, with
    its value and limit), and a ``graph.<kind>`` check for each of ``PCG_COUNTS``, its planned
    instances adding up to the count Blender wrote; the level, checks, graphs, log and report
    recorded."""
    for key in ("map", "checks", "graphs", "log", "path"):
        step.found[key] = result.get(key)
    checks = cast(list[dict[str, Any]], result.get("checks") or [])
    for check in checks:
        _ = step.need(bool(check.get("passed")), f"{check.get('name')}: {check.get('value')} (limit {check.get('limit')})")
    by_name = {str(check.get("name")): check for check in checks}
    for kind, keys in PCG_COUNTS.items():
        check = by_name.get(f"graph.{kind}")
        if check is None:
            _ = step.need(False, f"no graph.{kind} check: no {kind} graph was made")
            continue
        limit = check.get("limit")
        planned = sum(int(count) for count in cast(Mapping[str, int], limit).values()) if isinstance(limit, Mapping) else None
        wanted = sum(int(made.get(key) or 0) for key in keys)
        _ = step.need(planned == wanted, f"graph.{kind} was planned with {planned} instances, not the file's {wanted}")


def pcg_check(out: Path, project: Path) -> list[gap5.Step]:
    """The plugins' tests, then props, scattered points and gameplay markers exported in Blender and
    spawned by PCG graphs in Unreal (module notes)."""
    with gpu.lock("unreal"):
        gym._unload_critic()  # pyright: ignore[reportPrivateUsage]  (the gym's courtesy to the critic, the same worker)
        tests, project_file = plugin_tests(project)
    if project_file is None:
        return tests
    step = gap5.Step("export")
    folder = out / "pcg"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    script = folder / "pcg_case.py"
    replaced = {"@MODULES@": repr(str(gap5.MODULES)), "@TOOLS@": repr(str(TOOLS)), "@PROPS@": repr(PCG_PROPS),
                "@SCATTER@": repr(PCG_SCATTER), "@PROP_SHARE@": repr(PCG_PROP_SHARE), "@BLOCKOUT@": repr(PCG_BLOCKOUT)}
    text = _PCG_MAIN
    for mark, value in replaced.items():
        text = text.replace(mark, value)
    _ = script.write_text(text, encoding="utf-8")
    line = [str(gap5.BLENDER), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(script),
            "--", str(folder)]
    done = subprocess.run(line, capture_output=True, text=True, timeout=PCG_BLENDER_TIMEOUT, check=False)
    log = folder / "pcg_case.log"
    _ = log.write_text(done.stdout + done.stderr, encoding="utf-8")
    printed = [cast(dict[str, Any], json.loads(text[len("AGENT_PCG "):])) for text in done.stdout.splitlines()
               if text.startswith("AGENT_PCG ")]
    if not step.need(done.returncode == 0 and len(printed) == 1, f"the pcg case failed (see {log})"):
        step.end()
        return [*tests, step]
    made = printed[0]
    step.found.update({key: made.get(key) for key in ("placements", "scattered", "kinds", "ledges", "grapple_points",
                                                      "tags", "layout", "points", "gameplay")})
    _ = step.need(not made["verify_failed"], f"an asset's verify failed: {made['verify_failed']}")
    kinds = cast(dict[str, int], made["kinds"])
    _ = step.need(int(made["placements"]) > 0 and sorted(kinds) == ["foliage", "prop"],
                  f"{made['placements']} placements and points of kinds {sorted(kinds)}: each graph needs points")
    _ = step.need(int(made["ledges"]) > 0 and int(made["grapple_points"]) > 0,
                  f"{made['ledges']} ledges and {made['grapple_points']} grapple points: the blockout needs both")
    step.end()
    built = gap5.Step("pcg")
    try:
        result = pcg.build(layout=str(made["layout"]), points=str(made["points"]), gameplay=str(made["gameplay"]),
                           assets=cast(list[str], made["assets"]), name=PCG_NAME, project=project)
    except (RuntimeError, ValueError) as ex:
        _ = built.need(False, f"pcg.build failed: {ex}")
    else:
        judge_pcg(built, result, made)
    built.end()
    return [*tests, step, built]


#: The car ``gameplay`` rigs and exports: its wheels' radius and width (m) and each wheel's slot
#: and centre (x, y), its box body 4.2 x 1.8 m from 0.3 to 1.5 m up. It faces +X, as Unreal's Chaos
#: vehicles drive.
GAMEPLAY_CAR = (0.33, 0.22, (("FL", (1.35, 0.85)), ("FR", (1.35, -0.85)), ("RL", (-1.35, 0.85)), ("RR", (-1.35, -0.85))))
#: Per query kind: the AGENT_GAMEPLAY list it asks about, its markers' ends (a segment's two, a
#: point's one) and its reach (cm: the traversal abilities' own MaxDistance).
GAMEPLAY_KINDS: dict[str, tuple[str, tuple[str, ...], float]] = {
    "ledge": ("ledges", ("start", "end"), 200.0), "vault": ("vaults", ("start", "end"), 150.0),
    "grapple": ("grapple_points", ("position",), 3000.0)}
#: How many markers of each kind ``gameplay`` asks about, spread through the file's list.
GAMEPLAY_QUERIES = 3
#: How far (cm) out along a marker's normal (from a segment's middle) its query stands.
GAMEPLAY_STANDOFF = 40.0
#: Centimetres within which Unreal's answers and readbacks agree with the files.
GAMEPLAY_TOLERANCE = 0.01
#: The content folder ``gameplay`` imports into (not saved).
GAMEPLAY_FOLDER = "/Game/GameplayCheck"
#: Seconds the Blender side of ``gameplay`` may take: the district block, its markers, its export
#: and sight pairs, and the car.
GAMEPLAY_BLENDER_TIMEOUT = 900
#: Grapple sight on the district (D117): how far (cm) each eye stands from its grapple point, on a
#: ring of ``GAMEPLAY_SIGHT_AZIMUTHS`` directions at each of ``GAMEPLAY_SIGHT_ELEVATIONS`` (degrees
#: above level).
GAMEPLAY_SIGHT_DISTANCE = 2000.0
GAMEPLAY_SIGHT_AZIMUTHS = 12
GAMEPLAY_SIGHT_ELEVATIONS = (0.0, 20.0, 40.0)
#: How far (cm) an eye is moved along each axis to try it: a pair's answer must not change within it.
GAMEPLAY_SIGHT_JITTER = 5.0
#: The traversal library's sight slack (cm, ``VISIBILITY_SLACK``): a point counts as seen when the
#: first thing its sight line meets is within it of the point. Blender's pairs keep half of it.
GAMEPLAY_SIGHT_SLACK = 10.0
#: How far (cm) before a hidden point the sight line must meet the district.
GAMEPLAY_SIGHT_MARGIN = 100.0
#: Centimetres within which the district's bounds in Unreal agree with Blender's.
GAMEPLAY_DISTRICT_TOLERANCE = 1.0
#: A ray caster in Unreal's space (cm): from ``origin`` along the unit ``direction`` within
#: ``distance``, the first face met (its distance, and whether it was met from behind) or None.
Trace = Callable[[Sequence[float], Sequence[float], float], tuple[float, bool] | None]
_AXES = tuple(tuple(float(value) for value in np.eye(3)[axis] * sign) for axis in range(3) for sign in (1.0, -1.0))
#: How far (cm) the rays testing whether an eye is inside a solid reach.
_INSIDE_REACH = 1.0e7

#: Blender side of ``gameplay``, in an empty file (module notes). Its folder is the argument after --.
_GAMEPLAY_MAIN = """
import json
import sys
from pathlib import Path
sys.path[:0] = [@MODULES@, @TOOLS@]
for _name in [m for m in sys.modules if m == "agent" or m.startswith("agent.")]:
    del sys.modules[_name]
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from agent import city, export, gameplay, shapes, terrain, vehicle
import validate_gap5 as gap5
import validate_gap6_ue as v6
folder = Path(sys.argv[sys.argv.index("--") + 1])
bpy.ops.wm.read_factory_settings(use_empty=True)
size, cell, heights = gap5._GROUND
hf = terrain.generate(size, cell_size=cell, kind="HILLS", height_range=heights, seed=7)
graph = city.road_network(gap5._DISTRICT, kind="GRID", seed=7)
flat = city.conform_terrain(hf, graph, sidewalk=gap5._SIDEWALK)
blocks = city.blocks(graph, sidewalk=gap5._SIDEWALK)
middle = int(np.argmin([float(np.linalg.norm(block.mean(axis=0))) for block in blocks]))
lots = city.lots(blocks[middle], seed=middle)
made = city.populate(lots, style="VICTORIAN", floors=(2, 5), seed=7, heightfield=flat, name="Block")
level = [obj for obj in made.all_objects if obj.type == "MESH"]
_ = gameplay.climbable(level)
spawn = bpy.data.objects.new("Spawn", None)
spawn.location = (float(blocks[middle].mean(axis=0)[0]), float(blocks[middle].mean(axis=0)[1]), 0.0)
bpy.context.scene.collection.objects.link(spawn)
gameplay.tag(spawn, "spawn", team=1)
markers = gameplay.export_gameplay([*level, spawn], str(folder / "gameplay" / "district_gameplay.json"))
# The district as one static asset, to stand at Unreal's origin where Blender has it, and the sight
# pairs its grapple points are asked about there: picked against the district in Unreal's space.
district = export.export_asset(level, target="UE5", out_dir=str(folder / "district"), name="District", lods=False)
to_ue = export.to_engine("UE5")
depsgraph = bpy.context.evaluated_depsgraph_get()
vertices, polygons = [], []
for obj in level:
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    points = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", points)
    matrix = np.array(evaluated.matrix_world)
    start = len(vertices)
    vertices.extend(((points.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]) @ to_ue.T).tolist())
    flip = np.linalg.det(to_ue) * np.linalg.det(matrix[:3, :3]) < 0.0  # outward normals in Unreal's space
    for polygon in mesh.polygons:
        indices = [start + index for index in polygon.vertices]
        polygons.append(indices[::-1] if flip else indices)
    evaluated.to_mesh_clear()
tree = BVHTree.FromPolygons(vertices, polygons)
def trace(origin, direction, distance):
    along = Vector(direction)
    location, normal, _index, far = tree.ray_cast(Vector(origin), along, distance)
    return None if location is None else (far, normal.dot(along) > 0.0)
low, high = np.min(vertices, axis=0), np.max(vertices, axis=0)
sight = {"script": str(Path(district["manifest_path"]).parent / district["script"]),
         "mesh": f"/Game/{district['name']}/SM_{district['name']}",
         "bounds": {"min": low.tolist(), "max": high.tolist()},
         "pairs": v6.sight_pairs(markers["grapple_points"], trace)}
radius, width, wheels = @CAR@
def section(z):
    return [(-2.1, -0.9, z), (2.1, -0.9, z), (2.1, 0.9, z), (-2.1, 0.9, z)]
car = [shapes.loft([section(0.3), section(1.5)], name="Body")]
car += [shapes.tube([(x, y - 0.5 * width, radius), (x, y + 0.5 * width, radius)], radius, sides=24, cap="NGON",
                    name=f"Wheel{slot}") for slot, (x, y) in wheels]
written = vehicle.export_vehicle(vehicle.rig(car, forward=(1.0, 0.0, 0.0)), str(folder / "vehicle" / "car_vehicle.json"))
print("AGENT_GAMEPLAY " + json.dumps({
    "gameplay": markers["filepath"], "vehicle": written["filepath"], "buildings": len(level),
    **{key: len(markers[key]) for key in ("ledges", "vaults", "grapple_points", "climbable", "tags")},
    "wheels": len(written["wheels"]), "forward": written["forward"], "mass": written["mass"], "district": sight}))
"""


def _marker_distance(location: Sequence[float], ends: Sequence[Sequence[float]]) -> float:
    """``location``'s distance to a marker, as the traversal library measures it: to its one point,
    or to the nearest point of its segment (``ends``)."""
    at, start = np.asarray(location, dtype=np.float64), np.asarray(ends[0], dtype=np.float64)
    if len(ends) == 1:
        return float(np.linalg.norm(at - start))
    along = np.asarray(ends[1], dtype=np.float64) - start
    length = float(along @ along)
    t = 0.0 if length == 0.0 else min(max(float((at - start) @ along) / length, 0.0), 1.0)
    return float(np.linalg.norm(at - (start + t * along)))


def gameplay_queries(markers: Mapping[str, Any]) -> list[dict[str, Any]]:
    """
    The queries ``gameplay`` puts to Unreal's traversal library about an AGENT_GAMEPLAY file
    (``markers``, its JSON), each with the answer the file gives. Per kind of ``GAMEPLAY_KINDS``, in
    its order: up to ``GAMEPLAY_QUERIES`` of its markers spread through its list, each asked about
    from ``GAMEPLAY_STANDOFF`` out along its normal (a segment's from its middle); then per kind one
    query far from every marker (beyond them all by more than any reach).

    :return: Per query its ``kind``, ``location`` (cm), ``reach`` (the kind's) and ``nearest``: the
        distance to the nearest marker of its kind within reach, by the library's measure (a
        segment's nearest point, a grapple point itself), or None when none is.
    """
    listed = {kind: [cast(Mapping[str, Any], marker) for marker in cast(list[Any], markers.get(key) or [])]
              for kind, (key, _ends, _reach) in GAMEPLAY_KINDS.items()}

    def query(kind: str, location: Sequence[float]) -> dict[str, Any]:
        _key, ends, reach = GAMEPLAY_KINDS[kind]
        away = [_marker_distance(location, [marker[end] for end in ends]) for marker in listed[kind]]
        within = [distance for distance in away if distance <= reach]
        return {"kind": kind, "location": [float(value) for value in location], "reach": reach,
                "nearest": min(within) if within else None}

    queries: list[dict[str, Any]] = []
    points: list[Sequence[float]] = []
    for kind, (_key, ends, _reach) in GAMEPLAY_KINDS.items():
        found = listed[kind]
        points += [marker[end] for marker in found for end in ends]
        spread = max(GAMEPLAY_QUERIES - 1, 1)
        picks = sorted({round(k * (len(found) - 1) / spread) for k in range(GAMEPLAY_QUERIES)}) if found else []
        for index in picks:
            marker = found[index]
            middle = np.mean([np.asarray(marker[end], dtype=np.float64) for end in ends], axis=0)
            queries.append(query(kind, (middle + GAMEPLAY_STANDOFF * np.asarray(marker["normal"], dtype=np.float64))
                                 .tolist()))
    corner = np.max(np.asarray(points, dtype=np.float64), axis=0) if points else np.zeros(3)
    far = corner + np.array((max(reach for _key, _ends, reach in GAMEPLAY_KINDS.values()) + 1000.0, 0.0, 0.0))
    queries += [query(kind, far.tolist()) for kind in GAMEPLAY_KINDS]
    return queries


def _sight(trace: Trace, eye: npt.NDArray[np.float64], point: npt.NDArray[np.float64]) -> bool | None:
    """Whether ``point`` is seen from ``eye`` (True: nothing on the way to it until within half the
    library's slack of it), hidden (False: a face met from the front ``GAMEPLAY_SIGHT_MARGIN`` or
    more before it) or neither (None: in between, or the eye inside a solid, which some ray along
    an axis leaves through a face met from behind)."""
    for axis in _AXES:
        hit = trace(eye.tolist(), axis, _INSIDE_REACH)
        if hit is not None and hit[1]:
            return None
    distance = float(np.linalg.norm(point - eye))
    if distance == 0.0:
        return None
    hit = trace(eye.tolist(), ((point - eye) / distance).tolist(), distance)
    if hit is None or hit[0] >= distance - 0.5 * GAMEPLAY_SIGHT_SLACK:
        return True
    if not hit[1] and hit[0] <= distance - GAMEPLAY_SIGHT_MARGIN:
        return False
    return None


def sight_pairs(points: Sequence[Mapping[str, Any]], trace: Trace, count: int = GAMEPLAY_QUERIES) -> list[dict[str, Any]]:
    """
    Grapple points (an AGENT_GAMEPLAY file's ``grapple_points``) and eyes to ask Unreal's traversal
    library about, each seen or hidden from its eye as ``trace`` (the district's) has it: up to
    ``count`` of each, at most one of each per point, in the points' order. A point's eyes stand
    ``GAMEPLAY_SIGHT_DISTANCE`` from it on a ring of directions (``GAMEPLAY_SIGHT_AZIMUTHS`` at each
    of ``GAMEPLAY_SIGHT_ELEVATIONS``), those nearest its normal tried first; an eye is taken only
    where it, and the eye moved ``GAMEPLAY_SIGHT_JITTER`` along each axis, all see the point or all
    have it hidden (``_sight``), so that rounding cannot change Unreal's answer.

    :return: Per pair its ``point`` (the grapple point's position), ``eye`` and ``seen``.
    """
    directions = [np.array((np.cos(up) * np.cos(around), np.cos(up) * np.sin(around), np.sin(up)))
                  for up in np.radians(GAMEPLAY_SIGHT_ELEVATIONS)
                  for around in np.linspace(0.0, 2.0 * np.pi, GAMEPLAY_SIGHT_AZIMUTHS, endpoint=False)]
    jitters = [np.zeros(3), *(GAMEPLAY_SIGHT_JITTER * np.asarray(axis) for axis in _AXES)]
    wanted = {True: count, False: count}
    pairs: list[dict[str, Any]] = []
    for item in points:
        if not any(wanted.values()):
            break
        position = [float(value) for value in cast(Sequence[float], item["position"])]
        point = np.asarray(position, dtype=np.float64)
        normal = np.asarray(item.get("normal") or (0.0, 0.0, 0.0), dtype=np.float64)
        taken: set[bool] = set()
        for direction in sorted(directions, key=lambda along: -float(along @ normal)):
            eye = point + GAMEPLAY_SIGHT_DISTANCE * direction
            seen = _sight(trace, eye, point)
            if seen is None or seen in taken or wanted[seen] == 0:
                continue
            if any(_sight(trace, eye + jitter, point) is not seen for jitter in jitters[1:]):
                continue
            taken.add(seen)
            wanted[seen] -= 1
            pairs.append({"point": position, "eye": eye.tolist(), "seen": seen})
            if all(kind in taken or wanted[kind] == 0 for kind in (True, False)):
                break
    return pairs


def judge_district(step: gap5.Step, made: Mapping[str, Any]) -> None:
    """The gameplay case's record (``_GAMEPLAY_MAIN``'s): the district holds markers of every kind
    (ledges, vaults, grapple points, climbable walls and a tag), the car its wheels, facing +X, and
    the district was exported with sight pairs of both kinds (a grapple point seen from an eye, one
    hidden), recorded as ``sight_pairs``."""
    for key in ("ledges", "vaults", "grapple_points", "climbable", "tags"):
        _ = step.need(int(made.get(key) or 0) > 0, f"{made.get(key)} {key}: the district needs at least one")
    _ = step.need(int(made.get("wheels") or 0) == len(GAMEPLAY_CAR[2]),
                  f"the car has {made.get('wheels')} wheels, not {len(GAMEPLAY_CAR[2])}")
    _ = step.need(_close(made.get("forward"), (1.0, 0.0, 0.0), 1e-9),
                  f"the car faces {made.get('forward')} in Unreal, not +X, along which Chaos drives")
    district = made.get("district")
    if not step.need(isinstance(district, Mapping), "the district was not exported: no grapple sight to judge"):
        return
    pairs = cast(list[Mapping[str, Any]], cast(Mapping[str, Any], district).get("pairs") or [])
    seen = sum(1 for pair in pairs if pair.get("seen") is True)
    hidden = sum(1 for pair in pairs if pair.get("seen") is False)
    step.found["sight_pairs"] = {"seen": seen, "hidden": hidden}
    _ = step.need(seen > 0, "no grapple point seen from any eye Blender tried: Unreal's sight is not judged")
    _ = step.need(hidden > 0, "no grapple point hidden from any eye Blender tried: Unreal's sight is not judged")


def _judge_sight(step: gap5.Step, sight: Mapping[str, Any], district: Mapping[str, Any]) -> None:
    """``check_gameplay_import``'s ``sight`` report: the district standing where Blender has it
    (its bounds, ``GAMEPLAY_DISTRICT_TOLERANCE``) and each sight pair answered as Blender sees it:
    the grapple point found from a seen pair's eye, nothing from a hidden one's."""
    pairs = cast(list[Mapping[str, Any]], district.get("pairs") or [])
    step.found["sight"] = len(pairs)
    want, got = cast(Mapping[str, Any], district.get("bounds") or {}), cast(Mapping[str, Any], sight.get("bounds") or {})
    _ = step.need(all(_close(got.get(end), want.get(end), GAMEPLAY_DISTRICT_TOLERANCE) for end in ("min", "max")),
                  f"the district stands within {got.get('min')}..{got.get('max')} in Unreal, not where Blender has "
                  f"it, {want.get('min')}..{want.get('max')} (within {GAMEPLAY_DISTRICT_TOLERANCE} cm)")
    answers = cast(list[object], sight.get("answers") or [])
    if not step.need(len(answers) == len(pairs), f"{len(answers)} answers to {len(pairs)} sight pairs"):
        return
    for index, (pair, answer) in enumerate(zip(pairs, answers, strict=True)):
        where = f"sight pair {index} (the grapple point at {pair.get('point')}, from {pair.get('eye')})"
        if pair.get("seen") is True:
            position = cast(Mapping[str, Any], answer).get("position") if isinstance(answer, Mapping) else None
            _ = step.need(_close(position, pair.get("point")), f"{where}: Blender sees it, Unreal found {answer}")
        else:
            _ = step.need(answer is None, f"{where}: Blender has it hidden, Unreal found {answer}")


def _close(found: object, wanted: object, tolerance: float = GAMEPLAY_TOLERANCE) -> bool:
    """Whether ``found`` and ``wanted`` are numbers, or lists of them, of one shape, within ``tolerance``."""
    try:
        a, b = np.asarray(found, dtype=np.float64), np.asarray(wanted, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return a.shape == b.shape and bool(np.all(np.abs(a - b) <= tolerance))


def _judge_answer(step: gap5.Step, index: int, query: Mapping[str, Any], answer: object,
                  markers: Mapping[str, Any]) -> None:
    """One query's answer: nothing where the file has nothing within reach, else a marker of the
    file's (its ends, and its object for a ledge or vault) at the file's nearest distance."""
    kind, nearest = str(query["kind"]), query.get("nearest")
    where = f"{kind} query {index} at {[round(float(value), 1) for value in query['location']]}"
    if nearest is None:
        _ = step.need(answer is None, f"{where}: Unreal found {answer}, the file has nothing within {query['reach']} cm")
        return
    if not step.need(isinstance(answer, Mapping), f"{where}: Unreal found nothing, the file's nearest is "
                                                  f"{float(nearest):.2f} cm away"):
        return
    found = cast(Mapping[str, Any], answer)
    key, ends, _reach = GAMEPLAY_KINDS[kind]
    got = [found.get(end) for end in ends]
    known = any(all(_close(value, marker.get(end)) for value, end in zip(got, ends, strict=True))
                and (kind == "grapple" or found.get("object") == marker.get("object"))
                for marker in cast(list[Mapping[str, Any]], markers.get(key) or []))
    away = _marker_distance(query["location"], cast(list[list[float]], got)) if known else None
    _ = step.need(away is not None and abs(away - float(nearest)) <= GAMEPLAY_TOLERANCE,
                  f"{where}: Unreal found {dict(found)}"
                  + (f", {away:.2f} cm away" if away is not None else ", no marker of the file's")
                  + f"; the file's nearest is {float(nearest):.2f} cm away")


def judge_gameplay(step: gap5.Step, reports: Sequence[Mapping[str, Any]], markers: Mapping[str, Any],
                   vehicle: Mapping[str, Any], queries: Sequence[Mapping[str, Any]],
                   district: Mapping[str, Any] | None = None) -> None:
    """``check_gameplay_import``'s reports on the gameplay file (``markers``) and the vehicle file
    (``vehicle``), both their JSON: each imported by the plugin's factory as its data asset, holding
    what the file says (the gameplay data's count of each list; the vehicle data's wheels, unit
    forward, mass and centre of mass); each of ``queries`` (``gameplay_queries``') answered as the file
    answers it (``GAMEPLAY_TOLERANCE``); the vehicle's movement component set up (``apply_to`` true)
    with a setup per wheel on its bone, in order, each a UAgentVehicleWheel, the file's mass (as a
    float) and its centre of mass override on at the file's (the pawn has no skeletal mesh, so as
    given); with the ``district`` (the case's record of it), its sight pairs answered in it as
    Blender sees them (``_judge_sight``). The counts, assets, number of queries, of sight pairs and
    setups recorded."""
    by_step = {str(report.get("step")): report for report in reports}
    failed = by_step.get("import")
    if failed is not None:
        _ = step.need(False, f"the check failed: {failed.get('error')}")
        return
    imported = by_step.get("imported")
    if not step.need(imported is not None, f"the check reported {sorted(by_step)}"):
        return
    assert imported is not None
    data = cast(Mapping[str, Any], imported.get("gameplay") or {})
    counts = {key: data.get(key) for key in ("ledges", "vaults", "grapple_points", "climbable", "tagged")}
    step.found.update({"gameplay_asset": data.get("path"), "counts": counts})
    gameplay_ok = step.need(data.get("class") == "AgentGameplayData",
                            f"{markers.get('filepath')} was imported as {data.get('class')!r} ({data.get('path')}), "
                            "not an AgentGameplayData")
    if gameplay_ok:
        for key, listed in (("ledges", "ledges"), ("vaults", "vaults"), ("grapple_points", "grapple_points"),
                            ("climbable", "climbable"), ("tagged", "tags")):
            want = len(cast(list[Any], markers.get(listed) or []))
            _ = step.need(counts[key] == want, f"the gameplay data's {key}: {counts[key]}, the file has {want}")
    car = cast(Mapping[str, Any], imported.get("vehicle") or {})
    step.found["vehicle_asset"] = car.get("path")
    vehicle_ok = step.need(car.get("class") == "AgentVehicleData",
                           f"{vehicle.get('filepath')} was imported as {car.get('class')!r} ({car.get('path')}), "
                           "not an AgentVehicleData")
    wheels = cast(list[Mapping[str, Any]], vehicle.get("wheels") or [])
    if vehicle_ok:
        held = cast(list[Mapping[str, Any]], car.get("wheels") or [])
        if step.need(len(held) == len(wheels), f"the vehicle data has {len(held)} wheels, the file {len(wheels)}"):
            for index, (got, want) in enumerate(zip(held, wheels, strict=True)):
                same = (got.get("slot") == want.get("slot") and got.get("bone") == want.get("bone")
                        and all(_close(got.get(key), want.get(key)) for key in ("position", "radius", "width")))
                _ = step.need(same, f"the vehicle data's wheel {index}: {dict(got)}, the file's {dict(want)}")
        ahead = np.asarray(vehicle.get("forward"), dtype=np.float64)
        ahead = ahead / max(float(np.linalg.norm(ahead)), 1e-12)
        _ = step.need(_close(car.get("forward"), ahead, 1e-9), f"the vehicle data's forward: {car.get('forward')}, "
                                                                f"the file's {vehicle.get('forward')} as a unit vector")
        _ = step.need(_close(car.get("mass"), vehicle.get("mass"), 1e-9),
                      f"the vehicle data's mass: {car.get('mass')}, the file's {vehicle.get('mass')}")
        _ = step.need(_close(car.get("center_of_mass"), vehicle.get("center_of_mass")),
                      f"the vehicle data's center_of_mass: {car.get('center_of_mass')}, the file's "
                      f"{vehicle.get('center_of_mass')}")
    missing = [name for name, made in (("queries", gameplay_ok), ("vehicle", vehicle_ok),
                                        ("sight", gameplay_ok and district is not None)) if made and name not in by_step]
    _ = step.need(not missing, f"the check reported {sorted(by_step)}: no {' or '.join(missing)}")
    answered = by_step.get("queries")
    if answered is not None:
        answers = cast(list[object], answered.get("answers") or [])
        step.found["queries"] = len(queries)
        if step.need(len(answers) == len(queries), f"{len(answers)} answers to {len(queries)} queries"):
            for index, (query, answer) in enumerate(zip(queries, answers, strict=True)):
                _judge_answer(step, index, query, answer, markers)
    sight = by_step.get("sight")
    if district is not None and sight is not None:
        _judge_sight(step, sight, district)
    setup = by_step.get("vehicle")
    if setup is not None:
        setups = cast(list[Mapping[str, Any]], setup.get("setups") or [])
        step.found["setups"] = setups
        _ = step.need(setup.get("applied") is True, "apply_to returned false (see the log)")
        bones, want_bones = [item.get("bone") for item in setups], [wheel.get("bone") for wheel in wheels]
        _ = step.need(bones == want_bones, f"the wheel setups are on {bones}, not the file's wheels' {want_bones}")
        classes = sorted({str(item.get("class")) for item in setups})
        _ = step.need(classes == ["AgentVehicleWheel"], f"the wheel setups' classes are {classes}, not AgentVehicleWheel")
        mass = float(vehicle.get("mass") or 0.0)
        _ = step.need(_close(setup.get("mass"), mass, 1e-6 * max(1.0, abs(mass))),
                      f"the vehicle's mass is {setup.get('mass')}, not the file's {mass}")
        _ = step.need(setup.get("override") is True, "the vehicle's centre of mass override is off")
        _ = step.need(_close(setup.get("center_of_mass"), vehicle.get("center_of_mass")),
                      f"the vehicle's center_of_mass override is {setup.get('center_of_mass')}, not the file's "
                      f"{vehicle.get('center_of_mass')}")


def gameplay_check(out: Path, project: Path) -> list[gap5.Step]:
    """The plugins' tests, then the district block's gameplay markers and a car exported in Blender,
    imported, queried and set up in Unreal (module notes)."""
    with gpu.lock("unreal"):
        gym._unload_critic()  # pyright: ignore[reportPrivateUsage]  (the gym's courtesy to the critic, the same worker)
        tests, project_file = plugin_tests(project)
    if project_file is None:
        return tests
    step = gap5.Step("export")
    folder = out / "gameplay"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    script = folder / "gameplay_case.py"
    _ = script.write_text(_GAMEPLAY_MAIN.replace("@MODULES@", repr(str(gap5.MODULES))).replace("@TOOLS@", repr(str(TOOLS)))
                          .replace("@CAR@", repr(GAMEPLAY_CAR)), encoding="utf-8")
    line = [str(gap5.BLENDER), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(script),
            "--", str(folder)]
    done = subprocess.run(line, capture_output=True, text=True, timeout=GAMEPLAY_BLENDER_TIMEOUT, check=False)
    log = folder / "gameplay_case.log"
    _ = log.write_text(done.stdout + done.stderr, encoding="utf-8")
    printed = [cast(dict[str, Any], json.loads(text[len("AGENT_GAMEPLAY "):])) for text in done.stdout.splitlines()
               if text.startswith("AGENT_GAMEPLAY ")]
    if not step.need(done.returncode == 0 and len(printed) == 1, f"the gameplay case failed (see {log})"):
        step.end()
        return [*tests, step]
    made = printed[0]
    step.found.update({key: made.get(key) for key in ("buildings", "ledges", "vaults", "grapple_points", "climbable",
                                                      "tags", "wheels", "forward", "mass", "gameplay", "vehicle")})
    district = cast(dict[str, Any] | None, made.get("district"))
    step.found["district"] = None if district is None else district.get("mesh")
    judge_district(step, made)
    step.end()
    markers = cast(dict[str, Any], json.loads(Path(str(made["gameplay"])).read_text(encoding="utf-8")))
    vehicle = cast(dict[str, Any], json.loads(Path(str(made["vehicle"])).read_text(encoding="utf-8")))
    queries = gameplay_queries(markers)
    asked = folder / "queries.json"
    _ = asked.write_text(json.dumps(queries, indent=1) + "\n", encoding="utf-8")
    seen = folder / "sight.json"
    _ = seen.write_text(json.dumps(district, indent=1) + "\n", encoding="utf-8")
    read = gap5.Step("gameplay")
    with gpu.lock("unreal"):
        gym._unload_critic()  # pyright: ignore[reportPrivateUsage]  (as above)
        run = ue.run_script(project_file, TOOLS / "unreal" / "check_gameplay_import.py",
                            args={"gameplay": str(made["gameplay"]), "vehicle": str(made["vehicle"]),
                                  "queries": str(asked), "sight": str(seen), "folder": GAMEPLAY_FOLDER})
    read.found.update({"log": str(run.log), "returncode": run.returncode})
    _ = read.need(run.returncode == 0, f"Unreal exited with {run.returncode} (log {run.log})")
    reports = cast(list[dict[str, Any]], ue.results(run.log.read_text(encoding="utf-8", errors="replace").splitlines()))
    judge_gameplay(read, reports, markers, vehicle, queries, district)
    read.end()
    return [*tests, step, read]


CHECKS: dict[str, Callable[[Path, Path], list[gap5.Step]]] = {"anim": anim_check, "cloth": cloth_check, "fx": fx_check,
                                                              "gameplay": gameplay_check, "gym": gym_check,
                                                              "lighting": lighting_check,
                                                              "pcg": pcg_check, "perf": perf_check,
                                                              "polish": polish_check, "roundtrip": roundtrip_check,
                                                              "world": world_check}


def _write_results(out: Path, results: Mapping[str, Any], *, finished: bool) -> None:
    """``results_ue.json``: the checks done so far; ``ok`` only once the run has ``finished``."""
    ok = finished and all(step["ok"] for check in results.values() for step in check.values())
    _ = (out / "results_ue.json").write_text(json.dumps({"ok": ok, "finished": finished, "checks": results}, indent=1)
                                             + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    _ = parser.add_argument("--only", choices=sorted(CHECKS), action="append", help="checks to run (default all)")
    _ = parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    _ = parser.add_argument("--project", type=Path, default=gap5.DEFAULT_PROJECT)
    options = parser.parse_args(argv)
    out = cast(Path, options.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    _write_results(out, {}, finished=False)  # never the last run's results for this one's
    if not ue.zen_listening():
        print(f"the engine's own Zen server is not running on port {ue.ZEN_PORT}: start it first", file=sys.stderr)
        return 2
    results: dict[str, Any] = {}
    for name in cast(list[str] | None, options.only) or sorted(CHECKS):
        try:
            steps = CHECKS[name](out, cast(Path, options.project))
        except Exception as ex:  # noqa: BLE001 - recorded as the check's failure; the others still run
            steps = [gap5.crashed(ex)]
        results[name] = {step.name: step.record() for step in steps}
        _write_results(out, results, finished=False)
    ok = all(step["ok"] for check in results.values() for step in check.values())
    _write_results(out, results, finished=True)
    for name, check in results.items():
        for step_name, step in check.items():
            state = "skip" if step["skipped"] else ("ok" if step["ok"] else "FAIL")
            print(f"{name}.{step_name}: {state} ({step['seconds']} s) {'; '.join(step['problems'])}{step['skipped']}")
    print(f"results: {out / 'results_ue.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
