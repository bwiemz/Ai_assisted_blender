# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The Unreal side of the effects (``fx.build``), run in Unreal Editor 5.9 with a renderer by
``ue.run_script``: make ``NS_<name>`` as ``fx.plan`` planned it, then shoot it at each of the
plan's times, lit under a lighting preset (a VAT's also as a mask: its instance's ``Mask`` at 1);
write what it made, read back.

Arguments (``AGENT_UE_ARG_<NAME>``): ``spec`` (``fx.plan``'s plan, a JSON file); ``out`` (the JSON
this writes: ``format`` ``AGENT_FX_UE``, ``kind``, ``system`` (the system's object path; empty
when it was not made), ``compiled``, ``edit`` (``UAgentFxLibrary.EditFxSystem``'s result),
``readback`` (``ReadFxSystem``'s), ``mesh`` (a VAT's static mesh), ``material`` (the instance:
``path``, ``parent``, ``scalars``, ``vectors`` and ``textures``, read back; None for a trail),
``shots`` (per time ``time``, ``lit`` and ``mask``, PNG paths) and ``error``); ``shots`` (the folder
for the PNGs); ``size`` (pixels a side); ``lighting`` (the preset, JSON, as
``gym.lighting_preset`` gives it); ``wait`` (seconds before the first shot, for shaders to
compile).

The masters (``build_toon_master.py``) are built first when the plan's master is missing. A VAT's
export is imported with its own script; its mesh (the plan's ``mesh``, by name) is rebuilt with
full-precision UVs (its index channel addresses texels: half floats cannot past about a thousand
of them). Textures are imported as the plan says: a VAT's EXRs unfiltered, uncompressed float (half
float, said in the log, where Unreal has no full float), no mips, never streamed; a flipbook's
sheet sRGB with no mips. ``NS_<name>`` is made afresh each run, on editor ticks
after the script returns: the last one is deleted first, before any Niagara editing in the run,
then the plan's edits make the system from nothing (``@MESH@`` and ``@MATERIAL@`` stand for the
mesh's and the instance's object paths), and it is saved once it compiles with no error; a failed
build is not saved, so it leaves no ``NS_<name>``. Unreal decides the order: an asset deleted within
the script's own call, or just after it loads, keeps its file and its registry entry, so its name
stays taken (``Afresh``); and whatever ending a run raises, the record is written and the editor
let quit; and a saved system edited again in place compiles, but its component
stays inactive and draws nothing.

The level's directional lights are replaced by the preset's sun, and an unbound post-process
volume holds its settings, as the gym stages. For each shot a fresh component of the system is
placed at the origin, advanced to the shot's time in steps of the plan's ``seek`` seconds and
paused there (``Poser``). The system is posed once before the wait, so Niagara precaches its pipeline states
(PSOs) while the shaders compile: until they compile, a component of it gets no scene proxy and
draws nothing (a flipbook's first shot, posed only after the wait, once drew nothing). Seeking one
component to each time (its age update mode ``DESIRED_AGE``) did not put
its particles at the age asked: a VAT showed frames later than its times, drifting from shot to
shot. Resetting one component between shots left the last shot's particle drawn beside the new.
The camera is orthographic, on the view's direction at twice the radius from the centre, seeing
``ORTHO_SCALE`` radii to each side.
"""

# pyright: basic

import contextlib
import json
import os
import time
from pathlib import Path

import unreal

HERE = Path(__file__).resolve().parent
#: Seconds from loading the last ``NS_<name>`` to deleting it (deleted within the script's own call
#: or just after it loads, its file and registry entry stay; with no last one, nothing waits), from
#: deleting it to looking again, and the most in all.
FREE_DELAY = 5.0
FREE_RETRY = 1.0
FREE_TIMEOUT = 60.0
#: Radii the camera sees to each side of the centre (``agent.snapshot``'s framing).
ORTHO_SCALE = 1.05
#: The most seconds a screenshot may take to be written.
SHOT_TIMEOUT = 120.0
#: Seconds after the mask goes on before its first shot.
MASK_WAIT = 3.0
#: Seconds the viewport shows a time before its shot (temporal anti-aliasing settles).
SETTLE = 1.0
#: Seconds a written file must keep its size before it counts as done.
STEADY = 0.5


def report(**values):
    """One ``AGENT_UE {json}`` line for ``ue.results``."""
    unreal.log("AGENT_UE " + json.dumps(values, sort_keys=True, default=str))


def argument(name, default=None):
    """The run's argument ``name`` (``AGENT_UE_ARG_<NAME>``, as ``ue.run_script`` passes it), or ``default``."""
    return os.environ.get("AGENT_UE_ARG_" + name.upper(), default)


def needed(name):
    """The run's argument ``name``; RuntimeError when it is missing or empty."""
    value = argument(name)
    if not value:
        raise RuntimeError(f"pass {name} as AGENT_UE_ARG_{name.upper()}")
    return value


# run_file is gym_ue.py's (roundtrip_ue.py's): those files run when loaded.
def run_file(path):
    """Run a Python file as the editor's console would; its globals."""
    namespace = {"__file__": str(path), "__name__": "__agent_import__"}
    exec(compile(Path(path).read_text(encoding="utf-8"), str(path), "exec"), namespace)  # noqa: S102 (the export's own script, or build_toon_master.py)
    return namespace


def find_mesh(destination, name):
    """The static mesh ``<destination>/<name>`` the import made (the plan's ``mesh``: named after
    the export's FBX file), not just the folder's first."""
    path = f"{destination}/{name}"
    asset = unreal.load_asset(path) if unreal.EditorAssetLibrary.does_asset_exist(path) else None
    if not isinstance(asset, unreal.StaticMesh):
        held = [found.rsplit("/", 1)[-1].split(".")[0]
                for found in unreal.EditorAssetLibrary.list_assets(destination, recursive=False)]
        raise RuntimeError(f"no StaticMesh {name} in {destination} (it holds {', '.join(held) or 'nothing'})")  # noqa: TRY004 (Unreal's state, not an argument)
    return asset


def write(out, record):
    """``record`` written to the JSON file ``out``."""
    Path(out).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


def _vector(values):
    """The first three of ``values`` as a ``Vector``."""
    return unreal.Vector(float(values[0]), float(values[1]), float(values[2]))


def save(*assets):
    """Each of ``assets`` saved, dirty or not; RuntimeError for one Unreal does not save."""
    for item in assets:
        if not unreal.EditorAssetLibrary.save_loaded_asset(item, False):
            raise RuntimeError(f"Unreal did not save {item.get_path_name()}")


def remove(path):
    """The asset at ``path`` deleted, if there is one."""
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        if not unreal.EditorAssetLibrary.delete_asset(path):
            raise RuntimeError(f"Unreal did not delete {path}")
        unreal.SystemLibrary.collect_garbage()


def full_precision_uvs(mesh):
    """``mesh`` rebuilt with full-precision UVs at every LOD (a VAT's index UVs address texels)."""
    subsystem = unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem)
    for level in range(subsystem.get_lod_count(mesh)):
        settings = subsystem.get_lod_build_settings(mesh, level)
        if not settings.get_editor_property("use_full_precision_u_vs"):
            settings.set_editor_property("use_full_precision_u_vs", True)
            subsystem.set_lod_build_settings(mesh, level, settings)
    save(mesh)


def hdr_compression():
    """A VAT texture's compression: full float (``TC_HDR_F32``) where this Unreal has it, else half
    float (``TC_HDR``), said in the log (a half float holds the offsets more coarsely)."""
    settings = unreal.TextureCompressionSettings
    if hasattr(settings, "TC_HDR_F32"):
        return settings.TC_HDR_F32
    unreal.log_warning("fx: this Unreal has no TC_HDR_F32, so the VAT's textures are half float (TC_HDR): its "
                       "offsets are held more coarsely")
    return settings.TC_HDR


def texture(spec, folder):
    """``spec``'s file imported as ``<folder>/<asset>``: a VAT's float texture read texel by texel, or
    a flipbook's sRGB sheet; no mips either way."""
    task = unreal.AssetImportTask()
    task.set_editor_property("filename", spec["file"])
    task.set_editor_property("destination_path", folder)
    task.set_editor_property("destination_name", spec["asset"])
    task.set_editor_property("automated", True)
    task.set_editor_property("replace_existing", True)
    task.set_editor_property("save", False)
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    path = f"{folder}/{spec['asset']}"
    made = unreal.load_asset(path) if unreal.EditorAssetLibrary.does_asset_exist(path) else None
    if not isinstance(made, unreal.Texture2D):
        raise RuntimeError(f"Unreal did not import {spec['file']} as a texture at {path}")  # noqa: TRY004 (Unreal failed, not the caller)
    made.set_editor_property("mip_gen_settings", unreal.TextureMipGenSettings.TMGS_NO_MIPMAPS)
    if spec["vat"]:
        made.set_editor_property("compression_settings", hdr_compression())
        made.set_editor_property("srgb", False)
        made.set_editor_property("filter", unreal.TextureFilter.TF_NEAREST)
        made.set_editor_property("never_stream", True)
    else:
        made.set_editor_property("srgb", True)
    save(made)
    return made


def instance(spec, folder):
    """The material instance ``spec`` plans, in ``folder``, and its parameters read back."""
    library = unreal.MaterialEditingLibrary
    path = f"{folder}/{spec['name']}"
    made = unreal.load_asset(path) if unreal.EditorAssetLibrary.does_asset_exist(path) else None
    if made is not None and not isinstance(made, unreal.MaterialInstanceConstant):
        raise RuntimeError(f"{path} is a {made.get_class().get_name()}, not a material instance")
    if made is None:
        made = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
            spec["name"], folder, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    if made is None:
        raise RuntimeError(f"Unreal made no material instance at {path}")
    library.set_material_instance_parent(made, unreal.load_asset(spec["parent"]))
    textures = {key: texture(entry, folder) for key, entry in spec["textures"].items()}
    for key, value in spec["scalars"].items():
        library.set_material_instance_scalar_parameter_value(made, key, float(value))
    for key, value in spec["vectors"].items():
        library.set_material_instance_vector_parameter_value(made, key, unreal.LinearColor(*[float(v) for v in value]))
    for key, value in textures.items():
        library.set_material_instance_texture_parameter_value(made, key, value)
    library.update_material_instance(made)
    save(made)

    def colour(key):
        """The value of ``made``'s vector parameter ``key``, as [r, g, b, a]."""
        found = library.get_material_instance_vector_parameter_value(made, key)
        return [found.r, found.g, found.b, found.a]

    parent = made.get_editor_property("parent")
    read = {"path": made.get_path_name(), "parent": parent.get_path_name() if parent is not None else None,
            "scalars": {key: library.get_material_instance_scalar_parameter_value(made, key) for key in spec["scalars"]},
            "vectors": {key: colour(key) for key in spec["vectors"]},
            "textures": {key: (found.get_path_name() if (found := library.get_material_instance_texture_parameter_value(
                made, key)) is not None else None) for key in spec["textures"]}}
    return made, read


def _resolved(value, tokens):
    """``value`` with each string that is a key of ``tokens`` replaced by its value, in lists and dicts too."""
    if isinstance(value, str):
        return tokens.get(value, value)
    if isinstance(value, list):
        return [_resolved(item, tokens) for item in value]
    if isinstance(value, dict):
        return {key: _resolved(item, tokens) for key, item in value.items()}
    return value


def edit(system, edits, tokens):
    """The plan's edits applied to ``system`` (``EditFxSystem``'s result), ``@MESH@`` and ``@MATERIAL@``
    replaced by ``tokens``; refused, with nothing applied, if either is wanted and missing."""
    wanted = _resolved(edits, tokens)
    left = [token for token in ("@MESH@", "@MATERIAL@") if token in json.dumps(wanted)]
    if left:
        return {"ok": False, "errors": [f"nothing for {', '.join(left)} in Unreal"], "done": 0, "renderers": []}
    return json.loads(unreal.AgentFxLibrary.edit_fx_system(system, json.dumps(wanted)))


def compile_errors(readback):
    """A failed compile's messages, first few."""
    found = []
    for script in readback.get("compile", {}).get("scripts", []):
        if script.get("error"):
            found.append(f"{script.get('emitter')}/{script.get('script')}: {script['error']}")
        found += [f"{script.get('emitter')}/{script.get('script')}: {event.get('message')}"
                  for event in script.get("events", []) if str(event.get("severity", "")).lower() == "error"]
    return found[:5]


def gone(path):
    """Whether Unreal has let go of the asset at ``path``: not in the registry, not loaded."""
    name = path.rsplit("/", 1)[1]
    return not unreal.EditorAssetLibrary.does_asset_exist(path) and unreal.find_object(None, f"{path}.{name}") is None


def make_system(spec, folder, tokens):
    """The planned system made from nothing as ``NS_<name>`` and saved once it compiles with no
    error: the record's ``system``, ``compiled``, ``edit``, ``readback`` and ``error``, and the
    system (None on an error: never saved, so no ``NS_<name>`` is left)."""
    tools = unreal.AssetToolsHelpers.get_asset_tools()
    path = f"{folder}/{spec['system']}"
    system = tools.create_asset(spec["system"], folder, unreal.NiagaraSystem, unreal.NiagaraSystemFactoryNew())
    if system is None:
        raise RuntimeError(f"Unreal made no Niagara system at {path}")
    edited = edit(system, spec["edits"], tokens)
    compiled = bool(edited["ok"]) and bool(unreal.AgentFxLibrary.compile_fx_system(system))
    readback = json.loads(unreal.AgentFxLibrary.read_fx_system(system))
    error = ""
    if not edited["ok"]:
        error = "the edits failed: " + "; ".join(edited["errors"][:3])
    elif not compiled or readback.get("compile", {}).get("errors"):
        error = "the system did not compile: " + ("; ".join(compile_errors(readback)) or "no message")
    if error:
        return {"system": "", "compiled": compiled, "edit": edited, "readback": readback, "error": error}, None
    save(system)
    return {"system": system.get_path_name(), "compiled": compiled, "edit": edited,
            "readback": json.loads(unreal.AgentFxLibrary.read_fx_system(system)), "error": ""}, system


class Afresh:
    """``NS_<name>`` made afresh on editor ticks. The last one is loaded when the script runs and
    deleted ``FREE_DELAY`` seconds later, once the script has returned (an asset deleted within the
    script's own call, or just after it loads, keeps its file and registry entry, so its name stays
    taken), or with no last one at once; if Unreal still holds its name, garbage is collected, and
    if it still does, the system is loaded and deleted again so, until ``FREE_TIMEOUT``. Then
    ``make_system``, and if it built, ``then(system)``, its result kept. The record gets what
    ``make_system`` reports, or the error, written and the editor let quit when there is nothing to
    shoot."""

    def __init__(self, spec, folder, tokens, then, record, out):
        self.spec, self.folder, self.tokens, self.then, self.record, self.out = spec, folder, tokens, then, record, out
        self.target = f"{folder}/{spec['system']}"
        self.last = self.load() if unreal.EditorAssetLibrary.does_asset_exist(self.target) else None
        now = time.monotonic()
        self.next_at = now + FREE_DELAY if self.last is not None else now
        self.until, self.result = now + FREE_TIMEOUT, None
        unreal.EditorPythonScripting.set_keep_python_script_alive(True)
        self.handle = unreal.register_slate_post_tick_callback(self.tick)

    def load(self):
        """The last ``NS_<name>``, loaded (it must be a Niagara system)."""
        last = unreal.load_asset(self.target)
        if not isinstance(last, unreal.NiagaraSystem):
            # The project's state, not an argument's type: the run fails as any Unreal step does.
            raise RuntimeError(f"{self.target} is a {type(last).__name__}, not a Niagara system")  # noqa: TRY004
        return last

    def tick(self, _delta):
        """Each editor tick until ended or handed on: ``step``; if it raises, ``end`` with the error."""
        if self.handle is None:  # ended or handed on: a tick Unreal has not let go of yet
            return
        try:
            self.step()
        except Exception as ex:  # noqa: BLE001 (a tick that raises must still write the record and quit)
            self.end(f"{type(ex).__name__}: {ex}")

    def end(self, error):
        """The record written (with ``error``, if any), the tick unregistered and the editor let
        quit, each whatever the one before raised."""
        handle, self.handle = self.handle, None
        with contextlib.ExitStack() as last:
            last.callback(unreal.EditorPythonScripting.set_keep_python_script_alive, False)
            if handle is not None:
                last.callback(unreal.unregister_slate_post_tick_callback, handle)
            if error:
                self.record.update(system="", error=error)
            finish(self.out, self.record)

    def step(self):
        """The next move, once ``next_at`` is reached (class notes): while Unreal holds the name, the last
        system deleted, or garbage collected and the system loaded again to be deleted ``FREE_DELAY``
        on (RuntimeError past ``FREE_TIMEOUT``); once it is gone, ``make_system``, then ``end`` if it
        did not build, else the tick unregistered and ``then(system)``'s result kept."""
        now = time.monotonic()
        if now < self.next_at:
            return
        if self.last is None and not gone(self.target):
            # Deleted, still held: Unreal may let go of it only at the next collection.
            unreal.SystemLibrary.collect_garbage()
        if not gone(self.target):
            if now > self.until:
                raise RuntimeError(f"Unreal still held {self.target} {FREE_TIMEOUT:.0f} s after deleting it")
            if self.last is None:
                self.last, self.next_at = self.load(), now + FREE_DELAY
                return
            self.last = None
            remove(self.target)
            self.next_at = now + FREE_RETRY
            return
        built, system = make_system(self.spec, self.folder, self.tokens)
        self.record.update(built)
        if system is None:
            self.end("")
            return
        handle, self.handle = self.handle, None
        unreal.unregister_slate_post_tick_callback(handle)
        self.result = self.then(system)


def stage(preset):
    """The preset's sun in place of the level's directional lights, and its post-process settings."""
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    for actor in actors.get_all_level_actors():
        if isinstance(actor, unreal.DirectionalLight):
            actors.destroy_actor(actor)
    sun_to = _vector(preset["sun"])
    sun = actors.spawn_actor_from_class(unreal.DirectionalLight, unreal.Vector(0.0, 0.0, 0.0),
                                        unreal.MathLibrary.make_rot_from_x(-sun_to))
    light = sun.get_component_by_class(unreal.DirectionalLightComponent)
    light.set_mobility(unreal.ComponentMobility.MOVABLE)
    light.set_intensity(float(preset["intensity"]))
    volume = actors.spawn_actor_from_class(unreal.PostProcessVolume, unreal.Vector(0.0, 0.0, 0.0))
    volume.set_editor_property("unbound", True)
    settings = volume.get_editor_property("settings")
    for key, value in preset["post"].items():
        if key == "auto_exposure_method":
            value = getattr(unreal.AutoExposureMethod, value)
        settings.set_editor_property("override_" + key, True)
        settings.set_editor_property(key, value)
    volume.set_editor_property("settings", settings)


class Poser:
    """Puts ``system`` at the origin at an age: each call a fresh actor (the last one removed),
    activated, advanced to the age in steps of ``seek`` seconds (the plan's) and paused there, so
    it draws that age until the next call."""

    def __init__(self, system, seek):
        self.system, self.seek, self.shown = system, seek, None
        self.actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)

    def __call__(self, age):
        if self.shown is not None:
            self.actors.destroy_actor(self.shown)
            self.shown = None
        self.shown = self.actors.spawn_actor_from_object(self.system, unreal.Vector(0.0, 0.0, 0.0))
        component = self.shown.get_component_by_class(unreal.NiagaraComponent)
        if component is None:
            raise RuntimeError(f"no Niagara component on the actor of {self.system.get_path_name()}")
        component.set_age_update_mode(unreal.NiagaraAgeUpdateMode.TICK_DELTA_TIME)
        component.activate(True)
        component.advance_simulation_by_time(float(age), self.seek)
        component.set_paused(True)


def camera(view, centre, radius):
    """An orthographic camera on ``view``'s direction at twice ``radius`` from ``centre``, framing the sphere."""
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    toward = _vector(view["direction"]).normal()
    place = centre + toward * (2.0 * radius)
    shot = actors.spawn_actor_from_class(unreal.CameraActor, place,
                                         unreal.MathLibrary.make_rot_from_xz(-toward, _vector(view["up"])))
    lens = shot.get_component_by_class(unreal.CameraComponent)
    lens.set_editor_property("projection_mode", unreal.CameraProjectionMode.ORTHOGRAPHIC)
    lens.set_editor_property("ortho_width", 2.0 * ORTHO_SCALE * radius)
    lens.set_editor_property("auto_calculate_ortho_planes", False)
    lens.set_editor_property("ortho_near_clip_plane", 0.0)
    lens.set_editor_property("ortho_far_clip_plane", 4.0 * radius)
    lens.set_editor_property("constrain_aspect_ratio", False)
    return shot


class Shots:
    """Each time lit, then (a VAT) each masked, a screenshot at a time on editor ticks; then the
    record written."""

    def __init__(self, pose, lens, times, masked, record, folder, size, wait, out):
        self.pose, self.lens, self.times, self.masked = pose, lens, list(times), masked
        self.record, self.folder, self.size, self.out = record, Path(folder), size, out
        kinds = ("lit", "mask") if masked is not None else ("lit",)
        self.queue = [(kind, index) for kind in kinds for index in range(len(self.times))]
        self.masking, self.pending, self.files = False, None, {}
        self.ready_at = time.monotonic() + wait
        if self.times:
            # Niagara precaches the system's PSOs as a component of it first appears: during the wait.
            self.pose(self.times[0])
        # The -ExecutePythonScript runner quits the editor on the tick after the script returns,
        # unless it is kept alive; done() lets it quit.
        unreal.EditorPythonScripting.set_keep_python_script_alive(True)
        self.handle = unreal.register_slate_post_tick_callback(self.tick)

    def tick(self, _delta):
        """Each editor tick until done: ``step``; if it raises, ``done`` with the error."""
        if self.handle is None:  # done: a tick Unreal has not let go of yet
            return
        try:
            self.step()
        except Exception as ex:  # noqa: BLE001 (a tick that raises must still write the record and quit)
            self.done(f"{type(ex).__name__}: {ex}")

    def step(self):
        """The next thing due: the pending shot checked; once ready, the queue's next shot posed and
        taken (the mask put on, and ``MASK_WAIT`` waited, before the first masked one); with none left,
        ``done``."""
        now = time.monotonic()
        if self.pending is not None:
            self.check(now)
            return
        if now < self.ready_at:
            return
        if not self.queue:
            self.done("")
            return
        kind, index = self.queue[0]
        if kind == "mask" and not self.masking:
            self.mask(1.0)
            self.masking, self.ready_at = True, now + MASK_WAIT
            return
        self.queue.pop(0)
        self.pose(self.times[index])
        file = self.folder / f"{kind}_{index:02d}.png"
        file.unlink(missing_ok=True)
        unreal.AutomationLibrary.take_high_res_screenshot(self.size, self.size, str(file), self.lens, delay=SETTLE)
        self.pending = {"kind": kind, "index": index, "file": file, "since": now, "size": -1, "steady": None}

    def mask(self, value):
        """The VAT's instance unlit white (1) or lit (0), in memory only: the saved asset stays lit."""
        library = unreal.MaterialEditingLibrary
        library.set_material_instance_scalar_parameter_value(self.masked, "Mask", value)
        library.update_material_instance(self.masked)

    def check(self, now):
        """Done with the pending shot once its file keeps its size for ``STEADY`` seconds."""
        shot = self.pending
        size = shot["file"].stat().st_size if shot["file"].exists() else 0
        if size > 0 and size == shot["size"]:
            if shot["steady"] is not None and now - shot["steady"] >= STEADY:
                self.files[(shot["kind"], shot["index"])] = str(shot["file"])
                self.pending = None
            elif shot["steady"] is None:
                shot["steady"] = now
            return
        shot["size"], shot["steady"] = size, None
        if now - shot["since"] > SHOT_TIMEOUT:
            raise RuntimeError(f"no offscreen device: {shot['file'].name} was not written in {SHOT_TIMEOUT:.0f} s")

    def done(self, error):
        """The mask taken off, the record written (its shots; none on an ``error``), the tick
        unregistered and the editor let quit, each whatever the one before raised."""
        handle, self.handle = self.handle, None
        with contextlib.ExitStack() as last:
            last.callback(unreal.EditorPythonScripting.set_keep_python_script_alive, False)
            if handle is not None:
                last.callback(unreal.unregister_slate_post_tick_callback, handle)
            shots = [] if error else [{"time": at, "lit": self.files.get(("lit", index)),
                                       "mask": self.files.get(("mask", index))} for index, at in enumerate(self.times)]
            last.callback(finish, self.out, {**self.record, "shots": shots, "error": error})
            if self.masking:
                self.masking = False
                self.mask(0.0)


def finish(out, record):
    """``record`` written to ``out`` (format ``AGENT_FX_UE``) and the ``fx`` step reported."""
    write(out, {"format": "AGENT_FX_UE", "version": 1, **record})
    report(step="fx", ok=not record["error"], error=record["error"], system=record.get("system"),
           shots=len(record.get("shots", [])))


def main(out):
    """The plan's assets made (the masters built first when its master is missing; a VAT's export
    imported, its mesh given full-precision UVs; the material instance), then ``NS_<name>`` made
    afresh and shot on editor ticks: the ``Afresh``."""
    spec = json.loads(Path(needed("spec")).read_text(encoding="utf-8"))
    preset = json.loads(needed("lighting"))
    assets = unreal.EditorAssetLibrary
    material_spec = spec.get("material")
    if material_spec and not assets.does_asset_exist(material_spec["parent"]):
        unreal.log(f"fx: building the masters: there is no {material_spec['parent']}")
        _ = run_file(HERE / "build_toon_master.py")
    record = {"kind": spec["kind"], "system": "", "compiled": False, "edit": None, "readback": None, "mesh": None,
              "material": None, "shots": [], "error": ""}
    tokens = {}
    if spec["kind"] == "VAT":
        namespace = run_file(spec["import"]["script"])
        folder = namespace["DESTINATION"]
        mesh = find_mesh(folder, spec["mesh"])
        full_precision_uvs(mesh)
        record["mesh"] = tokens["@MESH@"] = mesh.get_path_name()
    else:
        folder = spec["folder"]
        assets.make_directory(folder)
    made = None
    if material_spec:
        made, record["material"] = instance(material_spec, folder)
        tokens["@MATERIAL@"] = made.get_path_name()

    def shoot(system):
        """The preset staged, and a ``Poser`` of ``system`` and the camera made: the ``Shots`` taking it."""
        stage(preset)
        pose = Poser(system, float(spec["seek"]))
        framing = spec["framing"]
        lens = camera(spec["view"], _vector(framing["centre"]), float(framing["radius"]))
        return Shots(pose, lens, spec["times"], made if spec["kind"] == "VAT" else None, record,
                     needed("shots"), int(argument("size", "512")), float(argument("wait", "90")), out)

    return Afresh(spec, folder, tokens, shoot, record, out)


_out = argument("out")
try:
    if not _out:
        raise RuntimeError("no out: pass the record's JSON file as AGENT_UE_ARG_OUT")
    _shots = main(_out)
except Exception as ex:  # written and reported; raised again, the runner quits with exit code 1
    unreal.log_error(f"fx_ue failed: {type(ex).__name__}: {ex}")
    if _out:
        write(_out, {"format": "AGENT_FX_UE", "version": 1, "system": "", "shots": [],
                     "error": f"{type(ex).__name__}: {ex}"})
    report(step="fx", ok=False, error=f"{type(ex).__name__}: {ex}")
    raise
