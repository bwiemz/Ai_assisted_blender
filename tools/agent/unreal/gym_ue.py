# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The Unreal side of the lookdev gym (``gym.run``), run in Unreal Editor 5.9 with a renderer by
``ue.run_script``: import an export with its own script, then shoot it from each view with an
orthographic camera, lit under a lighting preset, then with every material slot and overlay set
to ``M_AgentMask`` (unlit white) on black; write where the shots are.

Arguments (``AGENT_UE_ARG_<NAME>``): ``script`` and ``manifest`` (the export's); ``out`` (the JSON
this writes: ``format`` ``AGENT_GYM_UE``, ``shots`` (per shot ``view``, ``time`` (None but for a
strip), ``lit`` and ``mask``, PNG paths) and ``error``); ``shots`` (the folder for the PNGs);
``views`` (JSON: per view ``view``, ``direction`` toward the camera and ``up``, in Unreal's axes);
``centre`` (JSON) and ``radius`` (centimetres: the sphere to frame); ``size`` (pixels a side);
``lighting`` (the preset, JSON, as ``gym.lighting_preset`` gives it); ``wait`` (seconds before the
first shot, for the import's shaders to compile). Each camera sits on its direction at twice the
radius from the centre and sees ``ORTHO_SCALE`` radii to each side, as ``agent.snapshot`` frames a
view.

For a contact strip (``gym.strip``), also ``animation`` (the manifest's action) and ``times``
(JSON, seconds): the one view is shot at each time of the action's sequence, played on the
skeletal mesh actor in single-node mode, not playing, at that position.

The masters (``build_toon_master.py``) are built first when ``M_AgentMask`` is missing or, for a
toon export, ``M_AgentToon`` is missing or declares no parameter of the export's toon contract
(a master built before the parameter existed: the instance's value would do nothing).

The level's directional lights are replaced by the preset's sun; an unbound post-process volume
holds the preset's settings. The meshes show their first LOD whatever their size on screen, as
Blender draws the export's full-detail objects.
"""

# pyright: basic

import json
import os
import time
from pathlib import Path

import unreal

HERE = Path(__file__).resolve().parent
TOON_MATERIAL = "/Game/BlenderAgent/M_AgentToon"
MASK_MATERIAL = "/Game/BlenderAgent/M_AgentMask"
#: Radii the camera sees to each side of the centre (``agent.snapshot``'s framing).
ORTHO_SCALE = 1.05
#: The most seconds a screenshot may take to be written.
SHOT_TIMEOUT = 120.0
#: Seconds after the mask goes on before its first shot, for its shader to compile.
MASK_WAIT = 20.0
#: Seconds the viewport shows a camera before its shot (temporal anti-aliasing settles).
SETTLE = 1.0
#: Seconds a written file must keep its size before it counts as done.
STEADY = 0.5


def report(**values):
    """One ``AGENT_UE {json}`` line for ``ue.results``."""
    unreal.log("AGENT_UE " + json.dumps(values, sort_keys=True))


def argument(name, default=None):
    return os.environ.get("AGENT_UE_ARG_" + name.upper(), default)


def needed(name):
    value = argument(name)
    if not value:
        raise RuntimeError(f"pass {name} as AGENT_UE_ARG_{name.upper()}")
    return value


#: The toon contract's parameter groups and the kinds the material library lists them by.
_KINDS = {"scalars": "scalar", "vectors": "vector", "textures": "texture", "flags": "static_switch"}


def master_lacks(manifest_path, manifest):
    """The parameters of the export's toon contract ``M_AgentToon`` does not declare (all of them
    when there is no M_AgentToon); none for an export without a toon contract."""
    if not manifest.get("toon"):
        return []
    contract = json.loads((Path(manifest_path).parent / manifest["toon"]).read_text(encoding="utf-8"))
    material = unreal.load_asset(TOON_MATERIAL) if unreal.EditorAssetLibrary.does_asset_exist(TOON_MATERIAL) else None
    names = {}
    if material is not None:
        names = {kind: {str(n) for n in getattr(unreal.MaterialEditingLibrary, f"get_{kind}_parameter_names")(material)}
                 for kind in _KINDS.values()}
    return sorted(key for group, kind in _KINDS.items() for key in contract.get(group, {}) if key not in names.get(kind, ()))


# run_file, find_mesh and named_after are roundtrip_ue.py's: that file runs its round-trip when loaded.
def run_file(path):
    """Run a Python file as the editor's console would; its globals."""
    namespace = {"__file__": str(path), "__name__": "__agent_import__"}
    exec(compile(Path(path).read_text(encoding="utf-8"), str(path), "exec"), namespace)  # noqa: S102 (the export's own script, or build_toon_master.py)
    return namespace


def find_mesh(destination, kind):
    cls = unreal.StaticMesh if kind == "static" else unreal.SkeletalMesh
    for path in unreal.EditorAssetLibrary.list_assets(destination, recursive=False):
        asset = unreal.load_asset(path)
        if isinstance(asset, cls):
            return asset
    raise RuntimeError(f"no {cls.__name__} in {destination}")


def write(out, record):
    Path(out).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


def _vector(values):
    return unreal.Vector(float(values[0]), float(values[1]), float(values[2]))


def stage(mesh, preset):
    """The mesh at the origin at its first LOD, the preset's sun, and its post-process settings."""
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    for actor in actors.get_all_level_actors():
        if isinstance(actor, unreal.DirectionalLight):
            actors.destroy_actor(actor)
    shown = actors.spawn_actor_from_object(mesh, unreal.Vector(0.0, 0.0, 0.0))
    for component in shown.get_components_by_class(unreal.MeshComponent):
        if isinstance(component, unreal.SkinnedMeshComponent):
            component.set_forced_lod(1)  # 1 is LOD 0; 0 lets the screen size choose
        elif isinstance(component, unreal.StaticMeshComponent):
            component.set_forced_lod_model(1)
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
    return shown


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


def named_after(paths, stem, others):
    """The ``paths`` named after a file's stem: the one of that very name first, then those Unreal
    named with a take's name added (``<stem>_<take>``) that no longer stem among ``others`` names
    (A_Walk_Fast is not a take of A_Walk)."""
    longer = [other for other in others if other != stem and other.startswith(stem + "_")]
    exact = [p for p in paths if p.rsplit("/", 1)[-1] == stem]
    takes = sorted(p for p in paths if (leaf := p.rsplit("/", 1)[-1]).startswith(stem + "_")
                   and not any(leaf == o or leaf.startswith(o + "_") for o in longer))
    return exact + takes


def sequence_of(manifest, action, destination):
    """The imported sequence of the manifest's ``action``: in ``<DESTINATION>/Animations``, named
    after its file (Unreal may add the take's name), as ``roundtrip_ue.read_animations`` finds it."""
    animations = manifest.get("animations", [])
    entry = next((a for a in animations if a["action"] == action), None)
    if entry is None:
        raise RuntimeError(f"the manifest has no animation {action!r}")
    folder = f"{destination}/Animations"
    paths = [p.split(".")[0] for p in unreal.EditorAssetLibrary.list_assets(folder, recursive=False)]
    stems = [Path(a["file"]).stem for a in animations]
    named = named_after(paths, Path(entry["file"]).stem, stems)
    sequence = unreal.load_asset(named[0]) if named else None
    if isinstance(sequence, unreal.AnimSequence):
        return sequence
    raise RuntimeError(f"no sequence of {action!r} in {folder}")


def posed_at(shown, sequence, time):
    """Poses ``shown``'s skeletal meshes: ``sequence`` in single-node mode, not playing, at ``time``
    seconds. OverrideAnimationData ticks the animation once and refreshes the bones itself, which
    an editor world (where animation does not tick) needs. Its SetAnimationMode initialises the
    instance with the new position only when the mode changes, so a component already in
    single-node mode would keep its first time: each pose leaves that mode first."""
    def pose():
        for component in shown.get_components_by_class(unreal.SkeletalMeshComponent):
            component.set_animation_mode(unreal.AnimationMode.ANIMATION_BLUEPRINT)
            component.override_animation_data(sequence, False, False, float(time), 0.0)
    return pose


def mask(shown, material):
    """Every material slot and the overlay of ``shown``'s meshes set to ``material``."""
    for component in shown.get_components_by_class(unreal.MeshComponent):
        for index in range(component.get_num_materials()):
            component.set_material(index, material)
        component.set_overlay_material(material)


class Shots:
    """Each job lit, then each masked, a screenshot at a time on editor ticks; then the record
    written. A job is ``view``, ``time`` (None but for a strip), ``camera`` and ``pose`` (None, or
    what poses the mesh before its shots)."""

    def __init__(self, shown, jobs, folder, size, wait, out):
        self.shown, self.jobs = shown, jobs
        self.folder, self.size, self.out = Path(folder), size, out
        self.queue = [("lit", index) for index in range(len(jobs))] + [("mask", index) for index in range(len(jobs))]
        self.masked, self.pending, self.files = False, None, {}
        self.ready_at = time.monotonic() + wait
        # The -ExecutePythonScript runner quits the editor on the tick after the script returns,
        # unless it is kept alive; done() lets it quit.
        unreal.EditorPythonScripting.set_keep_python_script_alive(True)
        self.handle = unreal.register_slate_post_tick_callback(self.tick)

    def tick(self, _delta):
        try:
            self.step()
        except Exception as ex:  # noqa: BLE001 (a tick that raises must still write the record and quit)
            self.done(f"{type(ex).__name__}: {ex}")

    def step(self):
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
        if kind == "mask" and not self.masked:
            mask(self.shown, unreal.load_asset(MASK_MATERIAL))
            self.masked, self.ready_at = True, now + MASK_WAIT
            return
        self.queue.pop(0)
        job = self.jobs[index]
        if job["pose"] is not None:
            job["pose"]()
        file = self.folder / f"{kind}_{index:02d}.png"
        file.unlink(missing_ok=True)
        unreal.AutomationLibrary.take_high_res_screenshot(self.size, self.size, str(file), job["camera"],
                                                          delay=SETTLE)
        self.pending = {"kind": kind, "index": index, "file": file, "since": now, "size": -1, "steady": None}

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
        unreal.unregister_slate_post_tick_callback(self.handle)
        shots = [] if error else [{"view": job["view"], "time": job["time"], "lit": self.files[("lit", index)],
                                   "mask": self.files[("mask", index)]} for index, job in enumerate(self.jobs)]
        write(self.out, {"format": "AGENT_GYM_UE", "version": 1, "shots": shots, "error": error})
        report(step="gym", ok=not error, error=error, shots=len(shots))
        unreal.EditorPythonScripting.set_keep_python_script_alive(False)


def main(out):
    manifest_path = needed("manifest")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    views = json.loads(needed("views"))
    if not views:
        raise RuntimeError("no views to shoot")
    centre, radius = _vector(json.loads(needed("centre"))), float(needed("radius"))
    preset = json.loads(needed("lighting"))
    assets = unreal.EditorAssetLibrary
    lacking = master_lacks(manifest_path, manifest)
    if not assets.does_asset_exist(MASK_MATERIAL) or lacking:
        if lacking:
            unreal.log(f"gym: building the masters: M_AgentToon declares no {lacking}")
        _ = run_file(HERE / "build_toon_master.py")
    namespace = run_file(needed("script"))
    shown = stage(find_mesh(namespace["DESTINATION"], manifest["kind"]), preset)
    action = argument("animation")
    if action:  # a contact strip: the one view at each time
        if len(views) != 1 or manifest["kind"] != "skeletal":
            raise RuntimeError(f"a strip shoots one view of a skeletal mesh, not {len(views)} of a {manifest['kind']} one")
        sequence = sequence_of(manifest, action, namespace["DESTINATION"])
        shot = camera(views[0], centre, radius)
        jobs = [{"view": views[0]["view"], "time": float(time), "camera": shot, "pose": posed_at(shown, sequence, time)}
                for time in json.loads(needed("times"))]
    else:
        jobs = [{"view": view["view"], "time": None, "camera": camera(view, centre, radius), "pose": None}
                for view in views]
    if not jobs:
        raise RuntimeError("no shots to take")
    return Shots(shown, jobs, needed("shots"), int(argument("size", "512")), float(argument("wait", "90")), out)


_out = argument("out")
try:
    if not _out:
        raise RuntimeError("no out: pass the record's JSON file as AGENT_UE_ARG_OUT")
    _shots = main(_out)
except Exception as ex:  # written and reported; raised again, the runner quits with exit code 1
    unreal.log_error(f"gym_ue failed: {type(ex).__name__}: {ex}")
    if _out:
        write(_out, {"format": "AGENT_GYM_UE", "version": 1, "shots": [], "error": f"{type(ex).__name__}: {ex}"})
    report(step="gym", ok=False, error=f"{type(ex).__name__}: {ex}")
    raise
