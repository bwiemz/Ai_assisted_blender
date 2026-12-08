# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Import a toon export into Unreal Editor 5.9 with its own script and report what it made, for
``tools/agent/validate_gap5_ue.py``. Run inside the editor with a renderer, after
``build_toon_master.py``, with these arguments (``ue.run_script(..., args=...)``):

- ``script``: the export's ``import_<name>.py`` (absolute). It runs here as it would from the
  editor's Python console.
- ``shots``: optional; a folder for three screenshots from a camera in front: the head lit
  from its left, with the sun toward ``light`` ("x,y,z", default "1,0.3,0.4"), after ``wait``
  seconds (default 90) as ``lit_left_a.png`` and ``GAP`` seconds later as ``lit_left_b.png`` (so
  a reader can tell whether shaders were still compiling); then, ``TURN_WAIT`` seconds after the
  sun turns toward ``light_right`` (default "-1,0.3,0.4"), ``lit_right.png``. Without it, or
  when the editor cannot take one, the run ends after the import.

Reports through ``AGENT_UE {json}`` log lines (``ue.results``):

- ``import``: ``MI_<name>``'s parent and the value of each toon contract parameter as the
  instance holds it (``get_material_instance_*_parameter_value``), the parameter names it has,
  the same for each instance the contract's ``materials`` names (``instances``), the mesh's
  materials and overlay materials (``slots``: each slot's name, material and overlay), and its
  UV channel count, lightmap channel and the channels its LODs generate lightmap UVs into
  (``written``).
- ``render``: the screenshot files, or why there are none.

The editor quits when it is done (``-ExecutePythonScript``'s runner quits once the script returns,
with exit code 1 when it raised; the screenshots keep it open until they are taken).
"""

# pyright: basic

import json
import math
import os
import time
from pathlib import Path

import unreal

LIBRARY = unreal.MaterialEditingLibrary
#: Seconds between the two screenshots lit from the left, and the most a screenshot may take.
GAP, SHOT_TIMEOUT = 30.0, 120.0
#: Seconds between turning the sun and the screenshot lit from the right.
TURN_WAIT = 5.0


def report(**values):
    """One ``AGENT_UE {json}`` line for ``ue.results``."""
    unreal.log("AGENT_UE " + json.dumps(values, sort_keys=True))


def argument(name, default=None):
    """The run's argument ``name`` (``AGENT_UE_ARG_<NAME>``, as ``ue.run_script`` passes it), or ``default``."""
    return os.environ.get("AGENT_UE_ARG_" + name.upper(), default)


def run_import(script):
    """Run the export's import script as the editor's console would; its globals."""
    namespace = {"__file__": script, "__name__": "__agent_import__"}
    exec(compile(Path(script).read_text(encoding="utf-8"), script, "exec"), namespace)  # noqa: S102 (the export's own script)
    return namespace


def find_mesh(destination, kind):
    """The first static or skeletal mesh (``kind``, the manifest's) in the folder ``destination``;
    RuntimeError if there is none."""
    cls = unreal.StaticMesh if kind == "static" else unreal.SkeletalMesh
    for path in unreal.EditorAssetLibrary.list_assets(destination, recursive=False):
        asset = unreal.load_asset(path)
        if isinstance(asset, cls):
            return asset
    raise RuntimeError(f"no {cls.__name__} in {destination}")


def _name(obj):
    """``obj``'s path name, or None for no object."""
    return None if obj is None else obj.get_path_name()


def read_instance(instance, toon):
    """The value ``instance`` holds of each of the toon contract ``toon``'s scalars, vectors, textures
    and flags, and its parameter names by kind."""
    values = {
        "scalars": {k: LIBRARY.get_material_instance_scalar_parameter_value(instance, k) for k in toon["scalars"]},
        "vectors": {}, "textures": {}, "flags": {},
    }
    for key in toon["vectors"]:
        colour = LIBRARY.get_material_instance_vector_parameter_value(instance, key)
        values["vectors"][key] = [colour.r, colour.g, colour.b, colour.a]
    for key in toon["textures"]:
        values["textures"][key] = _name(LIBRARY.get_material_instance_texture_parameter_value(instance, key))
    for key in toon["flags"]:
        values["flags"][key] = LIBRARY.get_material_instance_static_switch_parameter_value(instance, key)
    names = {kind: sorted(str(n) for n in getattr(LIBRARY, f"get_{kind}_parameter_names")(instance))
             for kind in ("scalar", "vector", "texture", "static_switch")}
    return values, names


def read_mesh(mesh, kind):
    """``mesh``'s path, its slots' materials, its overlays (a skeletal mesh's one) and each slot's name,
    material and overlay; for a static mesh (``kind``), its UV channel count, lightmap channel and
    the channels its LODs generate lightmap UVs into (``uv``; empty for a skeletal mesh)."""
    if kind == "static":
        slots = list(mesh.get_editor_property("static_materials"))
        editor = unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem)
        levels = [editor.get_lod_build_settings(mesh, level) for level in range(editor.get_lod_count(mesh))]
        uv = {"channels": editor.get_num_uv_channels(mesh, 0),
              "lightmap": mesh.get_editor_property("light_map_coordinate_index"),
              "written": sorted({settings.get_editor_property("dst_lightmap_index") for settings in levels
                                 if settings.get_editor_property("generate_lightmap_u_vs")})}
        overlays = [_name(slot.get_editor_property("overlay_material_interface")) for slot in slots]
    else:
        slots = list(mesh.get_editor_property("materials"))
        uv = {}
        overlays = [_name(mesh.get_overlay_material())]
    each = [{"name": str(slot.get_editor_property("material_slot_name")),
             "material": _name(slot.get_editor_property("material_interface")),
             "overlay": _name(slot.get_editor_property("overlay_material_interface"))} for slot in slots]
    return {"path": mesh.get_path_name(), "materials": [_name(slot.get_editor_property("material_interface"))
                                                        for slot in slots], "overlays": overlays, "slots": each,
            "uv": uv}


def read_instances(destination, toon):
    """Each material instance the contract's ``materials`` names: its parent and its values."""
    found = {}
    for entry in toon.get("materials", {}).values():
        name = entry["instance"]
        instance = unreal.load_asset(f"{destination}/{name}")
        if name in found or instance is None:
            continue
        values, _ = read_instance(instance, entry)
        found[name] = {"parent": _name(instance.get_editor_property("parent")), "values": values,
                       "cut": read_cut(instance)}
    return found


def read_cut(instance):
    """Whether ``instance`` overrides its blend mode to Masked, and its clip value if it overrides that."""
    overrides = instance.get_editor_property("base_property_overrides")
    masked = (bool(overrides.get_editor_property("override_blend_mode"))
              and overrides.get_editor_property("blend_mode") == unreal.BlendMode.BLEND_MASKED)
    clip = (float(overrides.get_editor_property("opacity_mask_clip_value"))
            if overrides.get_editor_property("override_opacity_mask_clip_value") else None)
    return {"masked": masked, "clip": clip}


class Shots:
    """Screenshots of ``mesh`` lit from its left (two) and its right, taken on editor ticks."""

    def __init__(self, mesh, folder, wait, light, light_right):
        self.folder, self.wait, self.light, self.light_right = folder, wait, light, light_right
        self.files, self.task, self.taken_at, self.turned_at = [], None, 0.0, None
        self.sun = None
        self.camera = self.stage(mesh)
        self.start = time.monotonic()
        # The -ExecutePythonScript runner quits the editor on the tick after the script returns,
        # unless it is kept alive; finish() lets it quit.
        unreal.EditorPythonScripting.set_keep_python_script_alive(True)
        self.handle = unreal.register_slate_post_tick_callback(self.tick)

    def stage(self, mesh):
        """The head at the origin facing +Y, a movable sun toward ``light``, a camera in front."""
        actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
        for actor in actors.get_all_level_actors():
            if isinstance(actor, unreal.DirectionalLight):
                actors.destroy_actor(actor)
        _ = actors.spawn_actor_from_object(mesh, unreal.Vector(0.0, 0.0, 0.0))
        bounds = mesh.get_bounds()
        target, radius = bounds.origin, bounds.sphere_radius
        sun = actors.spawn_actor_from_class(unreal.DirectionalLight, target + unreal.Vector(0.0, 0.0, 4.0 * radius),
                                            self.facing(self.light))
        self.sun = sun
        light = sun.get_component_by_class(unreal.DirectionalLightComponent)
        light.set_mobility(unreal.ComponentMobility.MOVABLE)
        light.set_intensity(math.pi)  # the view's light colour is intensity / pi: 1, so the toon colour shows as is
        exposure = self.fixed_exposure(actors)
        fov = 30.0
        distance = 1.15 * radius / math.tan(math.radians(fov / 2.0))
        place = target + unreal.Vector(0.0, distance, 0.0)
        camera = actors.spawn_actor_from_class(unreal.CameraActor, place,
                                               unreal.MathLibrary.find_look_at_rotation(place, target))
        component = camera.get_component_by_class(unreal.CameraComponent)
        component.set_editor_property("field_of_view", fov)
        component.set_editor_property("constrain_aspect_ratio", False)
        report(step="stage", target=[target.x, target.y, target.z], radius=radius, exposure=exposure)
        return camera

    @staticmethod
    def facing(toward):
        """The sun's rotation for a light toward ``toward`` (it travels the other way)."""
        return unreal.MathLibrary.make_rot_from_x(unreal.Vector(-toward[0], -toward[1], -toward[2]))

    @staticmethod
    def fixed_exposure(actors):
        """An unbound post-process volume with exposure fixed at 1 (no auto or camera exposure)."""
        try:
            volume = actors.spawn_actor_from_class(unreal.PostProcessVolume, unreal.Vector(0.0, 0.0, 0.0))
            volume.set_editor_property("unbound", True)
            settings = volume.get_editor_property("settings")
            for key, value in (("auto_exposure_method", unreal.AutoExposureMethod.AEM_MANUAL),
                               ("auto_exposure_bias", 0.0),
                               ("auto_exposure_apply_physical_camera_exposure", False)):
                settings.set_editor_property("override_" + key, True)
                settings.set_editor_property(key, value)
            volume.set_editor_property("settings", settings)
            return True
        except Exception as ex:  # noqa: BLE001 (any 5.9 API difference here only loses the fixed exposure)
            unreal.log_warning(f"exposure left automatic: {ex}")
            return False

    def shoot(self, label):
        """A screenshot ``lit_<label>.png`` through the camera started, in the folder (an older one
        removed first), and noted as pending."""
        path = self.folder / f"lit_{label}.png"
        if path.exists():
            path.unlink()
        self.files.append(path)
        self.task = unreal.AutomationLibrary.take_high_res_screenshot(1024, 1024, str(path), self.camera)
        self.taken_at = time.monotonic()

    def tick(self, _delta):
        """Each editor tick until finished: ``step``; if it raises, the error reported and the run
        finished."""
        if self.handle is None:  # done: a tick Unreal has not let go of yet
            return
        try:
            self.step()
        except Exception as ex:  # noqa: BLE001 (a tick that raises must still report and quit the editor)
            report(step="render", ok=False, error=f"{type(ex).__name__}: {ex}")
            self.finish()

    def step(self):
        """The next thing due: the pending shot waited for (given up on after ``SHOT_TIMEOUT``); the left
        shots ``wait`` seconds in and ``GAP`` after; the sun turned toward ``light_right`` and the
        right shot ``TURN_WAIT`` after; with all three, the files reported and the run finished."""
        now = time.monotonic()
        if self.files and not self.files[-1].exists():
            if now - self.taken_at > SHOT_TIMEOUT:
                done = self.task is not None and self.task.is_task_done()
                report(step="render", ok=False, files=[str(f) for f in self.files[:-1]],
                       error=f"no offscreen device: {self.files[-1].name} was not written in {SHOT_TIMEOUT:.0f} s "
                             f"(task done: {done})")
                self.finish()
            return
        taken = len(self.files)
        if taken == 0:
            if now - self.start >= self.wait:
                self.shoot("left_a")
        elif taken == 1:
            if now - self.taken_at >= GAP:
                self.shoot("left_b")
        elif taken == 2:
            if self.turned_at is None:
                self.sun.set_actor_rotation(self.facing(self.light_right), False)
                self.turned_at = now
            elif now - self.turned_at >= TURN_WAIT:
                self.shoot("right")
        else:
            report(step="render", ok=True, files=[str(f) for f in self.files])
            self.finish()

    def finish(self):
        """The tick unregistered and the editor let quit, whatever unregistering raised."""
        handle, self.handle = self.handle, None
        try:
            if handle is not None:
                unreal.unregister_slate_post_tick_callback(handle)
        finally:
            unreal.EditorPythonScripting.set_keep_python_script_alive(False)


def main():
    """The export imported by its own ``script`` and its instances and mesh reported (module notes);
    with ``shots``, the screenshots started (the ``Shots``), else None."""
    script = argument("script")
    if not script:
        raise RuntimeError("no script: pass the export's import_<name>.py as AGENT_UE_ARG_SCRIPT")
    namespace = run_import(script)
    manifest, toon = namespace["MANIFEST"], namespace["TOON"]
    if toon is None:
        raise RuntimeError(f"{script} is not a toon export's script (TOON is None)")
    destination, kind = namespace["DESTINATION"], manifest["kind"]
    instance = unreal.load_asset(f"{destination}/MI_{manifest['name']}")
    if instance is None:
        raise RuntimeError(f"the import made no {destination}/MI_{manifest['name']}")
    values, names = read_instance(instance, toon)
    mesh = find_mesh(destination, kind)
    report(step="import", instance=instance.get_path_name(), parent=_name(instance.get_editor_property("parent")),
           values=values, names=names, mesh=read_mesh(mesh, kind), instances=read_instances(destination, toon))
    shots = argument("shots")
    if not shots:
        return None
    folder = Path(shots)
    folder.mkdir(parents=True, exist_ok=True)
    light = [float(v) for v in argument("light", "1,0.3,0.4").split(",")]
    light_right = [float(v) for v in argument("light_right", "-1,0.3,0.4").split(",")]
    return Shots(mesh, folder, float(argument("wait", "90")), light, light_right)


try:
    _shots = main()
except Exception as ex:  # reported; raised again, the runner quits with exit code 1
    unreal.log_error(f"check_toon_import failed: {type(ex).__name__}: {ex}")
    report(step="import", ok=False, error=f"{type(ex).__name__}: {ex}")
    raise
