# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Import a toon export into Unreal Editor 5.9 with its own script and report what it made, for
``tools/agent/validate_gap5_ue.py``. Run inside the editor with a renderer, after
``build_toon_master.py``, with these arguments (``ue.run_script(..., args=...)``):

- ``script``: the export's ``import_<name>.py`` (absolute). It runs here as it would from the
  editor's Python console.
- ``shots``: optional; a folder for two screenshots of the head lit from its left
  (``lit_left_a.png``, then ``lit_left_b.png`` ``GAP`` seconds later, so a reader can tell
  whether shaders were still compiling), taken from a camera in front after ``wait`` seconds
  (default 90), with the sun toward ``light`` ("x,y,z", default "1,0.3,0.4": from the head's
  left). Without it, or when the editor cannot take one, the run ends after the import.

Reports through ``AGENT_UE {json}`` log lines (``ue.results``):

- ``import``: ``MI_<name>``'s parent and the value of each toon contract parameter as the
  instance holds it (``get_material_instance_*_parameter_value``), the parameter names it has,
  the mesh's materials and overlay materials, and its UV channel count and lightmap channel.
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
#: Seconds between the two screenshots, and the most a screenshot may take.
GAP, SHOT_TIMEOUT = 30.0, 120.0


def report(**values):
    """One ``AGENT_UE {json}`` line for ``ue.results``."""
    unreal.log("AGENT_UE " + json.dumps(values, sort_keys=True))


def argument(name, default=None):
    return os.environ.get("AGENT_UE_ARG_" + name.upper(), default)


def run_import(script):
    """Run the export's import script as the editor's console would; its globals."""
    namespace = {"__file__": script, "__name__": "__agent_import__"}
    exec(compile(Path(script).read_text(encoding="utf-8"), script, "exec"), namespace)  # noqa: S102 (the export's own script)
    return namespace


def find_mesh(destination, kind):
    cls = unreal.StaticMesh if kind == "static" else unreal.SkeletalMesh
    for path in unreal.EditorAssetLibrary.list_assets(destination, recursive=False):
        asset = unreal.load_asset(path)
        if isinstance(asset, cls):
            return asset
    raise RuntimeError(f"no {cls.__name__} in {destination}")


def _name(obj):
    return None if obj is None else obj.get_path_name()


def read_instance(instance, toon):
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
    if kind == "static":
        slots = list(mesh.get_editor_property("static_materials"))
        editor = unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem)
        uv = {"channels": editor.get_num_uv_channels(mesh, 0),
              "lightmap": mesh.get_editor_property("light_map_coordinate_index")}
        overlays = [_name(slot.get_editor_property("overlay_material_interface")) for slot in slots]
    else:
        slots = list(mesh.get_editor_property("materials"))
        uv = {}
        overlays = [_name(mesh.get_overlay_material())]
    return {"path": mesh.get_path_name(), "materials": [_name(slot.get_editor_property("material_interface"))
                                                        for slot in slots], "overlays": overlays, "uv": uv}


class Shots:
    """Two screenshots of ``mesh`` lit from its left, taken on editor ticks, then quit."""

    def __init__(self, mesh, folder, wait, light):
        self.folder, self.wait, self.light = folder, wait, light
        self.files, self.task, self.taken_at = [], None, 0.0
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
        travel = unreal.Vector(-self.light[0], -self.light[1], -self.light[2])  # the way the light goes
        sun = actors.spawn_actor_from_class(unreal.DirectionalLight, target + unreal.Vector(0.0, 0.0, 4.0 * radius),
                                            unreal.MathLibrary.make_rot_from_x(travel))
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
        path = self.folder / f"lit_left_{label}.png"
        if path.exists():
            path.unlink()
        self.files.append(path)
        self.task = unreal.AutomationLibrary.take_high_res_screenshot(1024, 1024, str(path), self.camera)
        self.taken_at = time.monotonic()

    def tick(self, _delta):
        try:
            self.step()
        except Exception as ex:  # noqa: BLE001 (a tick that raises must still report and quit the editor)
            report(step="render", ok=False, error=f"{type(ex).__name__}: {ex}")
            self.finish()

    def step(self):
        now = time.monotonic()
        if not self.files:
            if now - self.start >= self.wait:
                self.shoot("a")
            return
        last = self.files[-1]
        if not last.exists():
            if now - self.taken_at > SHOT_TIMEOUT:
                done = self.task is not None and self.task.is_task_done()
                report(step="render", ok=False, files=[str(f) for f in self.files[:-1]],
                       error=f"no offscreen device: {last.name} was not written in {SHOT_TIMEOUT:.0f} s "
                             f"(task done: {done})")
                self.finish()
            return
        if len(self.files) == 1:
            if now - self.taken_at >= GAP:
                self.shoot("b")
            return
        report(step="render", ok=True, files=[str(f) for f in self.files])
        self.finish()

    def finish(self):
        unreal.unregister_slate_post_tick_callback(self.handle)
        unreal.EditorPythonScripting.set_keep_python_script_alive(False)


def main():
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
           values=values, names=names, mesh=read_mesh(mesh, kind))
    shots = argument("shots")
    if not shots:
        return None
    folder = Path(shots)
    folder.mkdir(parents=True, exist_ok=True)
    light = [float(v) for v in argument("light", "1,0.3,0.4").split(",")]
    return Shots(mesh, folder, float(argument("wait", "90")), light)


try:
    _shots = main()
except Exception as ex:  # reported; raised again, the runner quits with exit code 1
    unreal.log_error(f"check_toon_import failed: {type(ex).__name__}: {ex}")
    report(step="import", ok=False, error=f"{type(ex).__name__}: {ex}")
    raise
